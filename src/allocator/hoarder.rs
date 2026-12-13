//! hoarder.rs
use crate::allocator::{region::Region2Mb, types::{AllocationId, Order}};

use std::{
    sync::atomic::{
        AtomicU16, AtomicU64,
        Ordering::{AcqRel, Acquire, Relaxed, Release},
    },
};

pub const PAGE_SIZE_BYTES: usize = 4096;
pub const REGION_SIZE_PAGES: usize = 512;

const SEARCH_MASK: u64 = 0x0101_0101_0101_0101;

pub struct AllocatorConfig {
    pub page_count: usize,
    pub cpu_count: usize,
    pub min_regions_held: usize,
    pub reserved_space_per_core: usize,
}

pub struct HoarderMetadata<'a> {
    pub regions: &'a mut [Region2Mb],

    pub summary0: &'a [PaddedAtomicU64],
    pub summary1: &'a [PaddedAtomicU64],

    pub level0: &'a [AtomicU64],

    pub owner: &'a [AtomicU16],
    pub range: &'a [[AtomicU64; 2]]
}

pub struct Hoarder<'a> {
    regions: &'a mut [Region2Mb],
    free_region_map: FreeRegionMap<'a>,
    owner: &'a [AtomicU16],
    range: &'a [[AtomicU64; 2]],
    config: AllocatorConfig,
    summary: AvailabilitySummary<'a>,
}

impl<'a> Hoarder<'a> {
    pub fn new(metadata: HoarderMetadata<'a>, config: AllocatorConfig) -> Self {
        let regions = metadata.regions;
        let owner = metadata.owner;
        let range = metadata.range;

        let summary = AvailabilitySummary::new(
            metadata.summary0,
            metadata.summary1,
        );        

        let free_region_map = FreeRegionMap::new(metadata.level0);

        Self {
            regions,
            summary,
            free_region_map,
            owner,
            range,
            config,
        }
    }

    #[cold]
    pub fn init_core_regions(&self, core_id: usize, owned: &mut PerHandleOwnership) {
        let reserved_space = self.config.reserved_space_per_core;
        let min_regions = self.config.min_regions_held;

        let start = reserved_space * core_id;
        let end = start + min_regions;

        for i in start..end {
            self.free_region_map.alloc_tree(i);
            self.summary.alloc_region(i);
            self.owner[i].store(core_id as u16, Relaxed);
            owned[i / 64] |= 1 << (i % 64); 
        }

        let first_region = reserved_space * core_id;

        self.range[core_id][0].store(first_region as u64, Relaxed);
        self.range[core_id][1].store((first_region + min_regions) as u64, Relaxed);
    }

    #[inline(always)]
    pub fn alloc_region(&self, core_id: usize) -> Option<usize> {
        let reserved_space = self.config.reserved_space_per_core;

        if let Some(idx) = self.free_region_map.find_and_alloc_region(core_id, reserved_space) {
            self.range[core_id][0].fetch_min(idx as u64, Relaxed);
            self.range[core_id][1].fetch_max(idx as u64 + 1, Relaxed);
            self.owner[idx].store(core_id as u16, Relaxed);
            return Some(idx);
        }
        None
    }

    #[inline(always)]
    pub fn free_region(&self, idx: usize) {
        self.owner[idx].store(u16::MAX, Relaxed);
    }

    #[inline(always)]
    pub fn try_alloc(&self, idx: usize, order: Order) -> Option<AllocationId> {
        let (alloc_idx, _) = self.regions[idx].alloc(order);
        if let Some(mut alloc_idx) = alloc_idx {
            alloc_idx.set_region_id(idx);
            return Some(alloc_idx);
        }
        None
    }

    #[inline(always)]
    pub fn free(&self, idx: AllocationId) {
        let region_idx = idx.get_region_idx();

        let order = self.regions[region_idx].free(idx).raw() as u64;

        let summary0_block = region_idx / 8;
        let summary0_idx = (region_idx % 8) * 8;
        let summary0_mask = order << summary0_idx;

        let summary1_block = region_idx / 64;
        let summary1_idx = (summary0_block % 8) * 8;
        let summary1_mask = order << summary1_idx;

        self.summary.summary0[summary0_block].0.fetch_or(summary0_mask, Release);
        self.summary.summary1[summary1_block].0.fetch_or(summary1_mask, Release);
    }

    #[inline(always)]
    pub fn alloc(&self, order: Order, core_id: usize, owned: &PerHandleOwnership) -> Option<AllocationId> {
        // Load counter and range
        let start = self.range[core_id][0].load(Relaxed) as usize;
        let end = self.range[core_id][1].load(Relaxed) as usize;

        // Mask to use in this search
        let mask = (SEARCH_MASK << order.as_num()) as usize;

        // Summary1 traversal indices
        let mut summary1_start = start / 64;
        let summary1_end = end.div_ceil(64);

        let mut summary0_start_mask = !((1usize << ((start % 8) * 8)) - 1);

        while summary1_start < summary1_end {
            if owned[summary1_start] != 0 {
                let mut summary1_block = self.summary.summary1[summary1_start]
                    .0.load(Relaxed) as usize
                    & mask;

                while summary1_block != 0 {
                    let shift = (summary1_block.trailing_zeros() / 8) as usize;

                    let summary0_block_idx = summary1_start * 8 + shift;
                    if summary0_block_idx != start / 8 { summary0_start_mask = usize::MAX; }
                    let mut summary0_block = self.summary.summary0[summary0_block_idx]
                        .0.load(Relaxed) as usize
                        & mask
                        & summary0_start_mask;

                    if (owned[summary1_start] & (0xFF << (shift * 8))) != 0 {
                        let mut new_order = Order::from(0);

                        while summary0_block != 0 {
                            let region_shift = (summary0_block.trailing_zeros() / 8) as usize;
                            let region_idx = summary0_block_idx * 8 + region_shift;
                            
                            if self.owner[region_idx].load(Relaxed) == core_id as u16 {
                                let (alloc_idx, mut ord) = self.regions[region_idx]
                                    .alloc(order);
                                if let Some(mut alloc_idx) = alloc_idx {
                                    alloc_idx.set_region_id(region_idx);
                                    return Some(alloc_idx);
                                }

                                let mask = !(0x7F << (region_shift * 8)) | ((ord.raw() as u64) << (region_shift * 8));
                                self.summary.summary0[summary0_block_idx].0.fetch_and(mask, AcqRel);

                                let check = self.regions[region_idx].greatest_free_order();
                                if check > ord {
                                    let mask = (check.raw() as u64) << (region_shift * 8);
                                    self.summary.summary0[summary0_block_idx].0.fetch_or(mask, AcqRel);
                                    ord = check;
                                }
                                
                                new_order |= ord;
                            }

                            summary0_block &= summary0_block - 1;
                        }

                        let new_order_mask = !(0x7F << (shift * 8)) | (new_order.raw() as u64) << (shift * 8);
                        self.summary.summary1[summary1_start].0.fetch_and(new_order_mask, AcqRel);
                        
                        summary0_block = self.summary.summary0[summary0_block_idx]
                            .0.load(Relaxed) as usize
                            & mask
                            & summary0_start_mask;

                        let mut order_check = 0usize;
                        while summary0_block != 0 {
                            summary0_block &= !((SEARCH_MASK << order_check) as usize);
                            order_check += 1;
                        }

                        if order_check > new_order.as_num() { 
                            let mask = (Order::translate(order_check).raw() as u64) << (shift * 8);
                            self.summary.summary1[summary1_start].0.fetch_or(mask, AcqRel); }
                    }

                    summary1_block &= summary1_block - 1;
                    summary0_start_mask = usize::MAX;
                }
            }

            summary1_start += 1;
            summary0_start_mask = usize::MAX;           
        }

        None
    }

    pub fn reset(&self) {
        self.free_region_map.reset();

        for owner in self.owner {
            owner.store(u16::MAX, Relaxed);
        }

        for region in self.regions.iter() {
            region.reset();
        }

        self.summary.reset();

        for range in self.range {
            range[0].store(0, Relaxed);
            range[1].store(0, Relaxed);
        }
    }
}

type PerHandleOwnership = &'static mut [u64];

pub struct Handle {
    pub core_id: usize,
    owned: PerHandleOwnership,
    allocator: &'static Hoarder<'static>,    
}

impl Handle {
    #[allow(clippy::new_without_default)]
    pub fn new(core_id: usize, mut owned: PerHandleOwnership, allocator: &'static Hoarder<'static>) -> Self {
        allocator.init_core_regions(core_id, &mut owned);
        Self { core_id, owned, allocator }
    }

    pub fn alloc(&mut self, order_raw: usize) -> Option<AllocationId> {
        let order = Order::translate(order_raw);
        if let Some(alloc_idx) = self.allocator.alloc(order, self.core_id, &self.owned) {
            return Some(alloc_idx);
        }

        let idx = self.allocator.alloc_region(self.core_id)?;
        self.owned[idx / 64] |= 1 << (idx % 64);
        self.allocator.try_alloc(idx, order)
    }

    pub fn free(&self, idx: AllocationId) {
        self.allocator.free(idx);
    }
}

#[repr(C, align(64))]
pub struct PaddedAtomicU64(pub AtomicU64);
#[repr(C, align(64))]
pub struct AvailabilitySummary<'a> {
    pub summary0: &'a [PaddedAtomicU64],
    pub summary1: &'a [PaddedAtomicU64],
}

impl<'a> AvailabilitySummary<'a> {
    #[allow(clippy::new_without_default)]
    #[cold]
    pub const fn new(summary0: &'a [PaddedAtomicU64], summary1: &'a [PaddedAtomicU64]) -> Self {
        Self { summary0, summary1 }
    }
    
    #[inline(always)]
    pub fn alloc_region(&self, idx: usize) {
        let summary0_block = idx / 8;
        let summary0_idx = (idx % 8) * 8;

        let summary1_block = idx / 64;
        let summary1_idx = (summary0_block % 8) * 8;

        self.summary0[summary0_block].0.fetch_or(0xFF << summary0_idx, Relaxed);
        self.summary1[summary1_block].0.fetch_or(0xFF << summary1_idx, Relaxed);
    }

    #[inline(always)]
    pub fn free_region(&self, idx: usize) {
        let summary0_block = idx / 8;
        let summary0_idx = (idx % 8) * 8;

        let summary0_mask = !(0xFF << summary0_idx);
        self.summary0[summary0_block].0.fetch_and(summary0_mask, Relaxed);
    }

    #[cold]
    pub fn reset(&self) {
        for word in self.summary0 {
            word.0.store(u64::MAX, Relaxed);
        }

        for word in self.summary1 {
            word.0.store(u64::MAX, Relaxed);
        }
    } 
}

#[repr(C, align(64))]
pub struct FreeRegionMap<'a> {
    pub level0: &'a [AtomicU64],
}

impl<'a> FreeRegionMap<'a> {
    #[allow(clippy::new_without_default)]
    pub const fn new(level0: &'a [AtomicU64]) -> Self {
        Self {
            level0,
        }
    }

    pub fn find_and_alloc_region(&self, core_id: usize, reserved_space: usize) -> Option<usize> {
        let start_region = core_id * reserved_space;
        let start = start_region / 64;
        
        for(i, word_atomic) in self.level0[start..].iter().enumerate() {
            let mut word = word_atomic.load(Relaxed);
            while word != 0 {
                let idx = word.trailing_zeros() as usize;
                let bit = 1u64 << idx;
                let prev_state = word_atomic.fetch_and(!bit, Acquire);
                if prev_state & bit != 0 {
                    return Some((start + i) * 64 + idx);
                }
                word &= !bit;
            }
        }

        for(i, word_atomic) in self.level0[0..start].iter().enumerate() {
            let mut word = word_atomic.load(Relaxed);
            while word != 0 {
                let idx = word.trailing_zeros() as usize;
                let bit = 1u64 << idx;
                let prev_state = word_atomic.fetch_and(!bit, Acquire);
                if prev_state & bit != 0 {
                    return Some(i * 64 + idx);
                }
                word &= !bit;
            }
        }
        None
    }

    #[inline(always)]
    pub fn free_tree(&self, tree_idx: usize) {
        let level0_bit_idx = tree_idx % 64;
        let level0_idx = tree_idx / 64;

        self.level0[level0_idx].fetch_or(1 << level0_bit_idx, Release);
    }

    #[inline(always)]
    pub fn alloc_tree(&self, tree_idx: usize) {
        let level0_bit_idx = tree_idx % 64;
        let level0_idx = tree_idx / 64;

        self.level0[level0_idx].fetch_and(!(1 << level0_bit_idx), Release);
    }

    #[cold]
    pub fn reset(&self) {
        for i in 0..self.level0.len() {
            self.level0[i].store(u64::MAX, Relaxed);
        }
    }
}   