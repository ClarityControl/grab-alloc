//! GrabAlloc.rs
use crate::core::{region::Region2Mb, types::{AllocationId, Order}};

use core::sync::atomic::{
        AtomicBool, AtomicU16, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release},
    };

/// The size of a 4 KiB page in bytes.
pub const PAGE_SIZE_BYTES: usize = 4096;

/// The number of pages that constitute a region.
pub const REGION_SIZE_PAGES: usize = 512;

/// A mask to help in searching the summary.
const SEARCH_MASK: u64 = 0x0101_0101_0101_0101;

/// Allocator configuration. Must be passed to the allocator on
/// initialization.
pub struct GrabConfig {
    /// The total number of pages in memory.
    pub page_count: usize,

    /// The total number of cores on the machine.
    pub cpu_count: usize,

    /// The minimum number of regions that each [`Handle`] starts out with.
    pub min_regions_held: usize,

    /// The size of the space that is initially considered reserved for a core,
    /// measured in regions. A core will always try to allocate from here first.
    pub reserved_space_per_core: usize,
}

/// Metadata for the allocator. These are blocks of memory that must
/// be created and reserved by the kernel for the allocator, and handed
/// off appropriately.
/// 
/// The fields and their required sizes are listed below. Each region
/// is of size 2 megabytes. `TOTAL_REGIONS` is the total number of regions,
/// and `CPU_COUNT` is the number of cores.
/// 
/// | Name         | Type                | Size                 |
/// |:------------:|:-------------------:|:--------------------:|
/// | `regions`    | [`Region2Mb`]       | `TOTAL_REGIONS`      |
/// | `summary0`   | [`PaddedAtomicU64`] | `TOTAL_REGIONS / 8`  |
/// | `summary1`   | [`PaddedAtomicU64`] | `TOTAL_REGIONS / 64` |
/// | `level0`     | [`AtomicU64`]       | `TOTAL_REGIONS / 64` |
/// | `owner`      | [`AtomicU16`]       | `TOTAL_REGIONS`      |
/// | `range`      | [[`AtomicU64`]; 2]  | `CPU_COUNT`          |
pub struct GrabMetadata<'a> {
    pub regions: &'a [Region2Mb],

    pub summary0: &'a [PaddedAtomicU64],
    pub summary1: &'a [PaddedAtomicU64],

    pub level0: &'a [AtomicU64],

    pub owner: &'a [AtomicU16],
    pub range: &'a [[AtomicU64; 2]]
}

/// The main allocator.
pub struct GrabAlloc<'a> {
    /// An array of the regions, representing the actual memory itself.
    regions: &'a [Region2Mb],
    free_region_map: FreeRegionMap<'a>,
    config: GrabConfig,
    summary: AvailabilitySummary<'a>,
}

impl<'a> GrabAlloc<'a> {
    pub fn new(metadata: GrabMetadata<'a>, config: GrabConfig) -> Self {
        let regions = metadata.regions;

        let summary = AvailabilitySummary::new(
            metadata.summary0,
            metadata.summary1,
        );

        let free_region_map = FreeRegionMap::new(metadata.level0);

        Self {
            regions,
            summary,
            free_region_map,
            config,
        }
    }

    #[cold]
    pub fn init_core_regions(&self, core_id: usize, owned: &mut PerHandleOwnership, range: &mut [u64; 2], last_alloc: &mut u64) {
        let reserved_space = self.config.reserved_space_per_core;
        let min_regions = self.config.min_regions_held;

        let start = reserved_space * core_id;
        let end = start + min_regions;

        for i in start..end {
            self.free_region_map.alloc_region(i);
            owned[i / 64] |= 1 << (i % 64);
        }

        let first_region = reserved_space * core_id;

        range[0] = first_region as u64;
        range[1] = (first_region + min_regions) as u64;

        *last_alloc = first_region as u64;
    }

    #[inline(always)]
    pub fn alloc_region(&self, core_id: usize, range: &mut [u64; 2]) -> Option<usize> {
        if self.free_region_map.is_full.load(Relaxed) {
            return None;
        }

        let reserved_space = self.config.reserved_space_per_core;

        if let Some(idx) = self.free_region_map.find_and_alloc_region(core_id, reserved_space) {
            range[0] = core::cmp::min(idx as u64, range[0]);
            range[1] = core::cmp::max(idx as u64 + 1, range[1]);
            return Some(idx);
        }
        None
    }

    #[inline(always)]
    pub fn free_region(&self, region_idx: usize, owned: &mut PerHandleOwnership) {
        owned[region_idx / 64] &= !(1 << (region_idx % 64));
        self.free_region_map.free_region(region_idx);
    }

    #[inline(always)]
    pub fn try_alloc(&self, idx: usize, order: Order) -> Option<AllocationId> {
        let (alloc_idx, _) = self.regions[idx].alloc(order);
        if let Some(mut alloc_idx) = alloc_idx {
            if order.as_num() == 9 {
                let mask = !byte_lane_mask(idx % 8);
                self.summary.summary0[idx / 8].0.fetch_and(mask, AcqRel);
            }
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

        let current = self.summary.summary0[summary0_block].0.load(Acquire);
        if current & (0xFFu64 << summary0_idx) < summary0_mask {
            self.summary.summary0[summary0_block].0.fetch_or(summary0_mask, Release);
            self.summary.summary1[summary1_block].0.fetch_or(summary1_mask, Release);
        }
    }

    #[inline(always)]
    pub fn alloc(&self, order: Order, owned: &PerHandleOwnership, is_stealing: bool, range: &[u64; 2]) -> Option<AllocationId> {
        // Load counter and range
        let start;
        let end;

        if !is_stealing {
            start = range[0] as usize;
            end = range[1] as usize;
        } else {
            start = 0;
            end = owned.len() * 64;
        }

        // Mask to use in this search
        let mask = (SEARCH_MASK << order.as_num().min(7)) as usize;

        // Summary1 traversal indices
        let mut summary1_start = start / 64;
        let summary1_end = end.div_ceil(64);

        let mut summary0_mask = !((1usize << ((start % 8) * 8)) - 1) & mask;
        
        // Iterate from the starting summary1 block to the end
        while summary1_start < summary1_end {
            // Only proceed if any region in this block is owned.
            if owned[summary1_start] != 0 || is_stealing {
                let mut summary1_block = self.summary.load_summary1(summary1_start, mask);

                while summary1_block != 0 {
                    let lane = (summary1_block.trailing_zeros() / 8) as usize;

                    let summary0_block_idx = summary1_start * 8 + lane;
                    if summary0_block_idx != start / 8 { summary0_mask = mask; }

                    if (owned[summary1_start] & byte_lane_mask(lane)) != 0 || is_stealing {
                        let summary0_block = self.summary.load_summary0(summary0_block_idx, summary0_mask);

                        let owned_byte = (owned[summary1_start] >> (lane * 8)) as u8;
                        let (alloc_idx, new_order) = 
                            self.scan_summary0_block(order, summary0_block_idx, summary0_block, owned_byte, is_stealing);

                        if alloc_idx.is_some() { return alloc_idx; }

                        let word = self.summary.summary1[summary1_start].0.load(Relaxed);
                        let current_order = ((word >> (lane * 8)) as u8).trailing_ones() as usize;

                        let mut summary0_block = self.summary.load_summary0(summary0_block_idx, usize::MAX);
                        
                        let mut new_order = 0usize;
                        while summary0_block != 0 {
                            summary0_block &= !((SEARCH_MASK << new_order) as usize);
                            new_order += 1;
                        }

                        if new_order < current_order {
                            let new_order = if new_order == 0 { Order::from(0) } else { Order::translate(new_order - 1) };
                            let new_order_mask = !byte_lane_mask(lane) | place_lane_bits(new_order.raw(), lane);
                            self.summary.summary1[summary1_start].0.fetch_and(new_order_mask, AcqRel);                        
                            let summary0_block = self.summary.load_summary0(summary0_block_idx, usize::MAX);

                            self.reconcile_summary1(
                                summary1_start,
                                summary0_block,
                                new_order,
                                lane
                            );
                        }
                    }

                    summary1_block &= summary1_block - 1;
                    summary0_mask = mask;
                }
            }

            summary1_start += 1;
            summary0_mask = mask;
        }

        None
    }

    #[inline(always)]
    fn scan_summary0_block(
        &self, 
        order: Order,
        summary0_block_idx: usize,
        mut summary0_block: usize,
        owned_byte: u8,
        is_stealing: bool
    ) -> (Option<AllocationId>, Order) {        
        // The maximum order tracked across different regions in the summary0 block.
        let mut new_order = Order::from(0);
        while summary0_block != 0 {
            // Calculate the lane and idx of each region in the block.
            let region_lane = (summary0_block.trailing_zeros() / 8) as usize;
            let region_idx = summary0_block_idx * 8 + region_lane;

            // Allocate only if the region is owned by the calling core.
            if (((owned_byte >> region_lane) & 1) == 1) || is_stealing {
                let (alloc_idx, mut ord) = 
                    self.regions[region_idx].alloc(order);

                // If allocation was successful, add the region id and return.
                if let Some(mut alloc_idx) = alloc_idx {
                    if order.as_num() == 9 {
                        let mask = !byte_lane_mask(region_lane);
                        self.summary.summary0[summary0_block_idx].0.fetch_and(mask, AcqRel);
                    }
                    alloc_idx.set_region_id(region_idx);
                    return (Some(alloc_idx), Order::from(0));
                }

                // If the allocation failed, update summary0
                let mask = !byte_lane_mask(region_lane) | place_lane_bits(ord.raw(), region_lane);
                self.summary.summary0[summary0_block_idx].0.fetch_and(mask, AcqRel);

                // If a free happened concurrently, we might end up leaving the state stale low.
                // Check the greatest free order of the region again.
                let check = self.regions[region_idx].greatest_free_order();

                // If it is higher, reconcile summary0 with the new order.
                if check > ord {
                    let mask = place_lane_bits(check.raw(), region_lane);
                    self.summary.summary0[summary0_block_idx].0.fetch_or(mask, AcqRel);
                    ord = check;
                }
                
                new_order |= ord;
            }

            summary0_block &= summary0_block - 1;
        }

        (None, new_order)
    }

    #[inline(always)]
    fn reconcile_summary1(
        &self,
        summary1_idx: usize,
        mut summary0_block: usize,
        order: Order,
        lane: usize
    ) {
        let mut order_check = 0usize;
        while summary0_block != 0 {
            summary0_block &= !((SEARCH_MASK << order_check) as usize);
            order_check += 1;
        }
        
        if order_check > order.raw().trailing_ones() as usize { 
            let mask = place_lane_bits(Order::translate(order_check - 1).raw(), lane);
            self.summary.summary1[summary1_idx].0.fetch_or(mask, AcqRel);
        }
    }   

    #[cold]
    pub fn reset(&self) {
        self.free_region_map.reset();

        for region in self.regions.iter() {
            region.reset();
        }

        self.summary.reset();
    }
}

type PerHandleOwnership = &'static mut [u64];

#[repr(align(64))]
/// A per-cpu handle for the allocator.
pub struct Handle {
    /// The ID of the core owned by this handle.
    pub core_id: usize,

    /// A bitmap of the owned regions.
    owned: PerHandleOwnership,

    /// A reference to the actual allocator.
    allocator: &'static GrabAlloc<'static>,

    range: [u64; 2],    

    last_alloc: u64,
}

impl Handle {
    /// Returns a new instantiated handle. This must only be called once per core, during
    /// initialization.
    #[allow(clippy::new_without_default)]
    pub fn new(core_id: usize, mut owned: PerHandleOwnership, allocator: &'static GrabAlloc<'static>) -> Self {
        let mut range = [0u64; 2];
        let mut last_alloc = 0;
        allocator.init_core_regions(core_id, &mut owned, &mut range, &mut last_alloc);
        Self { core_id, owned, allocator, range, last_alloc }
    }

    /// Allocate memory of order `order_raw`, where `order_raw` is between 0 to 9,
    /// (both inclusive).
    /// 
    /// Note that orders 7 and 8 will return entire order 9 allocations only.
    pub fn alloc(&mut self, order_raw: usize) -> Option<AllocationId> {
        // Encode order and attempt to allocate.
        let order = Order::translate(order_raw);
        if let Some(alloc_idx) = self.allocator.alloc(order, &self.owned, false, &[self.last_alloc, self.range[1]]) {
            self.last_alloc = alloc_idx.get_region_idx() as u64;
            return Some(alloc_idx);
        }

        if let Some(alloc_idx) = self.allocator.alloc(order, &self.owned, false, &[self.range[0], self.last_alloc + 1]) {
            self.last_alloc = alloc_idx.get_region_idx() as u64;
            return Some(alloc_idx);
        }

        // If allocation fails, try to own a region and allocate from there.
        if let Some(idx) = self.allocator.alloc_region(self.core_id, &mut self.range) {
            self.owned[idx / 64] |= 1 << (idx % 64);
            if let Some(alloc_idx) = self.allocator.try_alloc(idx, order) {
                self.last_alloc = alloc_idx.get_region_idx() as u64;
                return Some(alloc_idx);
            }
        }

        // Steal from an unowned region as a last resort.
        if let Some(alloc_idx) = self.allocator.alloc(order, &self.owned, true, &self.range) {
            self.last_alloc = alloc_idx.get_region_idx() as u64;
            return Some(alloc_idx);
        }

        None
    }

    /// Free an allocation.
    pub fn free(&mut self, idx: AllocationId) {
        self.allocator.free(idx);
    }
}

#[repr(C, align(64))]
pub struct PaddedAtomicU64(pub AtomicU64);

/// A summary of the memory region to aid in searching.
/// 
/// `AvailabilitySummary` is divided into two levels: `summary0` and `summary1`.
/// Both are arrays consisting of [`PaddedAtomicU64`]. The summary distribution
/// is as follows:
/// - Each byte in `summary0` represents order availability in accordance with [`Order`].
///   Therefore, `summary0` represents order availability in 8 regions at once.
/// - Each byte in `summary1` represents max order availability across a `summary0` block.
///   Therefore, `summary1` holds the summary of 8 `summary0` words, or 64 regions at once.
/// 
/// # Initialization
/// If there are exactly `TOTAL_REGIONS` regions:
/// - `summary0` must have a length of exactly `TOTAL_REGIONS / 8`
/// - `summary1` must have a length of exactly `TOTAL_REGIONS / 64`
/// - All bits in `summary0` and `summary1` must be set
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

    /// Load the word at index `idx` in summary1, ANDed with `mask`.
    #[inline(always)]
    pub fn load_summary1(&self, idx: usize, mask: usize) -> usize {
        (self.summary1[idx].0.load(Relaxed) as usize) & mask
    }

    /// Load the word at index `idx` in summary0, ANDed with `mask`.
    #[inline(always)]
    pub fn load_summary0(&self, idx: usize, mask: usize) -> usize {
        (self.summary0[idx].0.load(Relaxed) as usize) & mask
    }

    /// Reset all words in `summary0` and `summary1` to show all orders available.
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

/// A bitmap that tracks free regions in memory.
#[repr(C, align(64))]
pub struct FreeRegionMap<'a> {
    pub is_full: AtomicBool,
    pub level0: &'a [AtomicU64],
}

impl<'a> FreeRegionMap<'a> {
    #[allow(clippy::new_without_default)]
    pub const fn new(level0: &'a [AtomicU64]) -> Self {
        Self {
            is_full: const { AtomicBool::new(false) },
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

        self.is_full.swap(true, AcqRel);
        None
    }

    #[inline(always)]
    pub fn free_region(&self, region_idx: usize) {
        let level0_bit_idx = region_idx % 64;
        let level0_idx = region_idx / 64;

        self.level0[level0_idx].fetch_or(1 << level0_bit_idx, Release);
    }

    #[inline(always)]
    pub fn alloc_region(&self, region_idx: usize) {
        let level0_bit_idx = region_idx % 64;
        let level0_idx = region_idx / 64;

        self.level0[level0_idx].fetch_and(!(1 << level0_bit_idx), Release);
    }

    #[cold]
    pub fn reset(&self) {
        self.is_full.swap(false, AcqRel);
        for i in 0..self.level0.len() {
            self.level0[i].store(u64::MAX, Relaxed);
        }
    }
}   

/// A helper to get a mask for all bytes in the lane `lane`, ranging from [0..8).
#[inline(always)]
fn byte_lane_mask(lane: usize) -> u64 {
    0xFFu64 << (lane * 8)
}

/// A helper to place 8 bits in the lane `lane`, ranging from [0..8). The remaining
/// bits in the returned `u64` are 0.
#[inline(always)]
fn place_lane_bits(val: u8, lane: usize) -> u64 {
    (val as u64) << (lane * 8)
}