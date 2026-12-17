//! GrabAlloc.rs
use crate::core::{region::Region2Mb, types::{AllocationId, Order}};

use core::sync::atomic::{
        AtomicBool, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release},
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
}

/// The main allocator.
pub struct GrabAlloc<'a> {
    /// An array of the regions, representing the actual memory itself.
    regions: &'a [Region2Mb],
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

        Self {
            regions,
            summary,
            config,
        }
    }

    #[cold]
    pub fn init_core_regions(&self, core_id: usize, base_region: &mut usize) {
        let reserved_space = self.config.reserved_space_per_core;
        let first_region = reserved_space * core_id;
        *base_region = first_region;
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
    pub fn alloc(&self, order: Order, start: usize) -> Option<AllocationId> {
        // Mask to use in this search
        let mask = (SEARCH_MASK << order.as_num().min(7)) as usize;
        let total_regions = self.regions.len();

        // Summary1 traversal indices
        let s1_start = start / 64;
        let s1_end = (start + self.config.reserved_space_per_core).div_ceil(64).min(total_regions.div_ceil(64));

        let s0_mask = !((1usize << ((start % 8) * 8)) - 1) & mask;

        if let Some(alloc_idx) = 
            self.scan_summary1_block(order, mask, s0_mask, s1_start, s1_end) {
                return Some(alloc_idx);
            }
        
        let antipode = (start + total_regions / 2) % total_regions;
        let ant_start = antipode / 64;
        let ant_end = (antipode + self.config.reserved_space_per_core).div_ceil(64).min(total_regions.div_ceil(64));

        if let Some(alloc_idx) =
            self.scan_summary1_block(order, mask, mask, ant_start, ant_end) {
                return Some(alloc_idx);
            }

        if let Some(alloc_idx) =
            self.scan_summary1_block(order, mask, mask, 0, total_regions.div_ceil(64)) {
                return Some(alloc_idx);
            }

        None
    }

    #[inline]
    fn scan_summary1_block(&self,
        order: Order,
        mask: usize,
        mut s0_mask: usize,
        s1_start: usize,
        s1_end: usize) -> Option<AllocationId> {
        for (idx, s1_atomic) in self.summary.summary1[s1_start..s1_end].iter().enumerate() {
            let s1_idx = idx + s1_start;
            let mut s1_block = s1_atomic.0.load(Acquire) & mask as u64;

            while s1_block != 0 {
                let lane = (s1_block.trailing_zeros() / 8) as usize;

                let s0_idx = s1_idx * 8 + lane;

                let s0_block = self.summary.load_summary0(s0_idx, s0_mask);
                let alloc_idx = self.scan_summary0_block(order, s0_idx, s0_block);

                if alloc_idx.is_some() { return alloc_idx; }

                let word = self.summary.summary1[s1_idx].0.load(Acquire);
                let current_order = ((word >> (lane * 8)) as u8).trailing_ones() as usize;

                let mut s0_block = self.summary.load_summary0(s0_idx, usize::MAX);
                
                let mut new_order = 0usize;
                while s0_block != 0 {
                    s0_block &= !((SEARCH_MASK << new_order) as usize);
                    new_order += 1;
                }

                if new_order < current_order {
                    let new_order = if new_order == 0 { Order::from(0) } else { Order::translate(new_order - 1) };
                    let new_order_mask = !byte_lane_mask(lane) | place_lane_bits(new_order.raw(), lane);
                    self.summary.summary1[s1_idx].0.fetch_and(new_order_mask, AcqRel);                        
                    let s0_block = self.summary.load_summary0(s0_idx, usize::MAX);

                    self.reconcile_summary1(
                        s1_idx,
                        s0_block,
                        new_order,
                        lane
                    );
                }

                s1_block &= s1_block - 1;
                s0_mask = mask;
            }
        }

        None
    }

    #[inline(always)]
    fn scan_summary0_block(
        &self, 
        order: Order,
        s0_idx: usize,
        mut s0_block: usize,
    ) -> Option<AllocationId> {        
        while s0_block != 0 {
            // Calculate the lane and idx of each region in the block.
            let region_lane = (s0_block.trailing_zeros() / 8) as usize;
            let region_idx = s0_idx * 8 + region_lane;

            let (alloc_idx, ord) = 
                self.regions[region_idx].alloc(order);

            // If allocation was successful, add the region id and return.
            if let Some(mut alloc_idx) = alloc_idx {
                if order.as_num() == 9 {
                    let mask = !byte_lane_mask(region_lane);
                    self.summary.summary0[s0_idx].0.fetch_and(mask, AcqRel);
                }
                alloc_idx.set_region_id(region_idx);
                return Some(alloc_idx);
            }

            // If the allocation failed, update summary0
            let mask = !byte_lane_mask(region_lane) | place_lane_bits(ord.raw(), region_lane);
            self.summary.summary0[s0_idx].0.fetch_and(mask, AcqRel);

            // If a free happened concurrently, we might end up leaving the state stale low.
            // Check the greatest free order of the region again.
            let check = self.regions[region_idx].greatest_free_order();

            // If it is higher, reconcile summary0 with the new order.
            if check > ord {
                let mask = place_lane_bits(check.raw(), region_lane);
                self.summary.summary0[s0_idx].0.fetch_or(mask, AcqRel);
            }

            s0_block &= s0_block - 1;
        }

        None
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
        for region in self.regions.iter() {
            region.reset();
        }

        self.summary.reset();
    }
}

#[repr(align(64))]
/// A per-cpu handle for the allocator.
pub struct Handle {
    /// The ID of the core owned by this handle.
    pub core_id: usize,
    /// A reference to the actual allocator.
    allocator: &'static GrabAlloc<'static>,

    pub base_region: usize,

    pub last_alloc: usize,
}

impl Handle {
    /// Returns a new instantiated handle. This must only be called once per core, during
    /// initialization.
    #[allow(clippy::new_without_default)]
    pub fn new(core_id: usize, allocator: &'static GrabAlloc<'static>) -> Self {
        let mut base_region = 0;
        allocator.init_core_regions(core_id, &mut base_region);
        Self { core_id, allocator, base_region, last_alloc: base_region }
    }

    /// Allocate memory of order `order_raw`, where `order_raw` is between 0 to 9,
    /// (both inclusive).
    /// 
    /// Note that orders 7 and 8 will return entire order 9 allocations only.
    pub fn alloc(&mut self, order_raw: usize) -> Option<AllocationId> {
        // Encode order and attempt to allocate.
        let order = Order::translate(order_raw);
        if let Some(alloc_idx) = self.allocator.alloc(order, self.base_region) {
            self.last_alloc = alloc_idx.get_region_idx();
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