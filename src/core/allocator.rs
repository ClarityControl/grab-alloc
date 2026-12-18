//! GrabAlloc.rs
use crate::core::{region::Region2Mb, types::{AllocationId, Order}};

use core::sync::atomic::{
    AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release},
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

    /// The size of the space that is initially considered reserved for a core,
    /// measured in regions. A core will always try to allocate from here first.
    pub reserved_regions_per_core: usize,
}

/// Metadata for the allocator. These are blocks of memory that must
/// be created and reserved by the kernel for the allocator, and handed
/// off appropriately.
/// 
/// The fields and their required sizes are listed below. Each region
/// is of size 2 megabytes. `TOTAL_REGIONS` is the total number of regions.
/// 
/// | Name         | Type                | Size                 |
/// |:------------:|:-------------------:|:--------------------:|
/// | `regions`    | [`Region2Mb`]       | `TOTAL_REGIONS`      |
/// | `summary0`   | [`PaddedAtomicU64`] | `TOTAL_REGIONS / 8`  |
/// | `summary1`   | [`PaddedAtomicU64`] | `TOTAL_REGIONS / 64` |
pub struct GrabMetadata<'a> {
    pub regions: &'a [Region2Mb],

    pub summary0: &'a [PaddedAtomicU64],
    pub summary1: &'a [PaddedAtomicU64],
}

/// The core GRAB allocator.
/// 
/// GRAB (Granular Region Allocation with Bitmasks) is a page allocator
/// that is built for speed and efficiency.
#[repr(align(64))]
pub struct GrabAlloc<'a> {
    /// An array of the 2mb [regions](crate::core::region::Region2Mb),
    /// representing the actual memory itself.
    regions: &'a [Region2Mb],

    /// A summary of the available regions, indicating if an order is
    /// possibly available at a region.
    summary: AvailabilitySummary<'a>,

    config: GrabConfig,
}

impl<'a> GrabAlloc<'a> {
    pub fn new(metadata: GrabMetadata<'a>, config: GrabConfig) -> Self {
        let regions = metadata.regions;
        assert!(regions.len().is_multiple_of(64));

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

    /// Free an allocation.
    /// 
    /// # Preconditions
    /// Note that this method DOES NOT guard against double frees or invalid
    /// allocation IDs. The responsibility of preventing double frees is deferred
    /// to the virtual memory manager, and this function assumes that the [`AllocationId`]
    /// passed to it is completely valid and has not been modified. Ensuring this is
    /// the responsibility of the caller.
    #[inline(always)]
    pub fn free(&self, idx: AllocationId) {
        let region_idx = idx.get_region_idx();
        let order = self.regions[region_idx].free(idx).raw() as u64;

        // Calculate summary0 block and idx.
        let summary0_block = region_idx / 8;
        let summary0_idx = (region_idx % 8) * 8;
        let summary0_mask = order << summary0_idx;

        let current = self.summary.summary0[summary0_block].0.load(Acquire);
        if current & (0xFFu64 << summary0_idx) < summary0_mask {
            self.summary.summary0[summary0_block].0.fetch_or(summary0_mask, Release);

            // Calculate summary1 block and idx.
            let summary1_block = region_idx / 64;
            let summary1_idx = (summary0_block % 8) * 8;
            let summary1_mask = order << summary1_idx;
            self.summary.summary1[summary1_block].0.fetch_or(summary1_mask, Release);
        }
    }

    /// Try to allocate an order `order`, starting from region `start`.
    /// 
    /// # Arguments
    /// - `order`: The requested order of the allocation.
    /// - `start`: The index of the starting region.
    #[inline(always)]
    pub fn alloc(&self, order: Order, start: usize) -> Option<AllocationId> {
        // Mask to use in this search
        let mask = (SEARCH_MASK << order.as_num().min(7)) as usize;
        let total_regions = self.regions.len();

        // First traversal from start
        // First traversal indices. We start from the summary1 block containing start
        // and search till we have searched at least the reserved regions per core.
        let s1_start = start / 64;
        let s1_end = (start + self.config.reserved_regions_per_core).div_ceil(64).min(total_regions.div_ceil(64));

        if let Some(alloc_idx) = 
            self.scan_summary1(order, mask, s1_start, s1_end) {
                return Some(alloc_idx);
            }
        
        // Second traversal from antipode
        // Calculate the antipode of the start region, and the start and end
        // for the traversal.
        let antipode = (start + total_regions / 2) % total_regions;
        let ant_start = antipode / 64;
        let ant_end = (antipode + self.config.reserved_regions_per_core).div_ceil(64).min(total_regions.div_ceil(64));
        
        if let Some(alloc_idx) =
            self.scan_summary1(order, mask, ant_start, ant_end) {
                return Some(alloc_idx);
            }

        // Final traversal, covering the entire memory region.
        if let Some(alloc_idx) =
            self.scan_summary1(order, mask, 0, total_regions.div_ceil(64)) {
                return Some(alloc_idx);
            }

        None
    }

    /// Helper to scan `summary1` from `s1_start` to `s1_end`.
    #[inline]
    fn scan_summary1(&self,
        order: Order,
        mask: usize,
        s1_start: usize,
        s1_end: usize) -> Option<AllocationId> {
        for (idx, s1_atomic) in self.summary
            .summary1[s1_start..s1_end]
            .iter()
            .enumerate() 
        {
            // Get the idx of the current block.
            let s1_idx = idx + s1_start;

            // Load the summary1 block and mask it to count only those words with
            // the required order
            // These words lead to summary0.
            let mut s1_block = s1_atomic.0.load(Acquire) & mask as u64;

            // Loop until there is no word with the required order.
            while s1_block != 0 {
                // The next lane (byte) to be searched.
                let lane = (s1_block.trailing_zeros() / 8) as usize;

                // Get the summary0 block corresponding to this lane.
                let s0_idx = s1_idx * 8 + lane;
                let s0_block = self.summary.load_summary0(s0_idx, mask);

                // Scan the summary0 block. If allocation was successful, return.
                let alloc_idx = self.scan_summary0_block(order, s0_idx, s0_block);
                if alloc_idx.is_some() { return alloc_idx; }

                // If allocation was unsuccessful, this lane was stale high or taken by other cores.
                // We reload the block and recalculate the current order of the lane in summary1.
                let word = self.summary.load_summary1(s1_idx, usize::MAX);
                let current_order = ((word >> (lane * 8)) as u8).trailing_ones() as usize;
                let s0_block = self.summary.load_summary0(s0_idx, usize::MAX);
                
                // Calculate the order of the s1 lane by checking the maximum order
                // in its corresponding s0 block.
                let new_order = self.summary0_max_order(s0_block);

                // Only update if new_order is less than the current order.
                // If it is equal, we RMW for nothing, if it is higher, we end up
                // writing a stale high summary.
                if new_order < current_order {
                    let new_order = if new_order == 0 { Order::from(0) } else { Order::translate(new_order - 1) };
                    let new_order_mask = !byte_lane_mask(lane) | place_lane_bits(new_order.raw(), lane);
                    self.summary.summary1[s1_idx].0.fetch_and(new_order_mask, AcqRel);                        
                    let s0_block = self.summary.load_summary0(s0_idx, usize::MAX);

                    // If a concurrent free occurs, we may have driven the summary stale low.
                    // Reconcile it if that is the case.
                    self.reconcile_summary1(
                        s1_idx,
                        s0_block,
                        new_order,
                        lane
                    );
                }

                // Remove the lowest set one from s1_block.
                s1_block &= s1_block - 1;
            }
        }

        None
    }

    /// Helper to scan a `summary0` block.
    #[inline(always)]
    fn scan_summary0_block(
        &self, 
        order: Order,
        s0_idx: usize,
        mut s0_block: usize,
    ) -> Option<AllocationId> {
        // Loop until all valid regions in this summary0 block have been checked.
        while s0_block != 0 {
            // Calculate the lane and idx of each region in the block.
            let region_lane = (s0_block.trailing_zeros() / 8) as usize;
            let region_idx = s0_idx * 8 + region_lane;

            let (alloc_idx, ord) = 
                self.regions[region_idx].alloc(order);

            // If allocation was successful, add the region id and return.
            if let Some(mut alloc_idx) = alloc_idx {
                // If the allocation was of order 9, update the summary.
                // There can be no free here.
                if order.as_num() == 9 {
                    let mask = !byte_lane_mask(region_lane);
                    self.summary.summary0[s0_idx].0.fetch_and(mask, AcqRel);
                }
                alloc_idx.set_region_id(region_idx);
                return Some(alloc_idx);
            }

            // If the allocation failed, update summary0
            let mask = !byte_lane_mask(region_lane) | place_lane_bits(ord.raw(), region_lane);
            let old_state = self.summary.summary0[s0_idx].0.fetch_and(mask, AcqRel);
            
            let mut old_order = 
                ((byte_lane_mask(region_lane) & old_state) >> (region_lane * 8)) as u8;
            old_order &= ord.raw();

            // If a free happened concurrently, we might end up leaving the state stale low.
            // Check the greatest free order of the region again.
            let check = self.regions[region_idx].greatest_free_order();

            // If it is higher, reconcile summary0 with the new order.
            if check > Order::from(old_order) {
                let mask = place_lane_bits(check.raw(), region_lane);
                self.summary.summary0[s0_idx].0.fetch_or(mask, AcqRel);

                // Also reconcile summary1.
                let s1_idx = s0_idx / 8;
                let lane = s0_idx % 8;
                let s1_mask = place_lane_bits(check.raw(), lane);

                self.summary.summary1[s1_idx].0.fetch_or(s1_mask, AcqRel);
            }

            s0_block &= s0_block - 1;
        }

        None
    }

    /// Helper to double-check a summary1 update and ensure it does not go stale-low.
    #[inline(always)]
    fn reconcile_summary1(
        &self,
        s1_idx: usize,
        s0_block: usize,
        order: Order,
        lane: usize
    ) {
        let order_check = self.summary0_max_order(s0_block);        
        if order_check > order.raw().trailing_ones() as usize {
            let mask = place_lane_bits(Order::translate(order_check - 1).raw(), lane);
            self.summary.summary1[s1_idx].0.fetch_or(mask, AcqRel);
        }
    }   

    #[inline(always)]
    fn summary0_max_order(&self, mut s0_block: usize) -> usize {
        // Calculate the order of the s1 lane by checking the maximum order
        // in its corresponding s0 block.
        let mut order = 0usize;
        while s0_block != 0 {
            s0_block &= !((SEARCH_MASK << order) as usize);
            order += 1;
        }

        order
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

    /// The first index of this core's reserved region.
    pub base_region: usize,

    /// The region that was last allocated from.
    pub last_alloc: usize,
}

impl Handle {
    /// Returns a new instantiated handle. This must only be called once per core, during
    /// initialization.
    pub fn new(core_id: usize, allocator: &'static GrabAlloc<'static>) -> Self {
        let reserved_space = allocator.config.reserved_regions_per_core;
        let base_region = reserved_space * core_id;
        
        // Ensure the base region is valid, otherwise searches can panic!
        debug_assert!(base_region < allocator.regions.len());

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
            // self.last_alloc = alloc_idx.get_region_idx();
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