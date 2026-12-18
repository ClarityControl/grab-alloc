//! region.rs
//!
//! Defines and implements [`Region2Mb`].

use core::sync::atomic::{
    AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};

use crate::core::types::{AllocationId, Order};

/// A representation of a 2MiB region.
///
/// `Region2Mb` represents a 2MiB region broken down into individual 4KiB pages.
/// The state is represented via 8 nodes, each represented using [`AtomicU64`].
/// Each frame of a node represents an individual 4KiB page. `1` indicates availability,
/// while `0` indicates that a frame is unavailable.
#[repr(align(64))]
pub struct Region2Mb {
    pub state: [AtomicU64; 8],
}

impl Region2Mb {
    /// Creates a new region, with all frames available.
    #[allow(clippy::new_without_default)]
    pub const fn new() -> Self {
        Self {
            state: [const { AtomicU64::new(u64::MAX) }; 8],
        }
    }

    /// Attempt to allocate a region of order `order`. Supported orders
    /// include 0-6 and 9; orders 7 and 8 do not have an independent path
    /// and are always treated as an order 9 allocation.
    ///
    /// Returns an [`AllocationId`] if successful, along with an [`Order`].
    /// The [`AllocationId`] is wrapped in an [`Option`], with [`None`] indicating
    /// failure due to unavailability of the desired order.
    ///
    /// A valid returned [`AllocationId`] indicates that the allocation was successful.
    /// Else, the returned order represents an upper bound on the maximum available order
    /// in this region.
    ///
    /// Note that the returned contiguous allocation is not guaranteed to be aligned for
    /// orders 1-5. Orders 6 and 9 are always aligned.
    #[inline(always)]
    pub fn alloc(&self, order: Order) -> (Option<AllocationId>, Order) {
        if order.as_num() > 6 {
            // Ensure that all nodes really are free.
            for node in self.state.iter() {
                if node.load(Acquire) != u64::MAX {
                    return (None, Order::from(0x7F));
                }
            }

            // If nodes are all free, attempt to allocate the entire region, one node at a time.
            for (i, node) in self.state.iter().enumerate() {
                // If a compare_exchange fails, another core allocated before us.
                // Roll back all changes.
                if node.compare_exchange(u64::MAX, 0, AcqRel, Relaxed).is_err() {
                    for node in &self.state[0..i] {
                        node.store(u64::MAX, Release);
                    }

                    // The region is not necessarily completely unavailable.
                    // However, the core allocator code always calculates the greatest free order
                    // anyways, so this should be fine for now.
                    return (None, Order::from(0x7F));
                }
            }

            // If allocation was successful, return the allocation id.
            let mut alloc_id = AllocationId::new();
            alloc_id.set_order(Order::from(0xFF));
            (Some(alloc_id), Order::from(0))
        } else {
            // Track the maximum available order across all nodes if allocation fails.
            let mut order_new = Order::from(0);

            for node_idx in 0..8 {
                let (alloc_idx, node_order) = self.alloc_in_256kb(order, node_idx);
                if alloc_idx.is_some() {
                    return (alloc_idx, Order::from(0));
                }
                order_new |= node_order;
            }

            (None, order_new)
        }
    }

    /// Allocate within a node.
    ///
    /// Returns an [`AllocationId`] if successful, along with an [`Order`].
    /// The [`AllocationId`] is wrapped in an [`Option`], with [`None`] indicating
    /// failure due to unavailability of the desired order.
    ///
    /// A valid returned [`AllocationId`] indicates that the allocation was successful,
    /// and the returned order can be ignored. Else, the returned order represents
    /// the actual maximum available order in this node.
    #[inline(always)]
    fn alloc_in_256kb(&self, order: Order, node_idx: usize) -> (Option<AllocationId>, Order) {
        let mut prev_state = self.state[node_idx].load(Acquire);

        // Fast path for order 6.
        if order.as_num() == 6 {
            // An allocation of order 6 is possible only if the previous state
            // is completely free.
            if prev_state == u64::MAX {
                // Attempt to do a single compare_exchange. Failure indicates
                // that another core allocated here before us.
                if let Err(prev) =
                    self.state[node_idx].compare_exchange(u64::MAX, 0, AcqRel, Relaxed)
                {
                    return (None, self.node_order(prev));
                }

                // On success, return the allocation id.
                let mut id = AllocationId::new();
                id.set_frame_id(node_idx * 64);
                id.set_order(order);
                return (Some(id), Order::from(0));
            } else {
                return (None, self.node_order(prev_state));
            }
        }

        let order_shift = (1u64 << (1u64 << order.as_num())) - 1;
        let mut idx;

        // Allocation loop that runs as long as the requested order is
        // available in this node.
        loop {
            // If the previous state was completely allocated, no allocations are possible.
            if prev_state == 0 {
                return (None, Order::from(0));
            }

            let mut shift = 1usize;
            let mut res = prev_state;

            // Folding loop that sets only those bits from where
            // a contiguous allocation of the requested order is possible.
            for _ in 1..=order.as_num() {
                res &= res >> shift;
                shift <<= 1;

                // If the folded state at this order is 0, all orders above and
                // including this are guaranteed to be unavailable.
                // Return the maximum order.
                if res == 0 {
                    return (None, Order::from(shift as u8 - 1));
                }
            }

            // The starting index of the first available region.
            idx = res.trailing_zeros() as usize;

            // Construct a mask of the required order at the calculated index and
            // mask those bits using fetch_and. Simultaneously, load the state of
            // the node just before the mask.
            let mask = order_shift << idx;
            prev_state = self.state[node_idx].fetch_and(!mask, AcqRel);

            // If the state of the node ANDed with the mask is equal to the mask,
            // it indicates that no other concurrent allocations modified our
            // desired bits. Our allocation is valid.
            if prev_state & mask == mask {
                break;
            }

            // Otherwise, we must roll back our changes.
            // prev_state & mask exposes only those bits that were modified by our
            // allocation and not any other, we reset those bits.
            self.state[node_idx].fetch_or(prev_state & mask, AcqRel);
        }

        // Encode the order and frame_idx and return.
        // The region_idx will be set by the caller.
        let frame_idx = idx + node_idx * 64;
        let mut alloc_id = AllocationId::new();
        alloc_id.set_frame_id(frame_idx);
        alloc_id.set_order(order);

        (Some(alloc_id), Order::from(0))
    }

    /// Free an allocation.
    ///
    /// Returns an [`Order`] representing the new maximum order available in
    /// this node. If the node is fully freed, it can return a higher order
    /// representing the maximum available order in the region.
    ///
    /// # Preconditions
    /// Note that this method DOES NOT guard against double frees or invalid
    /// allocation IDs. The responsibility of preventing double frees is deferred
    /// to the virtual memory manager, and this function assumes that the [`AllocationId`]
    /// passed to it is completely valid and has not been modified. Ensuring this is
    /// the responsibility of the caller.
    #[inline(always)]
    pub fn free(&self, id: AllocationId) -> Order {
        let order = id.get_order();

        // Order 9 fast path.
        if order.as_num() == 9 {
            for node in &self.state[0..7] {
                node.store(u64::MAX, Release);
            }

            // Prevents a bug where it is possible for an allocation
            // to miss the updated state. A full store-load barrier is necessary.
            // Swap only provides this barrier on x86.
            self.state[7].swap(u64::MAX, AcqRel);
            return Order::from(0xFF);
        }

        // Identify the node ID.
        let frame_id = id.get_frame_id();
        let node_idx = frame_id / 64;

        // Order 6 fast path.
        if order.as_num() == 6 {
            // Prevents a small bug where it is possible for an allocation
            // to miss the updated state. A full store-load barrier is necessary.
            self.state[node_idx].swap(u64::MAX, AcqRel);

            // Check whether all other nodes are also free, if yes, we
            // can update the region as fully free.
            for node in &self.state {
                if node.load(Acquire) != u64::MAX {
                    return Order::from(0x7F);
                }
            }
            return Order::from(0xFF);
        }

        // Identify the starting frame ID within the node and mask the
        // appropriate bits.
        let start = frame_id % 64;
        let mask = ((1u64 << (1u64 << order.as_num())) - 1) << start;
        let state = self.state[node_idx].fetch_or(mask, AcqRel);

        // If we freed this node completely, we must check if other nodes are
        // also completely free to avoid a stale low.
        if (state | mask) == u64::MAX {
            for node in &self.state {
                if node.load(Acquire) != u64::MAX {
                    return Order::from(0x7F);
                }
            }
            return Order::from(0xFF);
        }

        // Else, we can calculate the new maximum order of this node and return it.
        self.node_order(state | mask)
    }

    /// Helper to calculate the maximum available order in a node.
    #[inline(always)]
    fn node_order(&self, mut state: u64) -> Order {
        if state == 0 {
            return Order::from(0);
        }
        let mut shift = 1u64;

        for _ in 1..=6 {
            state &= state >> shift;
            shift <<= 1;

            if state == 0 {
                return Order::from(shift as u8 - 1);
            }
        }

        Order::from(0x7F)
    }

    /// Calculates the greatest available order in this region.
    #[inline(always)]
    pub fn greatest_free_order(&self) -> Order {
        let mut new_order = Order::from(0);

        // Counts number of nodes that are completely empty.
        let mut full_node_count = 0;

        // Loop across all nodes and calculate maximum order.
        for node_idx in 0..8 {
            let state = self.state[node_idx].load(Acquire);
            let node_order = self.node_order(state);
            if node_order.raw() == 0x7F {
                full_node_count += 1;
            }
            new_order |= node_order;
        }

        // If all nodes are completely empty, that means order 9 is available.
        if full_node_count == 8 {
            new_order = Order::from(0xFF);
        }
        new_order
    }

    /// Reset all nodes and free all frames.
    pub fn reset(&self) {
        for word in &self.state {
            word.store(u64::MAX, Release);
        }
    }
}
