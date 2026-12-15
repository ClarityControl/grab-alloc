//! region.rs

use core::sync::atomic::{AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};

use crate::allocator::types::{AllocationId, Order};

pub const SEARCH_MASK: u64 = 0x0101_0101_0101_0101;

#[repr(align(64))]
pub struct Region2Mb {
    pub state: [AtomicU64; 8],
}

impl Region2Mb {
    #[allow(clippy::new_without_default)]
    pub const fn new() -> Self {
        Self { state: [const { AtomicU64::new(u64::MAX) }; 8] }
    }

    #[inline(always)]
    pub fn alloc(&self, order: Order) -> (Option<AllocationId>, Order) {
        assert!(order <= 9);

        if order > 6 {
            for node in self.state.iter() {
                if node.load(Acquire) != u64::MAX { return (None, Order::from(0x3F)); }
            }

            for (i, node) in self.state.iter().enumerate() {
                if node.compare_exchange(u64::MAX, 0, AcqRel, Relaxed).is_err() {
                    for node in &self.state[0..i] {
                        node.store(u64::MAX, Release);
                    }
                    return (None, Order::from(0));
                }
            }   

            let mut alloc_id = AllocationId::new();
            alloc_id.set_order(Order::from(0xFF));
            (Some(alloc_id), Order::from(0))     
        } else {
            let mut order_new = Order::from(0);

            for node_idx in 0..8 {
                let (alloc_idx, node_order) = self.alloc_in_256kb(order, node_idx);
                if alloc_idx.is_some() { return (alloc_idx, Order::from(0)); }
                order_new |= node_order;
            }

            (None, order_new)
        }
    }

    #[inline(always)]
    fn alloc_in_256kb(&self, order: Order, node_idx: usize) -> (Option<AllocationId>, Order) {
        let mut prev_state = self.state[node_idx].load(Acquire);
        if prev_state == 0 { return (None, Order::from(0)); }
   
        if order == 6 {
            if prev_state == u64::MAX {
                if let Err(prev) = self.state[node_idx].compare_exchange(
                    u64::MAX,
                    0,
                    AcqRel,
                    Relaxed
                ) {
                    return (None, self.node_order(prev));
                }
                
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

        loop {
            let mut shift = 1usize;
            let mut res = prev_state;
            for _ in 1..=order.as_num() {
                res &= res >> shift;
                shift <<= 1;

                if res == 0 { return (None, Order::from(shift as u8 - 1)); }
            }

            idx = res.trailing_zeros() as usize;

            let mask = order_shift << idx;
            prev_state = self.state[node_idx].fetch_and(!mask, AcqRel);
            if prev_state & mask == mask { break; }

            self.state[node_idx].fetch_or(prev_state & mask, AcqRel);
        }

        // Encode the order in the idx and return
        let frame_idx = idx + node_idx * 64;
        let mut alloc_id = AllocationId::new();
        alloc_id.set_frame_id(frame_idx);
        alloc_id.set_order(order);

        (Some(alloc_id), Order::from(0))
    }

    #[inline(always)]
    pub fn free(&self, id: AllocationId) -> Order {
        let order = id.get_order();
        if order == 9 {
            for node in &self.state {
                node.store(u64::MAX, Release);
            }
            
            return Order::from(0xFF);
        }

        let frame_id = id.get_frame_id();
        let node_idx = frame_id / 64;

        if order == 6 {
            self.state[node_idx].store(u64::MAX, Release);
            for node in &self.state {
                if node.load(Acquire) != u64::MAX {
                    return Order::from(0x7F);
                }
            }
            return Order::from(0xFF);
        }

        let start = frame_id % 64;
        let mask = ((1u64 << (1u64 << order.as_num())) - 1) << start;

        let state = self.state[node_idx].fetch_or(mask, AcqRel);
        let new_order = self.node_order(state | mask);

        if new_order.as_num() == 6 {
            for node in &self.state {
                if node.load(Acquire) != u64::MAX {
                    return new_order;
                }
            }
            return Order::from(0xFF);
        }

        new_order
    }

    #[inline(always)]
    fn node_order(&self, mut state: u64) -> Order{
        if state == 0 { return Order::from(0); }
        let mut shift = 1u64;

        for _ in 1..=6 {
            state &= state >> shift;
            shift <<= 1;

            if state == 0 { return Order::from(shift as u8 - 1); }
        }

        Order::from(0x7F)
    }

    #[inline(always)]
    pub fn greatest_free_order(&self) -> Order {
        let mut new_order = Order::from(0);
        let mut full_node_count = 0;
        for node_idx in 0..8 {
            let state = self.state[node_idx].load(Acquire);
            let node_order = self.node_order(state);
            if node_order == 0x7F { full_node_count += 1; }
            new_order |= node_order;
        }
        if full_node_count == 8 { new_order = Order::from(0xFF); }
        new_order
    }

    pub fn reset(&self) {
        for word in &self.state {
            word.store(u64::MAX, Release);
        }
    }
}