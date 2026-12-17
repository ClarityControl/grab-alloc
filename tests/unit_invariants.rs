//! tests/unit_invariants.rs
//! Layer 1: Deterministic unit & boundary tests for Order, AllocationId,
//! Region2Mb, and Hoarder.

use hoarder::allocator::{
    region::Region2Mb,
    types::{AllocationId, Order},
};

#[test]
fn order_translation_and_encoding_roundtrip() {
    for raw in 0..=6usize {
        let ord = Order::translate(raw);
        assert_eq!(ord.as_num(), raw, "unexpected as_num for raw order {raw}");
        assert_eq!(ord.raw(), (1 << (raw + 1)) - 1);
    }

    // Order 9 sentinel
    let full_region_order = Order::from(0xFF);
    assert_eq!(full_region_order.as_num(), 9);
    assert_eq!(full_region_order.raw(), 0xFF);
}

#[test]
fn allocation_id_bit_packing_roundtrip() {
    let test_cases = [
        (0usize, 0usize, Order::translate(0)),
        (63usize, 1usize, Order::translate(1)),
        (511usize, 12usize, Order::translate(6)),
        (0usize, 1024usize, Order::from(0xFF)),
    ];

    for (frame_idx, region_idx, order) in test_cases {
        let mut id = AllocationId::new();
        id.set_frame_id(frame_idx);
        id.set_order(order);
        id.set_region_id(region_idx);

        assert_eq!(id.get_frame_id(), frame_idx);
        assert_eq!(id.get_order().raw(), order.raw());
        assert_eq!(id.get_region_idx(), region_idx);
    }
}

#[test]
fn region_2mb_small_and_large_alloc_free_cycle() {
    let region = Region2Mb::new();

    // Allocate an order-0 (1-page) and order-2 (4-page) block
    let (id0, _) = region.alloc(Order::translate(0));
    let id0 = id0.expect("expected order-0 allocation in fresh 2MiB region");
    assert_eq!(id0.get_order().raw(), Order::translate(0).raw());

    let (id2, _) = region.alloc(Order::translate(2));
    let id2 = id2.expect("expected order-2 allocation in fresh 2MiB region");
    assert_eq!(id2.get_order().raw(), Order::translate(2).raw());

    // Ensure non-overlapping frame IDs
    let f0 = id0.get_frame_id();
    let f2 = id2.get_frame_id();
    assert!(
        f2 > f0 || f0 >= f2 + 4,
        "allocated spans overlapped: f0={f0} (len 1), f2={f2} (len 4)"
    );

    // Free both and confirm region is not full anymore
    let _ = region.free(id0);
    let _ = region.free(id2);
    assert_ne!(region.greatest_free_order().raw(), 0);

    // Reset and verify full 2 MiB (order > 6) allocation works on a clean region
    region.reset();
    let (full_id, _) = region.alloc(Order::translate(9));
    let full_id = full_id.expect("expected full-region allocation after reset");
    assert_eq!(full_id.get_order().raw(), 0xFF);

    // Second full-region allocation on same region must fail while held
    let (second_full, _) = region.alloc(Order::translate(9));
    assert!(second_full.is_none());

    // Freeing full region restores availability
    let _ = region.free(full_id);
    let (after_free_full, _) = region.alloc(Order::translate(9));
    assert!(after_free_full.is_some());
}
