pub mod allocator;

use std::sync::atomic::{AtomicU16, AtomicU64};

use allocator::hoarder::{Handle, Hoarder};

use crate::allocator::{hoarder::{AllocatorConfig, HoarderMetadata, PaddedAtomicU64}, region::Region2Mb};

fn main() {
    bench_sizes_alloc_only();
}

const CPU_COUNT: usize = 1;
const REGION_SIZE: usize = 1024 * 1024 * 1024;
const PAGE_SIZE: usize = 4096;

fn bench_sizes_alloc_only() {
    let config = AllocatorConfig {
        page_count: REGION_SIZE / PAGE_SIZE,
        cpu_count: CPU_COUNT,
        min_regions_held: 8,
        reserved_space_per_core: 16,
    };

    const TOTAL_REGIONS: usize = REGION_SIZE / (2 * 1024 * 1024);

    let regions: &'static mut [Region2Mb; TOTAL_REGIONS] =
    Box::leak(Box::new(
        core::array::from_fn(|_| Region2Mb::new())
    ));

    // Region ownership
    let owner: &'static [AtomicU16; TOTAL_REGIONS] =
        Box::leak(Box::new(
            core::array::from_fn(|_| AtomicU16::new(u16::MAX))
        ));

    // Per-core allocation ranges
    let range: &'static [[AtomicU64; 2]; CPU_COUNT] =
        Box::leak(Box::new(
            core::array::from_fn(|_| [
                AtomicU64::new(0),
                AtomicU64::new(0),
            ])
        ));

    // Free region bitmap
    let level0: &'static [AtomicU64; TOTAL_REGIONS / 64] =
        Box::leak(Box::new(
            core::array::from_fn(|_| AtomicU64::new(u64::MAX))
        ));

    // First-level availability summary
    let summary0: &'static [PaddedAtomicU64; TOTAL_REGIONS / 8] =
        Box::leak(Box::new(
            core::array::from_fn(|_| PaddedAtomicU64(AtomicU64::new(u64::MAX)))
        ));

    // Second-level availability summary
    let summary1: &'static [PaddedAtomicU64; TOTAL_REGIONS / 64] =
        Box::leak(Box::new(
            core::array::from_fn(|_| PaddedAtomicU64(AtomicU64::new(u64::MAX)))
        ));

    let metadata = HoarderMetadata {
        regions: &mut regions[..],
        owner: &owner[..],
        range: &range[..],
        level0: &level0[..],
        summary0: &summary0[..],
        summary1: &summary1[..],
    };

    let hoarder: &'static Hoarder<'static> =
        Box::leak(Box::new(Hoarder::new(metadata, config)));

    for size in 0..7 {
        println!("ORDER: {size}");
        hoarder.reset();
        let owned: &'static mut [u64; TOTAL_REGIONS / 64] = Box::leak(Box::new([0u64; TOTAL_REGIONS / 64]));

        let count = REGION_SIZE / (PAGE_SIZE << size);
        let mut forest = Handle::new(0, owned, hoarder);
        for i in 0..count {
            let idx = core::hint::black_box(&mut forest)
                .alloc(core::hint::black_box(size))
                .unwrap();

            let region = idx.get_region_idx();
            let order = idx.get_order().as_num();
            let frame = idx.get_frame_id();

            assert_eq!(region, i / (512 >> size));
            assert_eq!(order, size);

            // println!("{} {} {}", idx.get_region_idx(), idx.get_order().as_num(), idx.get_frame_id());
        }
    }

    println!("TEST COMPLETED SUCCESSFULLY!");
}
