use hoarder::allocator::{
    hoarder::{AllocatorConfig, Hoarder, HoarderMetadata, Handle, PaddedAtomicU64},
    region::Region2Mb,
};

use core::sync::atomic::{AtomicU64, AtomicU16};

pub struct TestAllocator {
    pub allocator: &'static Hoarder<'static>,
    num_regions: usize,
    cpu_count: usize,
}

impl TestAllocator {
    pub fn new(mem_size_bytes: usize, cpu_count: usize, min_regions_held: usize) -> Self {
        const FRAME_SIZE_BYTES: usize = 4096;
        const BYTES_PER_REGION: usize = 2 * 1024 * 1024;

        let num_regions = mem_size_bytes / BYTES_PER_REGION;
        let reserved_space_per_core = num_regions / cpu_count;

        let regions: &'static mut [Region2Mb] =
            Box::leak(
                (0..num_regions)
                    .map(|_| Region2Mb::new())
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            );
        let summary0: &'static [PaddedAtomicU64] = Box::leak(
            (0..num_regions.div_ceil(8))
                .map(|_| PaddedAtomicU64(AtomicU64::new(u64::MAX)))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        let summary1: &'static [PaddedAtomicU64] = Box::leak(
            (0..num_regions.div_ceil(64))
                .map(|_| PaddedAtomicU64(AtomicU64::new(u64::MAX)))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        let level0: &'static [AtomicU64] = Box::leak(
            (0..num_regions.div_ceil(64))
                .map(|_| AtomicU64::new(u64::MAX))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        let owner: &'static [AtomicU16] = Box::leak(
            (0..num_regions)
                .map(|_| AtomicU16::new(u16::MAX))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        let range: &'static [[AtomicU64; 2]] = Box::leak(
            (0..cpu_count)
                .map(|_| [AtomicU64::new(0), AtomicU64::new(0)])
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );

        let metadata = HoarderMetadata {
            regions,
            summary0,
            summary1,
            level0,
            owner,
            range,
        };

        let config = AllocatorConfig {
            page_count: mem_size_bytes / FRAME_SIZE_BYTES,
            cpu_count,
            min_regions_held,
            reserved_space_per_core,
        };

        let allocator: &'static Hoarder<'static> =
            Box::leak(Box::new(Hoarder::new(metadata, config)));

        Self {
            allocator,
            num_regions,
            cpu_count,
        }
    }

    pub fn handle(&mut self, core_id: usize) -> Handle {
        let owned: &'static mut [u64] =
            Box::leak(vec![0u64; self.num_regions.div_ceil(64)].into_boxed_slice());
        Handle::new(core_id, owned, self.allocator)
    }
}