use grab_alloc::core::{
    allocator::{GrabConfig, GrabAlloc, GrabMetadata, Handle, PaddedAtomicU64},
    region::Region2Mb,
};

use core::sync::atomic::{AtomicU64};

pub struct TestAllocator {
    pub allocator: &'static GrabAlloc<'static>,
}

impl TestAllocator {
    pub fn new(mem_size_bytes: usize, cpu_count: usize) -> Self {
        const FRAME_SIZE_BYTES: usize = 4096;
        const BYTES_PER_REGION: usize = 2 * 1024 * 1024;

        let num_regions = mem_size_bytes / BYTES_PER_REGION;
        let reserved_regions_per_core = num_regions / cpu_count;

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

        let metadata = GrabMetadata {
            regions,
            summary0,
            summary1,
        };

        let config = GrabConfig {
            page_count: mem_size_bytes / FRAME_SIZE_BYTES,
            cpu_count,
            reserved_regions_per_core,
        };

        let allocator: &'static GrabAlloc<'static> =
            Box::leak(Box::new(GrabAlloc::new(metadata, config)));

        Self {
            allocator,
        }
    }

    pub fn handle(&mut self, core_id: usize) -> Handle {
        Handle::new(core_id, self.allocator)
    }
}