use grab_alloc::core::types::AllocationId;

mod allocator_setup;
use allocator_setup::TestAllocator;

const FRAME_SIZE_BYTES: usize = 4096;
const GIB: usize = 1024 * 1024 * 1024;
const MEM_SIZE_BYTES: usize = 8 * GIB;
const CPU_COUNT: usize = 16;

const BYTES_PER_REGION: usize = 2 * 1024 * 1024;
const TOTAL_REGIONS: usize = MEM_SIZE_BYTES / BYTES_PER_REGION;

fn range(idx: AllocationId) -> (usize, usize) {
    let region_idx = idx.get_region_idx();
    let frame_idx = idx.get_frame_id();
    let pages = 1usize << idx.get_order().as_num();

    if idx.get_order().raw() == 0 {
        panic!("Order completely 0, frame_idx: {frame_idx}, region {region_idx}");
    }

    let start = region_idx * 512 + frame_idx;
    (start, start + pages)
}

#[test]
fn random_model() {
    let mut rng = 0x2545_F491_4F6C_DD1Du64;
    const NUM_FRAMES: usize = TOTAL_REGIONS * 512;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut allocator = TestAllocator::new(MEM_SIZE_BYTES, CPU_COUNT);

    for _ in 0..3000 {
        allocator.allocator.reset();
        let mut a = allocator.handle(0);
        let mut free = vec![true; NUM_FRAMES];
        let mut live: Vec<AllocationId> = Vec::new();

        for _ in 0..400 {
            if !live.is_empty() && next() % 100 < 45 {
                let idx = live.swap_remove(next() as usize % live.len());
                a.free(idx);
                let (start, end) = range(idx);
                free[start..end].fill(true);
            } else {
                let order = [0, 0, 0, 1, 1, 2, 3, 4, 5, 6, 9][next() as usize % 11];

                let can = (0..(NUM_FRAMES >> order))
                    .any(|p| free[p << order..(p + 1) << order].iter().all(|&f| f));

                let x = a.alloc(order);
                match x {
                    None => assert!(
                        !can,
                        "false OOM at order {order}, allocations {}",
                        live.len()
                    ),
                    Some(idx) => {
                        let (start, end) = range(idx);
                        assert!(
                            free[start..end].iter().all(|&f| f),
                            "overlap in order {order} at region idx {} | frame idx {}",
                            idx.get_region_idx(),
                            idx.get_frame_id()
                        );
                        free[start..end].fill(false);
                        live.push(idx);
                    }
                }
            }
        }
    }
}

#[test]
fn allocate_full_memory() {
    let mut allocator = TestAllocator::new(MEM_SIZE_BYTES, CPU_COUNT);

    let orders = vec![0, 1, 2, 3, 4, 5, 6, 9];
    for order in orders {
        allocator.allocator.reset();
        let count = MEM_SIZE_BYTES / (FRAME_SIZE_BYTES << order);
        let mut handle = allocator.handle(0);

        for i in 0..count {
            let idx = handle.alloc(order);
            assert!(
                idx.is_some(),
                "Failed allocation no. {} at order {}",
                i + 1,
                order
            );
        }
    }
}
