//! Concurrency coverage for allocation ownership, summaries, and cross-handle frees.

mod allocator_setup;

use std::sync::{Barrier, Mutex};

use allocator_setup::TestAllocator;
use hoarder::allocator::types::AllocationId;

const REGION_BYTES: usize = 2 * 1024 * 1024;
const THREADS: usize = 4;
const REGIONS: usize = 64;

fn allocation_range(id: AllocationId) -> (usize, usize) {
    let start = id.get_region_idx() * 512 + id.get_frame_id();
    let pages = 1usize << id.get_order().as_num();
    (start, start + pages)
}

fn assert_disjoint(ids: &[AllocationId]) {
    let mut ranges: Vec<_> = ids.iter().copied().map(allocation_range).collect();
    ranges.sort_unstable();
    for pair in ranges.windows(2) {
        assert!(pair[0].1 <= pair[1].0, "overlapping allocations: {pair:?}");
    }
}

#[test]
fn parallel_mixed_orders_and_cross_handle_frees() {
    const ROUNDS: usize = 8;
    const ORDERS: [usize; 7] = [0, 1, 2, 6, 7, 8, 9];

    let mut test_allocator = TestAllocator::new(REGIONS * REGION_BYTES, THREADS, 2);
    let slots: Vec<Mutex<Vec<AllocationId>>> =
        (0..THREADS).map(|_| Mutex::new(Vec::new())).collect();
    let barrier = Barrier::new(THREADS);

    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for core in 0..THREADS {
            let mut handle = test_allocator.handle(core);
            let slots = &slots;
            let barrier = &barrier;
            workers.push(scope.spawn(move || {
                for round in 0..ROUNDS {
                    for (i, _) in ORDERS.iter().copied().enumerate() {
                        // Rotate the order sequence so simultaneous requests contend
                        // on different region/order summaries across rounds.
                        let order = ORDERS[(i + round + core) % ORDERS.len()];
                        let id = handle.alloc(order).unwrap_or_else(|| {
                            panic!("allocation failed: core={core}, order={order}")
                        });
                        assert_eq!(id.get_order().as_num(), if order >= 7 { 9 } else { order });
                        slots[core].lock().unwrap().push(id);
                    }

                    barrier.wait();
                    if core == 0 {
                        let live: Vec<_> = slots
                            .iter()
                            .flat_map(|slot| {
                                slot.lock().unwrap().iter().copied().collect::<Vec<_>>()
                            })
                            .collect();
                        assert_eq!(live.len(), THREADS * ORDERS.len());
                        assert_disjoint(&live);
                    }
                    barrier.wait();

                    // Each handle frees another core's allocations, exercising
                    // remote frees and concurrent summary repair.
                    let victim = (core + 1) % THREADS;
                    let ids = std::mem::take(&mut *slots[victim].lock().unwrap());
                    for id in ids {
                        handle.free(id);
                    }
                    barrier.wait();
                }
            }));
        }
        for worker in workers {
            worker.join().unwrap();
        }
    });

    assert!(slots.iter().all(|slot| slot.lock().unwrap().is_empty()));
}

#[test]
fn parallel_page_allocations_are_unique_and_reusable() {
    const PER_THREAD: usize = 1024;
    let mut test_allocator = TestAllocator::new(REGIONS * REGION_BYTES, THREADS, 2);
    let slots: Vec<Mutex<Vec<AllocationId>>> = (0..THREADS)
        .map(|_| Mutex::new(Vec::with_capacity(PER_THREAD)))
        .collect();
    let barrier = Barrier::new(THREADS);

    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for core in 0..THREADS {
            let mut handle = test_allocator.handle(core);
            let slots = &slots;
            let barrier = &barrier;
            workers.push(scope.spawn(move || {
                for _ in 0..PER_THREAD {
                    slots[core]
                        .lock()
                        .unwrap()
                        .push(handle.alloc(0).expect("parallel order-0 allocation failed"));
                }

                barrier.wait();
                if core == 0 {
                    let live: Vec<_> = slots
                        .iter()
                        .flat_map(|slot| slot.lock().unwrap().iter().copied().collect::<Vec<_>>())
                        .collect();
                    assert_eq!(live.len(), THREADS * PER_THREAD);
                    assert_disjoint(&live);
                }
                barrier.wait();

                // Free from a different handle, then allocate again to catch
                // summary states that incorrectly report exhausted regions.
                let victim = (core + 1) % THREADS;
                let ids = std::mem::take(&mut *slots[victim].lock().unwrap());
                for id in ids {
                    handle.free(id);
                }
                barrier.wait();

                for _ in 0..PER_THREAD {
                    slots[core].lock().unwrap().push(
                        handle
                            .alloc(0)
                            .expect("allocation failed after concurrent frees"),
                    );
                }
            }));
        }
        for worker in workers {
            worker.join().unwrap();
        }
    });

    let live: Vec<_> = slots
        .iter()
        .flat_map(|slot| slot.lock().unwrap().iter().copied().collect::<Vec<_>>())
        .collect();
    assert_eq!(live.len(), THREADS * PER_THREAD);
    assert_disjoint(&live);
}
