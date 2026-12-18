//! Concurrency stress tests for GRAB with quiescence checks.
//!
//! Run in release mode for useful coverage:
//!     cargo test --release --test stress -- --nocapture
//!
//! Many SHORT rounds are deliberate: later operations heal most stale-low summaries, so
//! what matters is how many quiescent snapshots are taken, not how long each round runs.
//! (Calibration: with the failure-path repair disabled, 40 long rounds of 100k ops found
//! nothing; 3000 rounds of 2k ops found it in under a second.)
//!
//! Environment knobs:
//!     STRESS_THREADS (default 4)   worker threads in the concurrent test
//!     STRESS_ITERS   (default 2000) operations per thread per round
//!     STRESS_ROUNDS  (default 3000) rounds (each round: run, check, drain, check)
//!     STRESS_REGIONS (default 64)  2 MiB regions (multiple of 64 and of the thread count)
//!     STRESS_SEED    (default 1)
//!
//! What each round does:
//! 1. Threads allocate random orders (0-6, 9) toward a full allocator, free random blocks
//!    (including blocks handed to them by other threads), and release some blocks whenever an
//!    allocation fails. That keeps memory near full, which is where the failure and repair
//!    paths run. A ground-truth bitmap, one flag per frame, asserts that no frame is ever
//!    handed out twice and that every block is in range and, for orders >= 6, aligned.
//! 2. QUIESCENT CHECKS, with no thread running and memory partly allocated:
//!    - no stale-low: every summary0 byte must contain every order the region really has,
//!      and every summary1 lane must contain every order of the 8 summary0 words below it.
//!      (Stale-high is allowed by design.)
//!    - extraction: allocating order 9 until failure must yield exactly the number of
//!      completely free regions, and order 6 exactly the number of completely free leaves,
//!      both counted from the ground truth. A shortfall means the allocator cannot find
//!      memory that exists (a stale-low summary).
//! 3. Everything is freed. Every frame bit must be set again (no leaked bits from a rollback)
//!    and every summary byte must be 0xFF.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};

use grab_alloc::{
    AllocationId, GrabAlloc, GrabConfig, GrabMetadata, Handle, PaddedAtomicU64, Region2Mb,
};

const FRAMES: usize = 512;
const LEAF: usize = 64;
type Mix = [(usize, u32); 8];
/// (order, weight). Small blocks dominate, like most real workloads.
const MIX_SMALL: Mix = [
    (0, 40),
    (1, 15),
    (2, 10),
    (3, 8),
    (4, 6),
    (5, 6),
    (6, 10),
    (9, 5),
];
/// Mostly order 6 and 9. This covers the repair path where a concurrent free produces exactly
/// the requested order; the small mix almost never reaches it.
const MIX_LARGE: Mix = [
    (0, 20),
    (1, 5),
    (2, 5),
    (3, 5),
    (4, 5),
    (5, 10),
    (6, 40),
    (9, 10),
];

fn env(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 11) % n as u64) as usize
    }
    fn order(&mut self, mix: &Mix) -> usize {
        let total: u32 = mix.iter().map(|m| m.1).sum();
        let mut r = self.below(total as usize) as u32;
        for &(order, weight) in mix {
            if r < weight {
                return order;
            }
            r -= weight;
        }
        unreachable!()
    }
}

#[derive(Clone, Copy)]
struct Blk {
    id: AllocationId,
    frame: usize,
    size: usize,
}

struct Fixture {
    alloc: &'static GrabAlloc<'static>,
    regions: &'static [Region2Mb],
    s0: &'static [PaddedAtomicU64],
    s1: &'static [PaddedAtomicU64],
    /// Ground truth: one flag per frame, true while a live block covers it.
    owned: Vec<AtomicBool>,
}

fn leak<T>(v: Vec<T>) -> &'static [T] {
    Box::leak(v.into_boxed_slice())
}

impl Fixture {
    fn new(regions: usize, cpus: usize) -> Self {
        assert!(
            regions.is_multiple_of(64),
            "regions must be a multiple of 64"
        );
        assert!(
            regions.is_multiple_of(cpus),
            "regions must divide evenly across cpus"
        );
        let r = leak((0..regions).map(|_| Region2Mb::new()).collect());
        let s0 = leak(
            (0..regions / 8)
                .map(|_| PaddedAtomicU64(AtomicU64::new(u64::MAX)))
                .collect(),
        );
        let s1 = leak(
            (0..regions / 64)
                .map(|_| PaddedAtomicU64(AtomicU64::new(u64::MAX)))
                .collect(),
        );
        let alloc: &'static GrabAlloc<'static> = Box::leak(Box::new(GrabAlloc::new(
            GrabMetadata {
                regions: r,
                summary0: s0,
                summary1: s1,
            },
            GrabConfig {
                page_count: regions * FRAMES,
                cpu_count: cpus,
                reserved_regions_per_core: regions / cpus,
            },
        )));
        Self {
            alloc,
            regions: r,
            s0,
            s1,
            owned: (0..regions * FRAMES)
                .map(|_| AtomicBool::new(false))
                .collect(),
        }
    }

    /// Validate a block returned by the allocator and mark its frames as owned.
    /// Panics on double allocation, out-of-range, misalignment or a leaf-crossing block.
    fn claim(&self, id: AllocationId, order: usize) -> Blk {
        let frame = id.get_region_idx() * FRAMES + id.get_frame_id();
        // Orders 7 and 8 are never requested by this test.
        let size = 1usize << order;
        assert!(
            frame + size <= self.owned.len(),
            "out-of-range block: frame {frame} order {order}"
        );
        if order >= 6 {
            assert!(
                frame.is_multiple_of(size),
                "misaligned block: frame {frame} order {order}"
            );
        } else {
            assert!(
                frame / LEAF == (frame + size - 1) / LEAF,
                "block crosses a 64-frame leaf: frame {frame} order {order}"
            );
        }
        for f in frame..frame + size {
            assert!(
                !self.owned[f].swap(true, SeqCst),
                "DOUBLE ALLOCATION: frame {f} (block frame {frame} order {order}) was already live"
            );
        }
        Blk { id, frame, size }
    }

    /// Clear the ground truth for a block. Must happen BEFORE the allocator free, so a
    /// concurrent re-allocation of the same frames never sees a stale flag.
    fn release(&self, b: &Blk) {
        for f in b.frame..b.frame + b.size {
            self.owned[f].store(false, SeqCst);
        }
    }

    fn free_regions(&self) -> usize {
        self.owned
            .chunks(FRAMES)
            .filter(|c| c.iter().all(|f| !f.load(SeqCst)))
            .count()
    }

    fn free_leaves(&self) -> usize {
        self.owned
            .chunks(LEAF)
            .filter(|c| c.iter().all(|f| !f.load(SeqCst)))
            .count()
    }

    /// Stale-low checks against the real region state. Quiescent use only.
    fn stale_low_violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut truth_or = vec![0u8; self.s0.len()];
        for (r, region) in self.regions.iter().enumerate() {
            let truth = region.greatest_free_order().raw();
            let byte = (self.s0[r / 8].0.load(SeqCst) >> ((r % 8) * 8)) as u8;
            if byte & truth != truth {
                out.push(format!(
                    "summary0 STALE-LOW: region {r}: byte {byte:#04x} lacks truth {truth:#04x}"
                ));
            }
            truth_or[r / 8] |= truth;
        }
        for (w, &t) in truth_or.iter().enumerate() {
            let lane = (self.s1[w / 8].0.load(SeqCst) >> ((w % 8) * 8)) as u8;
            if lane & t != t {
                out.push(format!(
                    "summary1 STALE-LOW: summary0 word {w}: lane {lane:#04x} lacks truth {t:#04x}"
                ));
            }
        }
        out
    }

    /// Everything is free: every frame bit set, every summary byte 0xFF.
    fn all_free_violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (r, region) in self.regions.iter().enumerate() {
            for (n, node) in region.state.iter().enumerate() {
                let v = node.load(SeqCst);
                if v != u64::MAX {
                    out.push(format!("LEAKED BITS: region {r} node {n} = {v:#018x}"));
                }
            }
        }
        for (w, word) in self.s0.iter().enumerate() {
            let v = word.0.load(SeqCst);
            if v != u64::MAX {
                out.push(format!("summary0 word {w} = {v:#018x}, expected all ones"));
            }
        }
        for (w, word) in self.s1.iter().enumerate() {
            let v = word.0.load(SeqCst);
            if v != u64::MAX {
                out.push(format!("summary1 word {w} = {v:#018x}, expected all ones"));
            }
        }
        out
    }

    /// Allocate `order` until failure and compare with the ground-truth count. Single thread.
    fn extraction_check(&self, order: usize, round: usize) {
        let expected = if order == 9 {
            self.free_regions()
        } else {
            self.free_leaves()
        };
        let mut h = Handle::new(0, self.alloc);
        let mut got = Vec::new();
        while let Some(id) = h.alloc(order) {
            got.push(self.claim(id, order));
        }
        assert_eq!(
            got.len(),
            expected,
            "round {round}: order {order} extraction found {} of {expected} truly free blocks \
             (summary went stale-low)",
            got.len()
        );
        for b in got {
            self.release(&b);
            h.free(b.id);
        }
    }
}

fn free_one(
    fx: &Fixture,
    h: &mut Handle,
    held: &mut Vec<Blk>,
    pool: &Mutex<Vec<Blk>>,
    rng: &mut Rng,
) {
    // One free in five takes a block that another thread handed over (cross-thread free).
    let from_pool = rng.below(5) == 0;
    let blk = if from_pool {
        pool.lock().unwrap().pop()
    } else {
        None
    };
    let blk = blk.or_else(|| {
        if held.is_empty() {
            None
        } else {
            let i = rng.below(held.len());
            Some(held.swap_remove(i))
        }
    });
    if let Some(b) = blk {
        fx.release(&b);
        h.free(b.id);
    }
}

fn worker(
    fx: &Fixture,
    tid: usize,
    iters: usize,
    seed: u64,
    pool: &Mutex<Vec<Blk>>,
    mix: &Mix,
) -> Vec<Blk> {
    let mut h = Handle::new(tid, fx.alloc);
    let mut rng = Rng::new(seed ^ ((tid as u64 + 1) * 0xA076_1D64_78BD_642F));
    let mut held: Vec<Blk> = Vec::new();
    for _ in 0..iters {
        if rng.below(100) < 70 {
            let order = rng.order(mix);
            match h.alloc(order) {
                Some(id) => {
                    let b = fx.claim(id, order);
                    if rng.below(10) == 0 {
                        pool.lock().unwrap().push(b);
                    } else {
                        held.push(b);
                    }
                }
                None => {
                    // Allocator is (nearly) full: give back a slice of what we hold.
                    for _ in 0..held.len() / 8 + 1 {
                        free_one(fx, &mut h, &mut held, pool, &mut rng);
                    }
                }
            }
        } else {
            free_one(fx, &mut h, &mut held, pool, &mut rng);
        }
    }
    held
}

fn run(threads: usize, rounds: usize, iters: usize, regions: usize, seed: u64, mix: &Mix) {
    let fx = Fixture::new(regions, threads);
    for round in 0..rounds {
        let pool = Mutex::new(Vec::new());
        let round_seed = seed.wrapping_add(round as u64 * 1_000_003);
        let mut held: Vec<Blk> = std::thread::scope(|s| {
            let joins: Vec<_> = (0..threads)
                .map(|t| {
                    let fx = &fx;
                    let pool = &pool;
                    s.spawn(move || worker(fx, t, iters, round_seed, pool, mix))
                })
                .collect();
            joins
                .into_iter()
                .flat_map(|j| j.join().expect("worker panicked"))
                .collect()
        });
        held.extend(pool.into_inner().unwrap());

        let live: usize = held.iter().map(|b| b.size).sum();

        // Quiescent checks, memory still partly allocated.
        let v = fx.stale_low_violations();
        assert!(
            v.is_empty(),
            "round {round}: {} stale-low violations ({:.1}% of memory live), first few:\n{}",
            v.len(),
            100.0 * live as f64 / (regions * FRAMES) as f64,
            v.iter().take(8).cloned().collect::<Vec<_>>().join("\n")
        );
        fx.extraction_check(9, round);
        fx.extraction_check(6, round);

        // Drain everything and check the empty state.
        let mut h = Handle::new(0, fx.alloc);
        for b in held {
            fx.release(&b);
            h.free(b.id);
        }
        let v = fx.all_free_violations();
        assert!(
            v.is_empty(),
            "round {round}: state not clean after freeing everything:\n{}",
            v.iter().take(8).cloned().collect::<Vec<_>>().join("\n")
        );
        if round % 500 == 0 {
            eprintln!(
                "round {round}: ok ({:.0}% live at quiescence, {threads} threads)",
                100.0 * live as f64 / (regions * FRAMES) as f64
            );
        }
    }
}

/// Deterministic sanity run: if this fails the invariants themselves are wrong or the
/// allocator has a sequential bug, independent of any race.
#[test]
fn single_thread_quiescent() {
    for seed in 0..50 {
        run(
            1,
            env("STRESS_ROUNDS", 3000).min(500),
            env("STRESS_ITERS", 2000),
            env("STRESS_REGIONS", 64),
            env("STRESS_SEED", seed) as u64,
            &MIX_SMALL,
        );
    }
}

#[test]
fn concurrent_quiescent() {
    for seed in 0..50 {
        run(
            env("STRESS_THREADS", 4),
            env("STRESS_ROUNDS", 3000),
            env("STRESS_ITERS", 2000),
            env("STRESS_REGIONS", 64),
            env("STRESS_SEED", seed) as u64,
            &MIX_SMALL,
        );
    }
}

#[test]
fn concurrent_quiescent_large_orders() {
    for seed in 0..50 {
        run(
            env("STRESS_THREADS", 4),
            env("STRESS_ROUNDS", 3000),
            env("STRESS_ITERS", 2000),
            env("STRESS_REGIONS", 64),
            env("STRESS_SEED", seed) as u64,
            &MIX_LARGE,
        );
    }
}
