//! GRAB vs LLFree benchmark runner: one binary, every workload, both allocators.
//!
//! Both allocators are driven through the same `WorkerAlloc` trait object with `#[inline(never)]`
//! calls in every timed loop, so call overhead is identical for both.
//!
//! Scaling workloads (per-thread ns per operation, averaged over threads):
//! - `bulk`: every thread allocates a batch, then frees it. Repeated `2^order` times.
//! - `repeat`: every thread holds a warm-up batch, then allocates and frees one block in a loop.
//! - `rand`: bulk, but the blocks are shuffled between threads before they are freed, so every
//!   free is a cross-thread free.
//!
//! Pressure, failure and aging workloads:
//! - `claim_pressure`: workers allocate 90% of capacity; reports how many allocations landed
//!   outside the worker's nominal slab (`capacity / CPUS`) on stderr.
//! - `steal_pressure`: one worker fills memory, frees one block per region, a second worker
//!   reuses those holes (sparse regions held by another core).
//! - `fragmentation`: fill at order 0, free alternating runs shorter than the probe, then time
//!   probes. Every probe fails by construction, so this measures FAILURE LATENCY only. For
//!   how fragmented memory actually is, use `churn`.
//! - `needle`: find the only free aligned blocks in a sea of partially free ones.
//! - `churn`: aging workload with ground-truth fragmentation metrics (see `run_churn`).
//!
//! Usage:
//!   runner --workload <bulk|repeat|rand|claim_pressure|steal_pressure|fragmentation|needle>
//!          --threads N[,N...] --orders N[,N...] --iterations N --outfile PATH [--max-threads N]
//!   runner --workload churn --threads N[,N...] --iterations N --outfile PATH
//!          [--live 25,50,75] [--profiles small,mixed,thp] [--churn 4]
//!
//! `--threads` is a list for bulk, repeat, rand, claim_pressure and churn (one run per entry).
//! steal_pressure always uses 2 threads, needle and fragmentation 1. `--max-threads` (default:
//! the largest `--threads` entry) sets the per-thread share of the scaling workloads: each
//! thread handles `capacity / max-threads / 2`, so the full sweep never exceeds half of memory.
//!
//! Environment: `CPUS` (core count handed to GRAB and LLFree, default `CORES`),
//! `WORKERS` (claim_pressure worker cap, default 8).

use std::{
    cell::UnsafeCell,
    fs::File,
    hint::black_box,
    io::{BufWriter, Write},
    sync::{Arc, Barrier, OnceLock},
    time::Instant,
};

use grab_alloc::{
    AllocationId, GrabAlloc, GrabConfig, GrabMetadata, Handle, PaddedAtomicU64, Region2Mb,
};

use llfree::{Alloc, Classing, FrameId, Init, LLFree, MetaData, Request};

const GIB: usize = 1024 * 1024 * 1024;
/// Memory size in GiB, fixed at build time (the metadata arrays are statics sized from it).
/// Build with `MEMORY_GIB=32 cargo run --release ...`; default 8. Must be a multiple of 1
/// (so regions stay a multiple of 64 = 128 MiB granularity).
const MEMORY_GIB: usize = match option_env!("MEMORY_GIB") {
    None => 8,
    Some(s) => {
        let b = s.as_bytes();
        let mut v = 0usize;
        let mut i = 0;
        assert!(!b.is_empty(), "MEMORY_GIB is empty");
        while i < b.len() {
            assert!(b[i].is_ascii_digit(), "MEMORY_GIB must be a whole number");
            v = v * 10 + (b[i] - b'0') as usize;
            i += 1;
        }
        assert!(v >= 1, "MEMORY_GIB must be at least 1");
        v
    }
};
const CAPACITY: usize = MEMORY_GIB * GIB;
const PAGE: usize = 4096;
const SLOTS: usize = CAPACITY / PAGE;
const REGIONS: usize = CAPACITY / (2 * 1024 * 1024);
const CORES: usize = 16;
const MAX_ORDER: usize = 9;

/// Number of cores configured in both allocators. Defaults to `CORES`; set `CPUS=8` so the
/// reserved space per core matches the number of threads actually running.
fn cpus() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("CPUS")
            .ok()
            .and_then(|x| x.parse().ok())
            .unwrap_or(CORES)
    })
}

/// Cap on active claim_pressure workers (the workers' demand must exceed their reserved range
/// for the test to exercise overflow).
fn worker_cap() -> usize {
    std::env::var("WORKERS")
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(8)
}

static REGION_DATA: [Region2Mb; REGIONS] = [const { Region2Mb::new() }; REGIONS];
static S0: [PaddedAtomicU64; REGIONS / 8] =
    [const { PaddedAtomicU64(std::sync::atomic::AtomicU64::new(u64::MAX)) }; REGIONS / 8];
static S1: [PaddedAtomicU64; REGIONS / 64] =
    [const { PaddedAtomicU64(std::sync::atomic::AtomicU64::new(u64::MAX)) }; REGIONS / 64];
static GRAB: OnceLock<GrabAlloc<'static>> = OnceLock::new();

fn grab() -> &'static GrabAlloc<'static> {
    GRAB.get_or_init(|| {
        GrabAlloc::new(
            GrabMetadata {
                regions: &REGION_DATA,
                summary0: &S0,
                summary1: &S1,
            },
            GrabConfig {
                page_count: CAPACITY / PAGE,
                cpu_count: cpus(),
                reserved_regions_per_core: REGIONS / cpus(),
            },
        )
    })
}

#[derive(Clone, Copy)]
enum Id {
    Grab(AllocationId),
    Ll(FrameId),
}
impl Id {
    fn frame(self) -> usize {
        match self {
            Self::Grab(id) => id.get_region_idx() * 512 + id.get_frame_id(),
            Self::Ll(id) => id.0,
        }
    }
    fn region(self) -> usize {
        match self {
            Self::Grab(id) => id.get_region_idx(),
            Self::Ll(id) => id.0 / 512,
        }
    }
    fn offset(self) -> usize {
        match self {
            Self::Grab(id) => id.get_frame_id(),
            Self::Ll(id) => id.0 % 512,
        }
    }
}
trait WorkerAlloc: Send {
    fn get(&mut self, order: usize) -> Option<Id>;
    fn put(&mut self, id: Id, order: usize);

    fn get_in_class(&mut self, order: usize, _class: usize) -> Option<Id> {
        self.get(order)
    }

    fn put_in_class(&mut self, id: Id, order: usize, _class: usize) {
        self.put(id, order);
    }
}
struct GrabWorker(Handle);
impl WorkerAlloc for GrabWorker {
    #[inline(never)]
    fn get(&mut self, order: usize) -> Option<Id> {
        self.0.alloc(order).map(Id::Grab)
    }
    #[inline(never)]
    fn put(&mut self, id: Id, _: usize) {
        if let Id::Grab(id) = id {
            self.0.free(id)
        }
    }
}
struct LlWorker<'a>(&'a LLFree<'static>, usize);
impl WorkerAlloc for LlWorker<'_> {
    #[inline(never)]
    fn get(&mut self, order: usize) -> Option<Id> {
        self.get_in_class(order, usize::from(order >= llfree::HUGE_ORDER))
    }
    #[inline(never)]
    fn get_in_class(&mut self, order: usize, class: usize) -> Option<Id> {
        self.0
            .get(
                None,
                Request::new(order, llfree::Class(class as u8), Some(self.1)),
            )
            .ok()
            .map(|(id, _)| Id::Ll(id))
    }
    #[inline(never)]
    fn put(&mut self, id: Id, order: usize) {
        self.put_in_class(id, order, usize::from(order >= llfree::HUGE_ORDER));
    }
    #[inline(never)]
    fn put_in_class(&mut self, id: Id, order: usize, class: usize) {
        if let Id::Ll(id) = id {
            let _ = self.0.put(
                id,
                Request::new(order, llfree::Class(class as u8), Some(self.1)),
            );
        }
    }
}

fn new_grab_worker(cpu: usize) -> GrabWorker {
    GrabWorker(Handle::new(cpu, grab()))
}

struct LlBacking {
    _mapping: *mut libc::c_void,
    alloc: LLFree<'static>,
}
unsafe impl Send for LlBacking {}
unsafe impl Sync for LlBacking {}
impl Drop for LlBacking {
    /// Churn builds a fresh LLFree per sample, so release the address space each time.
    /// (The allocator metadata is leaked; it is small.)
    fn drop(&mut self) {
        unsafe { libc::munmap(self._mapping, CAPACITY) };
    }
}
fn new_llfree() -> LlBacking {
    let bytes = CAPACITY;
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        )
    };
    assert_ne!(
        ptr,
        libc::MAP_FAILED,
        "unable to reserve {CAPACITY} bytes for LLFree"
    );
    let frames = CAPACITY / llfree::FRAME_SIZE;
    let _zone =
        unsafe { std::slice::from_raw_parts_mut(ptr.cast::<llfree::frame::Frame>(), frames) };
    let (classing, _) = Classing::simple(cpus());
    let size = LLFree::metadata_size(&classing, frames);
    let alloc = LLFree::new(frames, Init::FreeAll, &classing, MetaData::alloc(&size)).unwrap();
    LlBacking {
        _mapping: ptr,
        alloc,
    }
}

fn pin(cpu: usize) {
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) } as usize;
    assert!(cpu < n, "need at least {cpu} online CPUs");
    let mut set = unsafe { std::mem::zeroed::<libc::cpu_set_t>() };
    unsafe { libc::CPU_SET(cpu, &mut set) };
    assert_eq!(
        unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) },
        0
    );
}

struct ResultRow {
    phase: &'static str,
    threads: usize,
    order: usize,
    iteration: usize,
    alloc_ns: u128,
    free_ns: u128,
    successes: usize,
    failed: usize,
    live_bytes: usize,
}

// ---------------------------------------------------------------------------------------------
// Scaling workloads: bulk, repeat, rand.
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Scaling {
    Bulk,
    Repeat,
    Rand,
}
impl Scaling {
    fn name(self) -> &'static str {
        match self {
            Self::Bulk => "bulk",
            Self::Repeat => "repeat",
            Self::Rand => "rand",
        }
    }
}

/// (ns per get, ns per put) for one thread.
type PerOp = (u128, u128);

struct SharedSlots(Box<[UnsafeCell<Id>]>);
// SAFETY: each worker writes and reads only its own range. Barriers separate the allocation
// writes, the shuffle (done by one thread) and the free reads.
unsafe impl Sync for SharedSlots {}
impl SharedSlots {
    fn new(size: usize) -> Self {
        Self(
            (0..size)
                .map(|_| UnsafeCell::new(Id::Grab(AllocationId::new())))
                .collect(),
        )
    }
    fn get(&self, i: usize) -> Id {
        unsafe { *self.0[i].get() }
    }
    fn set(&self, i: usize, id: Id) {
        unsafe { *self.0[i].get() = id }
    }
    fn swap(&self, a: usize, b: usize) {
        unsafe { std::ptr::swap(self.0[a].get(), self.0[b].get()) }
    }
}

/// The WyRand generator and forward shuffle used by LLFree's own eval harness.
struct WyRand(u64);
impl WyRand {
    fn generate(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0xa076_1d64_78bd_642f);
        let product = (self.0 as u128).wrapping_mul((self.0 ^ 0xe703_7ed1_a0b4_28db) as u128);
        (product.wrapping_shr(64) ^ product) as u64
    }
    fn shuffle(&mut self, slots: &SharedSlots, len: usize) {
        for i in 0..len.saturating_sub(1) {
            let j = i + (self.generate() % (len - i) as u64) as usize;
            slots.swap(i, j);
        }
    }
}

fn bulk_worker(
    w: &mut dyn WorkerAlloc,
    order: usize,
    allocs: usize,
    reps: usize,
    barrier: &Barrier,
) -> PerOp {
    let mut ids = Vec::with_capacity(allocs);
    let (mut get_ns, mut put_ns) = (0u128, 0u128);
    for _ in 0..reps {
        barrier.wait();
        let t = Instant::now();
        for _ in 0..allocs {
            ids.push(black_box(w.get(order).expect("allocation failed")));
        }
        get_ns += t.elapsed().as_nanos() / allocs as u128;
        barrier.wait();
        let t = Instant::now();
        while let Some(id) = ids.pop() {
            w.put(id, order);
        }
        put_ns += t.elapsed().as_nanos() / allocs as u128;
    }
    (get_ns / reps as u128, put_ns / reps as u128)
}

fn repeat_worker(
    w: &mut dyn WorkerAlloc,
    order: usize,
    allocs: usize,
    reps: usize,
    barrier: &Barrier,
) -> PerOp {
    let warm: Vec<Id> = (0..allocs)
        .map(|_| w.get(order).expect("allocation failed"))
        .collect();
    barrier.wait();
    let t = Instant::now();
    for _ in 0..reps {
        for _ in 0..allocs {
            let id = black_box(w.get(order).expect("allocation failed"));
            w.put(id, order);
        }
    }
    let per_op = t.elapsed().as_nanos() / (allocs * reps) as u128;
    // Untimed: give the warm-up batch back so the next iteration starts clean.
    for id in warm {
        w.put(id, order);
    }
    (per_op, per_op)
}

#[allow(clippy::too_many_arguments)]
fn rand_worker(
    w: &mut dyn WorkerAlloc,
    cpu: usize,
    threads: usize,
    order: usize,
    allocs: usize,
    reps: usize,
    slots: &SharedSlots,
    barrier: &Barrier,
) -> PerOp {
    let (mut get_ns, mut put_ns) = (0u128, 0u128);
    for _ in 0..reps {
        barrier.wait();
        let t = Instant::now();
        for offset in 0..allocs {
            let id = black_box(w.get(order).expect("allocation failed"));
            slots.set(cpu * allocs + offset, id);
        }
        get_ns += t.elapsed().as_nanos() / allocs as u128;
        barrier.wait();
        if cpu == 0 {
            WyRand(42).shuffle(slots, allocs * threads);
        }
        barrier.wait();
        let t = Instant::now();
        for offset in 0..allocs {
            w.put(slots.get(cpu * allocs + offset), order);
        }
        put_ns += t.elapsed().as_nanos() / allocs as u128;
    }
    (get_ns / reps as u128, put_ns / reps as u128)
}

fn run_scaling<'a>(
    kind: Scaling,
    make: &'a (dyn Fn(usize) -> Box<dyn WorkerAlloc + 'a> + Sync),
    threads: usize,
    max_threads: usize,
    order: usize,
    iteration: usize,
) -> ResultRow {
    grab().reset();
    let allocs = SLOTS / max_threads / 2 / (1 << order);
    assert!(allocs > 0);
    let reps = 1usize << order;
    let barrier = Barrier::new(threads);
    let slots = SharedSlots::new(if matches!(kind, Scaling::Rand) {
        allocs * threads
    } else {
        0
    });
    let per_thread: Vec<PerOp> = std::thread::scope(|scope| {
        let joins: Vec<_> = (0..threads)
            .map(|cpu| {
                let (barrier, slots) = (&barrier, &slots);
                scope.spawn(move || {
                    pin(cpu);
                    let mut w = make(cpu);
                    match kind {
                        Scaling::Bulk => bulk_worker(&mut *w, order, allocs, reps, barrier),
                        Scaling::Repeat => repeat_worker(&mut *w, order, allocs, reps, barrier),
                        Scaling::Rand => {
                            rand_worker(&mut *w, cpu, threads, order, allocs, reps, slots, barrier)
                        }
                    }
                })
            })
            .collect();
        joins.into_iter().map(|j| j.join().unwrap()).collect()
    });
    let n = per_thread.len() as u128;
    ResultRow {
        phase: kind.name(),
        threads,
        order,
        iteration,
        alloc_ns: per_thread.iter().map(|p| p.0).sum::<u128>() / n,
        free_ns: per_thread.iter().map(|p| p.1).sum::<u128>() / n,
        successes: allocs,
        failed: 0,
        live_bytes: 0,
    }
}

fn run_pressure<'a>(
    name: &str,
    make: &'a (dyn Fn(usize) -> Box<dyn WorkerAlloc + 'a> + Sync),
    threads: usize,
    skew: bool,
    order: usize,
    iteration: usize,
) -> ResultRow {
    let pages_per_alloc = 1usize << order;
    let total_allocs = CAPACITY / PAGE / pages_per_alloc;
    if skew {
        grab().reset();
        // Fill every region under worker 0, then free one block per region and time worker 1
        // consuming those holes. (GRAB no longer has ownership; this measures reuse of sparse
        // regions that another core filled.)
        let mut owner = make(0);
        let mut requester = make(1);
        let mut held = Vec::with_capacity(total_allocs);
        // Fill until exhaustion. LLFree keeps a frame for allocator metadata, so asking for
        // the nominal full-capacity count can legitimately miss the final allocation.
        for _ in 0..total_allocs {
            let Some(id) = owner.get(order) else {
                break;
            };
            held.push(id);
        }
        let mut selected = vec![false; held.len()];
        let mut released_regions = vec![false; REGIONS];
        for (index, id) in held.iter().copied().enumerate() {
            let region = id.region();
            if !released_regions[region] {
                owner.put(id, order);
                selected[index] = true;
                released_regions[region] = true;
            }
        }
        let quota = released_regions
            .iter()
            .filter(|&&released| released)
            .count();
        let allocated_before_release = held.len();
        let start = Instant::now();
        let mut stolen = Vec::with_capacity(quota);
        for _ in 0..quota {
            match requester.get(order) {
                Some(id) => stolen.push(id),
                None => break,
            }
        }
        let elapsed = start.elapsed().as_nanos();
        let alloc_ns = elapsed / stolen.len().max(1) as u128;
        let successes = stolen.len();
        let free_start = Instant::now();
        for id in stolen {
            requester.put(id, order);
        }
        let free_ns = free_start.elapsed().as_nanos() / successes.max(1) as u128;
        for (index, id) in held.into_iter().enumerate() {
            if !selected[index] {
                owner.put(id, order);
            }
        }
        grab().reset();
        return ResultRow {
            phase: "steal_pressure",
            threads: 2,
            order,
            iteration,
            alloc_ns,
            free_ns,
            successes,
            failed: quota.saturating_sub(successes),
            live_bytes: (allocated_before_release * pages_per_alloc - quota * pages_per_alloc
                + successes * pages_per_alloc)
                * PAGE,
        };
    }
    grab().reset();
    let workers = threads.min(worker_cap());
    let barrier = Arc::new(Barrier::new(workers));
    let allocations_per_thread = total_allocs * 9 / 10 / workers;
    let mut success = 0;
    let mut outside = 0usize;
    let mut get_total = 0u128;
    let slab = (REGIONS / cpus()).max(1);
    let mut held: Vec<Vec<Id>> = (0..workers).map(|_| Vec::new()).collect();
    std::thread::scope(|scope| {
        let mut joins = Vec::new();
        for cpu in 0..workers {
            let barrier = barrier.clone();
            let make = make;
            let quota = allocations_per_thread;
            joins.push(scope.spawn(move || {
                pin(cpu);
                let mut worker = make(cpu);
                barrier.wait();
                let start = Instant::now();
                let mut ids = Vec::with_capacity(quota);
                for _ in 0..quota {
                    match worker.get(order) {
                        Some(id) => ids.push(id),
                        None => break,
                    }
                }
                (start.elapsed().as_nanos(), ids)
            }));
        }
        for (cpu, j) in joins.into_iter().enumerate() {
            let (ns, ids) = j.join().unwrap();
            get_total += ns;
            success += ids.len();
            outside += ids.iter().filter(|id| id.region() / slab != cpu).count();
            held[0].extend(ids);
        }
    });
    let live_bytes = success * pages_per_alloc * PAGE;
    let alloc_ns = get_total / workers as u128 / (success / workers).max(1) as u128;
    eprintln!(
        "claim_pressure {name} order {order} iter {iteration}: {:.1}% of {success} allocations \
         outside the worker's own slab (cpus={}, slab={slab} regions, workers={workers})",
        100.0 * outside as f64 / success.max(1) as f64,
        cpus()
    );
    // Free the held set with the same worker-dispatch interface; IDs are intentionally shared
    // across workers, matching the cross-owner frees in the allocator comparison.
    let put_start = Instant::now();
    let mut worker = make(0);
    for id in held.into_iter().flatten() {
        worker.put(id, order);
    }
    let free_ns = put_start.elapsed().as_nanos() / success.max(1) as u128;
    grab().reset();
    let requested = allocations_per_thread * workers;
    let failed = requested.saturating_sub(success);
    ResultRow {
        phase: "claim_pressure",
        threads: workers,
        order,
        iteration,
        alloc_ns,
        free_ns,
        successes: success,
        failed,
        live_bytes,
    }
}

fn run_fragment<'a>(
    make: &'a (dyn Fn(usize) -> Box<dyn WorkerAlloc + 'a> + Sync),
    threads: usize,
    order: usize,
    iteration: usize,
) -> ResultRow {
    grab().reset();
    // Fill at order 0, then free alternating runs shorter than the requested block.
    let slots = CAPACITY / PAGE;
    let mut ids = Vec::with_capacity(slots);
    let mut worker = make(0);
    let class = usize::from(order >= llfree::HUGE_ORDER);
    for _ in 0..slots {
        ids.push(worker.get_in_class(0, class).expect("order-0 fill failed"));
    }
    let run_pages = if order == 0 { 1 } else { 1 << (order - 1) };
    let cycle_pages = run_pages * 2;
    let mut released = vec![false; ids.len()];
    for (i, id) in ids.iter().copied().enumerate() {
        if id.offset() % cycle_pages < run_pages {
            worker.put_in_class(id, 0, class);
            released[i] = true;
        }
    }
    let start = Instant::now();
    let mut probe_allocs = Vec::new();
    let probes = slots / 512;
    for _ in 0..probes {
        if let Some(id) = worker.get_in_class(order, class) {
            probe_allocs.push(id);
        }
    }
    let alloc_ns = start.elapsed().as_nanos() / probes.max(1) as u128;
    let successes = probe_allocs.len();
    let failed = probes - successes;
    // Restore all allocated entries before exit.
    let free_start = Instant::now();
    for id in probe_allocs {
        worker.put_in_class(id, order, class);
    }
    let free_ns = free_start.elapsed().as_nanos() / successes.max(1) as u128;
    for (i, id) in ids.into_iter().enumerate() {
        if !released[i] {
            worker.put_in_class(id, 0, class);
        }
    }
    grab().reset();
    ResultRow {
        phase: "fragmentation",
        threads,
        order,
        iteration,
        alloc_ns,
        free_ns,
        successes,
        failed,
        live_bytes: CAPACITY / 2 + successes * (1 << order) * PAGE,
    }
}

/// Fill at order 0, then leave only every 16th aligned target-order block fully free.
/// Allocations must come from those needles; failed probes after exhaustion are timed too.
fn run_needle<'a>(
    make: &'a (dyn Fn(usize) -> Box<dyn WorkerAlloc + 'a> + Sync),
    order: usize,
    iteration: usize,
) -> ResultRow {
    assert!(order == 6 || order == 9, "needle test needs order 6 or 9");
    const STRIDE: usize = 16;
    const FAIL_PROBES: usize = 256;
    let slots = CAPACITY / PAGE;
    let block_pages = 1usize << order;
    let blocks = slots / block_pages;
    let is_needle = |block: usize| block % STRIDE == STRIDE / 2;
    let needles = (0..blocks).filter(|&block| is_needle(block)).count();

    grab().reset();
    let mut worker = make(0);
    let class = usize::from(order >= llfree::HUGE_ORDER);
    let mut by_frame: Vec<Option<Id>> = vec![None; slots];
    for _ in 0..slots {
        let id = worker.get_in_class(0, class).expect("order-0 fill failed");
        let frame = id.frame();
        assert!(
            frame < slots,
            "allocator returned out-of-range frame {frame}"
        );
        assert!(
            by_frame[frame].is_none(),
            "allocator returned frame {frame} twice"
        );
        by_frame[frame] = Some(id);
    }

    // Free every page in a needle and only the lower half of every other block.
    for frame in 0..slots {
        let block = frame / block_pages;
        if is_needle(block) || frame % block_pages < block_pages / 2 {
            worker.put_in_class(by_frame[frame].take().unwrap(), 0, class);
        }
    }

    let mut found = Vec::with_capacity(needles);
    let mut seen = vec![false; blocks];
    let mut ok_ns = 0u128;
    loop {
        let start = Instant::now();
        let Some(id) = worker.get_in_class(order, class) else {
            break;
        };
        ok_ns += start.elapsed().as_nanos();
        let frame = id.frame();
        let block = frame / block_pages;
        assert!(
            frame % block_pages == 0 && is_needle(block) && !seen[block],
            "allocator returned a block that was not free: frame {frame}"
        );
        seen[block] = true;
        found.push(id);
    }
    let successes = found.len();

    let start = Instant::now();
    for _ in 0..FAIL_PROBES {
        assert!(
            worker.get_in_class(order, class).is_none(),
            "allocation succeeded after exhaustion"
        );
    }
    let fail_ns = start.elapsed().as_nanos() / FAIL_PROBES as u128;

    for id in found {
        worker.put_in_class(id, order, class);
    }
    for id in by_frame.into_iter().flatten() {
        worker.put_in_class(id, 0, class);
    }
    grab().reset();

    let free_pages = needles * block_pages + (blocks - needles) * block_pages / 2;
    ResultRow {
        phase: "needle",
        threads: 1,
        order,
        iteration,
        alloc_ns: ok_ns / successes.max(1) as u128,
        free_ns: fail_ns,
        successes,
        failed: needles - successes,
        live_bytes: (slots - free_pages + successes * block_pages) * PAGE,
    }
}

// ---------------------------------------------------------------------------------------------
// Churn: aging workload with ground-truth fragmentation metrics.
//
// 1. Fill: every thread allocates blocks (sizes drawn from a profile) until its share of
//    `live_pct` of capacity is live.
// 2. Churn: for `factor * blocks` steps a thread frees a random live block of its own and
//    allocates new random-size blocks until it is back at its target. Live memory hovers
//    around the target while the layout ages.
// 3. Measure. The harness knows every live block, so it builds the true allocation map and
//    computes layout metrics that do NOT depend on what the allocator claims:
//      - free 2 MiB regions and free aligned 256 KiB blocks, against the ideal for the live
//        size (`preservation`);
//      - regions touched at all (`spread`), and fully used regions.
//    Overlapping, out-of-range or leaf-crossing blocks abort the run (orders 6 and 9 must
//    also be naturally aligned; GRAB's orders 0-5 are not). Then, single-threaded:
//      - how many order-9 / order-6 blocks the allocator can actually hand out, each one
//        verified free against the ground truth (`extraction`; below 100% of the true free
//        count means the allocator cannot find memory that is there: policy or stale
//        summaries);
//      - the latency of those successful and of the final failing probes.
//    Finally a random half of the live blocks is freed and the free regions are recounted
//    (`recovery`: how much contiguous memory comes back when half the load goes away).
// ---------------------------------------------------------------------------------------------

struct Profile {
    name: &'static str,
    /// (order, weight)
    mix: &'static [(usize, u32)],
}
const PROFILES: [Profile; 3] = [
    Profile {
        name: "small",
        mix: &[(0, 70), (1, 15), (2, 10), (3, 5)],
    },
    Profile {
        name: "mixed",
        mix: &[(0, 50), (1, 15), (2, 10), (3, 8), (4, 6), (5, 6), (6, 5)],
    },
    Profile {
        name: "thp",
        mix: &[
            (0, 48),
            (1, 15),
            (2, 10),
            (3, 8),
            (4, 6),
            (5, 5),
            (6, 5),
            (9, 3),
        ],
    },
];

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
}

fn pick_order(p: &Profile, total: u32, rng: &mut Rng) -> usize {
    let mut r = rng.below(total as usize) as u32;
    for &(order, weight) in p.mix {
        if r < weight {
            return order;
        }
        r -= weight;
    }
    unreachable!()
}

struct ThreadOut {
    blocks: Vec<(Id, u8)>,
    fails: usize,
    fill_ns: u128,
    fill_allocs: usize,
    churn_ns: u128,
    churn_calls: usize,
}

fn churn_thread(
    w: &mut dyn WorkerAlloc,
    p: &Profile,
    target: usize,
    factor: usize,
    seed: u64,
) -> ThreadOut {
    let total: u32 = p.mix.iter().map(|m| m.1).sum();
    let mut rng = Rng::new(seed);
    let mut blocks: Vec<(Id, u8)> = Vec::new();
    let mut live = 0usize;
    let mut fails = 0usize;

    let t0 = Instant::now();
    let mut fill_allocs = 0usize;
    let mut consecutive = 0;
    while live < target && consecutive < 64 {
        let order = pick_order(p, total, &mut rng);
        match w.get(order) {
            Some(id) => {
                blocks.push((id, order as u8));
                live += 1 << order;
                fill_allocs += 1;
                consecutive = 0;
            }
            None => {
                fails += 1;
                consecutive += 1;
            }
        }
    }
    let fill_ns = t0.elapsed().as_nanos();

    let ops = factor * blocks.len();
    let t1 = Instant::now();
    let mut calls = 0usize;
    for _ in 0..ops {
        if blocks.is_empty() {
            break;
        }
        let victim = rng.below(blocks.len());
        let (id, order) = blocks.swap_remove(victim);
        w.put(id, order as usize);
        live -= 1 << order;
        calls += 1;
        let mut consecutive = 0;
        while live < target && consecutive < 8 {
            let order = pick_order(p, total, &mut rng);
            match w.get(order) {
                Some(id) => {
                    blocks.push((id, order as u8));
                    live += 1 << order;
                    calls += 1;
                    consecutive = 0;
                }
                None => {
                    fails += 1;
                    consecutive += 1;
                }
            }
        }
    }
    let churn_ns = t1.elapsed().as_nanos();
    ThreadOut {
        blocks,
        fails,
        fill_ns,
        fill_allocs,
        churn_ns,
        churn_calls: calls,
    }
}

fn mark(used: &mut [bool], id: Id, order: usize) {
    let frame = id.frame();
    let size = 1usize << order;
    assert!(
        frame + size <= SLOTS,
        "allocator returned out-of-range block: frame {frame} order {order}"
    );
    if order >= 6 {
        // Orders 6 and 9 are a whole leaf / whole region, so they are naturally aligned.
        assert!(
            frame % size == 0,
            "allocator returned a misaligned block: frame {frame} order {order}"
        );
    } else {
        // GRAB serves orders 0-5 from any free run inside a leaf, so they are not naturally
        // aligned. They must still never cross a 64-frame leaf boundary.
        assert!(
            frame / 64 == (frame + size - 1) / 64,
            "block crosses a 64-frame leaf: frame {frame} order {order}"
        );
    }
    for u in &mut used[frame..frame + size] {
        assert!(
            !*u,
            "double allocation: block at frame {frame} order {order} overlaps another live block"
        );
        *u = true;
    }
}

fn unmark(used: &mut [bool], id: Id, order: usize) {
    let frame = id.frame();
    used[frame..frame + (1usize << order)].fill(false);
}

#[derive(Default, Clone, Copy)]
struct Layout {
    live: usize,
    free_regions: usize,
    touched: usize,
    full: usize,
    free_o6: usize,
}

fn layout(used: &[bool]) -> Layout {
    let mut l = Layout::default();
    for region in used.chunks(512) {
        let count = region.iter().filter(|&&u| u).count();
        l.live += count;
        if count == 0 {
            l.free_regions += 1;
        } else {
            l.touched += 1;
            if count == 512 {
                l.full += 1;
            }
        }
        l.free_o6 += region
            .chunks(64)
            .filter(|leaf| leaf.iter().all(|&u| !u))
            .count();
    }
    l
}

fn ideal_regions(live: usize) -> usize {
    REGIONS - live.div_ceil(512)
}
fn ideal_o6(live: usize) -> usize {
    (SLOTS - live.next_multiple_of(64)) / 64
}

/// Allocate `order` blocks until the allocator has failed `FAIL_PROBES` times in a row,
/// verifying every block against the ground truth, then give everything back.
/// A failing call can change allocator state (LLFree may drain per-core reservations), so a
/// success AFTER the first failure is counted as `late`, not treated as an error: it means
/// the allocator needed a retry to find memory that really was free.
/// Returns (successes including late, ns per success, ns per failing call, late).
fn probe(w: &mut dyn WorkerAlloc, used: &[bool], order: usize) -> (usize, u128, u128, usize) {
    const FAIL_PROBES: usize = 64;
    let size = 1usize << order;
    let mut seen = vec![false; SLOTS / size];
    let mut got = Vec::new();
    let (mut ok_ns, mut fail_ns) = (0u128, 0u128);
    let (mut fails, mut late, mut consecutive) = (0usize, 0usize, 0usize);
    loop {
        let start = Instant::now();
        let r = w.get(order);
        let ns = start.elapsed().as_nanos();
        match r {
            Some(id) => {
                ok_ns += ns;
                let frame = id.frame();
                assert!(
                    frame % size == 0
                        && frame + size <= SLOTS
                        && !seen[frame / size]
                        && used[frame..frame + size].iter().all(|&u| !u),
                    "order {order} probe returned a block that is not free: frame {frame}"
                );
                seen[frame / size] = true;
                got.push(id);
                if fails > 0 {
                    late += 1;
                }
                consecutive = 0;
            }
            None => {
                fail_ns += ns;
                fails += 1;
                consecutive += 1;
                if consecutive >= FAIL_PROBES {
                    break;
                }
            }
        }
    }
    let ok = got.len();
    for id in got {
        w.put(id, order);
    }
    (
        ok,
        ok_ns / ok.max(1) as u128,
        fail_ns / fails.max(1) as u128,
        late,
    )
}

struct ChurnRow {
    live_pages: usize,
    fails: usize,
    fill_ns: u128,
    churn_ns: u128,
    lay: Layout,
    probe9: (usize, u128, u128, usize),
    probe6: (usize, u128, u128, usize),
    rel: Layout,
}

fn run_churn<'a>(
    make: &'a (dyn Fn(usize) -> Box<dyn WorkerAlloc + 'a> + Sync),
    threads: usize,
    profile: &Profile,
    live_pct: usize,
    factor: usize,
    iteration: usize,
) -> ChurnRow {
    grab().reset();
    let target = SLOTS * live_pct / 100 / threads;
    let barrier = Barrier::new(threads);
    let outs: Vec<ThreadOut> = std::thread::scope(|scope| {
        let joins: Vec<_> = (0..threads)
            .map(|cpu| {
                let barrier = &barrier;
                scope.spawn(move || {
                    pin(cpu);
                    let mut worker = make(cpu);
                    barrier.wait();
                    let seed = ((iteration as u64) << 8) | cpu as u64;
                    churn_thread(&mut *worker, profile, target, factor, seed)
                })
            })
            .collect();
        joins.into_iter().map(|j| j.join().unwrap()).collect()
    });

    let (mut fails, mut fill_ns, mut fill_n, mut churn_ns, mut churn_n) =
        (0usize, 0u128, 0usize, 0u128, 0usize);
    let mut all: Vec<(Id, u8)> = Vec::new();
    for o in outs {
        fails += o.fails;
        fill_ns += o.fill_ns;
        fill_n += o.fill_allocs;
        churn_ns += o.churn_ns;
        churn_n += o.churn_calls;
        all.extend(o.blocks);
    }

    let mut used = vec![false; SLOTS];
    for &(id, order) in &all {
        mark(&mut used, id, order as usize);
    }
    let lay = layout(&used);

    let mut w = make(0);
    let probe9 = probe(&mut *w, &used, 9);
    let probe6 = probe(&mut *w, &used, 6);

    // Recovery: free a random half of the live blocks and recount contiguous memory.
    let mut rng = Rng::new(0xC0FFEE ^ iteration as u64);
    let mut kept = Vec::with_capacity(all.len() / 2 + 1);
    for (id, order) in all {
        if rng.below(2) == 0 {
            w.put(id, order as usize);
            unmark(&mut used, id, order as usize);
        } else {
            kept.push((id, order));
        }
    }
    let rel = layout(&used);
    for (id, order) in kept {
        w.put(id, order as usize);
    }
    drop(w);
    grab().reset();

    ChurnRow {
        live_pages: lay.live,
        fails,
        fill_ns: fill_ns / fill_n.max(1) as u128,
        churn_ns: churn_ns / churn_n.max(1) as u128,
        lay,
        probe9,
        probe6,
        rel,
    }
}

const CHURN_HEADER: &str = "alloc,profile,threads,live_pct,iteration,memory_gib,live_pages,fails,\
fill_ns,churn_ns,free_pages,free_regions,ideal_regions,free_o6,ideal_o6,touched_regions,\
full_regions,probe9_ok,probe9_ns,probe9_fail_ns,probe9_late,probe6_ok,probe6_ns,probe6_fail_ns,probe6_late,\
rel_free_regions,rel_ideal_regions";

fn write_churn_row(
    out: &mut impl Write,
    name: &str,
    profile: &Profile,
    threads: usize,
    live_pct: usize,
    iteration: usize,
    r: &ChurnRow,
) {
    let fields: Vec<String> = vec![
        name.to_string(),
        profile.name.to_string(),
        threads.to_string(),
        live_pct.to_string(),
        iteration.to_string(),
        (CAPACITY / GIB).to_string(),
        r.live_pages.to_string(),
        r.fails.to_string(),
        r.fill_ns.to_string(),
        r.churn_ns.to_string(),
        (SLOTS - r.lay.live).to_string(),
        r.lay.free_regions.to_string(),
        ideal_regions(r.lay.live).to_string(),
        r.lay.free_o6.to_string(),
        ideal_o6(r.lay.live).to_string(),
        r.lay.touched.to_string(),
        r.lay.full.to_string(),
        r.probe9.0.to_string(),
        r.probe9.1.to_string(),
        r.probe9.2.to_string(),
        r.probe9.3.to_string(),
        r.probe6.0.to_string(),
        r.probe6.1.to_string(),
        r.probe6.2.to_string(),
        r.probe6.3.to_string(),
        r.rel.free_regions.to_string(),
        ideal_regions(r.rel.live).to_string(),
    ];
    writeln!(out, "{}", fields.join(",")).unwrap();
}

#[allow(clippy::too_many_arguments)]
fn execute<'a>(
    name: &str,
    workload: &str,
    make: &'a (dyn Fn(usize) -> Box<dyn WorkerAlloc + 'a> + Sync),
    threads: &[usize],
    max_threads: usize,
    orders: &[usize],
    iterations: usize,
    out: &mut impl Write,
) {
    let mut ordered = orders.to_vec();
    // LLFree's simple classing keeps huge allocations in class 1 and smaller allocations in
    // class 0. Run class 1 first so a class-0 setup cannot strand its available trees before
    // the order-9 fragmentation/needle setup runs.
    if matches!(workload, "fragmentation" | "needle") {
        ordered.sort_unstable_by(|a, b| b.cmp(a));
    }
    // Some workloads have a fixed thread count; the others run once per requested count.
    let counts: Vec<usize> = match workload {
        "steal_pressure" => vec![2],
        "fragmentation" | "needle" => vec![1],
        _ => threads.to_vec(),
    };
    for &x in &counts {
        for &order in &ordered {
            for iteration in 0..iterations {
                let r = match workload {
                    "bulk" => run_scaling(Scaling::Bulk, make, x, max_threads, order, iteration),
                    "repeat" => {
                        run_scaling(Scaling::Repeat, make, x, max_threads, order, iteration)
                    }
                    "rand" => run_scaling(Scaling::Rand, make, x, max_threads, order, iteration),
                    "claim_pressure" => run_pressure(name, make, x, false, order, iteration),
                    "steal_pressure" => run_pressure(name, make, 2, true, order, iteration),
                    "fragmentation" => run_fragment(make, 1, order, iteration),
                    "needle" => run_needle(make, order, iteration),
                    _ => usage(),
                };
                writeln!(
                    out,
                    "{name},{},{},{},{},{},{},{},{},{},{}",
                    r.phase,
                    r.threads,
                    r.order,
                    r.iteration,
                    CAPACITY / GIB,
                    r.alloc_ns,
                    r.free_ns,
                    r.successes,
                    r.failed,
                    r.live_bytes
                )
                .unwrap();
            }
        }
        out.flush().unwrap();
    }
}

fn parse_list(value: &str) -> Vec<usize> {
    value
        .split(',')
        .map(|part| part.parse().unwrap_or_else(|_| usage()))
        .collect()
}

const WORKLOADS: [&str; 8] = [
    "bulk",
    "repeat",
    "rand",
    "claim_pressure",
    "steal_pressure",
    "fragmentation",
    "needle",
    "churn",
];

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let opt = |name: &str| args.windows(2).find(|x| x[0] == name).map(|x| x[1].clone());
    let option = |name: &str| opt(name).unwrap_or_else(|| usage());
    let outfile = option("--outfile");
    let workload = option("--workload");
    if !WORKLOADS.contains(&workload.as_str()) {
        usage();
    }
    let iterations: usize = option("--iterations").parse().unwrap_or_else(|_| usage());
    let threads = parse_list(&option("--threads"));
    let max_threads: usize = opt("--max-threads")
        .map(|x| x.parse().unwrap_or_else(|_| usage()))
        .unwrap_or_else(|| *threads.iter().max().unwrap());
    assert!(iterations > 0);
    assert!(
        cpus() > 0 && cpus() <= CORES,
        "CPUS ({}) must be between 1 and {CORES}",
        cpus()
    );
    assert!(
        threads.iter().all(|&t| t > 0 && t <= cpus()) && max_threads > 0,
        "every --threads entry must be between 1 and CPUS ({})",
        cpus()
    );
    let mut out = BufWriter::new(File::create(outfile).expect("create CSV"));

    if workload == "churn" {
        let lives: Vec<usize> = parse_list(&opt("--live").unwrap_or_else(|| "25,50,75".into()));
        assert!(lives.iter().all(|&l| (1..=95).contains(&l)));
        let profiles: Vec<&Profile> = opt("--profiles")
            .unwrap_or_else(|| "small,mixed,thp".into())
            .split(',')
            .map(|n| {
                PROFILES
                    .iter()
                    .find(|p| p.name == n)
                    .unwrap_or_else(|| usage())
            })
            .collect();
        let factor: usize = opt("--churn")
            .map(|x| x.parse().unwrap_or_else(|_| usage()))
            .unwrap_or(4);
        writeln!(out, "{CHURN_HEADER}").unwrap();
        for profile in profiles {
            for &live in &lives {
                for &threads in &threads {
                    for iteration in 0..iterations {
                        // Interleave the allocators sample by sample so machine drift hits both.
                        // LLFree gets a fresh instance per sample; GRAB is reset.
                        {
                            let ll = new_llfree();
                            let r = run_churn(
                                &|cpu| Box::new(LlWorker(&ll.alloc, cpu)),
                                threads,
                                profile,
                                live,
                                factor,
                                iteration,
                            );
                            write_churn_row(
                                &mut out, "LLFree", profile, threads, live, iteration, &r,
                            );
                        }
                        let r = run_churn(
                            &|cpu| Box::new(new_grab_worker(cpu)),
                            threads,
                            profile,
                            live,
                            factor,
                            iteration,
                        );
                        write_churn_row(&mut out, "GRAB", profile, threads, live, iteration, &r);
                        out.flush().unwrap();
                    }
                }
            }
        }
        return;
    }

    let orders = parse_list(&option("--orders"));
    assert!(
        !orders.is_empty()
            && orders
                .iter()
                .all(|&order| order <= MAX_ORDER && order != 7 && order != 8)
    );
    if workload == "needle" {
        assert!(
            orders.iter().all(|&o| o == 6 || o == 9),
            "needle supports orders 6 and 9"
        );
    }
    let ll = new_llfree();
    writeln!(
        out,
        "alloc,workload,x,order,iteration,memory,get_avg,put_avg,allocs,failed,live_bytes"
    )
    .unwrap();
    execute(
        "LLFree",
        &workload,
        &|cpu| Box::new(LlWorker(&ll.alloc, cpu)),
        &threads,
        max_threads,
        &orders,
        iterations,
        &mut out,
    );
    execute(
        "GRAB",
        &workload,
        &|cpu| Box::new(new_grab_worker(cpu)),
        &threads,
        max_threads,
        &orders,
        iterations,
        &mut out,
    );
}

fn usage() -> ! {
    eprintln!(
        "Usage: runner --workload <bulk|repeat|rand|claim_pressure|steal_pressure|fragmentation|needle> \
         --threads N[,N...] --orders N[,N...] --iterations N --outfile PATH [--max-threads N]\n\
         \x20      runner --workload churn --threads N[,N...] --iterations N --outfile PATH \
         [--live 25,50,75] [--profiles small,mixed,thp] [--churn 4]\n\
         env: CPUS=N WORKERS=N (needle supports orders 6 and 9)"
    );
    std::process::exit(2)
}
