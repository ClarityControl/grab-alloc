//! Shared pressure and fragmentation workloads for GRAB and LLFree.
//! Both implementations are called through the same trait object in the timed loops.

use std::{
    fs::File,
    io::{BufWriter, Write},
    sync::{Arc, Barrier, OnceLock},
    time::Instant,
};

use grab_alloc::core::{
    allocator::{GrabAlloc, GrabConfig, GrabMetadata, Handle, PaddedAtomicU64},
    region::Region2Mb,
    types::AllocationId,
};
use llfree::{Alloc, Classing, FrameId, Init, LLFree, MetaData, Request};

const GIB: usize = 1024 * 1024 * 1024;
const CAPACITY: usize = 8 * GIB;
const PAGE: usize = 4096;
const REGIONS: usize = CAPACITY / (2 * 1024 * 1024);
const CORES: usize = 16;
const WORDS: usize = REGIONS.div_ceil(64);
const MAX_ORDER: usize = 9;

static REGION_DATA: [Region2Mb; REGIONS] = [const { Region2Mb::new() }; REGIONS];
static S0: [PaddedAtomicU64; REGIONS / 8] =
    [const { PaddedAtomicU64(std::sync::atomic::AtomicU64::new(u64::MAX)) }; REGIONS / 8];
static S1: [PaddedAtomicU64; REGIONS / 64] =
    [const { PaddedAtomicU64(std::sync::atomic::AtomicU64::new(u64::MAX)) }; REGIONS / 64];
static L0: [std::sync::atomic::AtomicU64; WORDS] =
    [const { std::sync::atomic::AtomicU64::new(u64::MAX) }; WORDS];
static OWNER: [std::sync::atomic::AtomicU16; REGIONS] =
    [const { std::sync::atomic::AtomicU16::new(u16::MAX) }; REGIONS];
static RANGE: [[std::sync::atomic::AtomicU64; 2]; CORES] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; CORES];
static GRAB: OnceLock<GrabAlloc<'static>> = OnceLock::new();

fn grab() -> &'static GrabAlloc<'static> {
    GRAB.get_or_init(|| {
        GrabAlloc::new(
            GrabMetadata {
                regions: &REGION_DATA,
                summary0: &S0,
                summary1: &S1,
                level0: &L0,
                owner: &OWNER,
                range: &RANGE,
            },
            GrabConfig {
                page_count: CAPACITY / PAGE,
                cpu_count: CORES,
                min_regions_held: 8,
                reserved_space_per_core: REGIONS / CORES,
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
    let owned = Box::leak(vec![0u64; WORDS].into_boxed_slice());
    GrabWorker(Handle::new(cpu, owned, grab()))
}

struct LlBacking {
    _mapping: *mut libc::c_void,
    alloc: LLFree<'static>,
}
unsafe impl Send for LlBacking {}
unsafe impl Sync for LlBacking {}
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
    let (classing, _) = Classing::simple(CORES);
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

fn run_pressure<'a>(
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
        // Fill every region under worker 0 so all regions become owned. Free one page per
        // region while retaining the ownership, then time worker 1 consuming those holes.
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
    let workers = threads.min(8);
    let barrier = Arc::new(Barrier::new(workers));
    let allocations_per_thread = total_allocs * 9 / 10 / workers;
    let mut success = 0;
    let mut get_total = 0u128;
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
        for j in joins {
            let (ns, ids) = j.join().unwrap();
            get_total += ns;
            success += ids.len();
            held[0].extend(ids);
        }
    });
    let live_bytes = success * pages_per_alloc * PAGE;
    let alloc_ns = get_total / workers as u128 / (success / workers).max(1) as u128;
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

fn execute<'a>(
    name: &str,
    workload: &str,
    make: &'a (dyn Fn(usize) -> Box<dyn WorkerAlloc + 'a> + Sync),
    threads: usize,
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
    for order in ordered {
        for iteration in 0..iterations {
            let r = match workload {
                "claim_pressure" => run_pressure(make, threads, false, order, iteration),
                "steal_pressure" => {
                    run_pressure(make, threads.max(2).min(CORES), true, order, iteration)
                }
                "fragmentation" => run_fragment(make, threads, order, iteration),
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
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let option = |name: &str| {
        args.windows(2)
            .find(|x| x[0] == name)
            .map(|x| x[1].clone())
            .unwrap_or_else(|| usage())
    };
    let outfile = option("--outfile");
    let workload = option("--workload");
    let iterations: usize = option("--iterations").parse().unwrap_or_else(|_| usage());
    let orders: Vec<usize> = option("--orders")
        .split(',')
        .map(|order| order.parse().unwrap_or_else(|_| usage()))
        .collect();
    assert!(iterations > 0);
    assert!(
        !orders.is_empty()
            && orders
                .iter()
                .all(|&order| order <= MAX_ORDER && order != 7 && order != 8)
    );
    let threads = std::env::var("THREADS")
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(4usize);
    assert!(threads > 0 && threads <= CORES);
    let ll = new_llfree();
    let mut out = BufWriter::new(File::create(outfile).expect("create CSV"));
    writeln!(
        out,
        "alloc,workload,x,order,iteration,memory,get_avg,put_avg,allocs,failed,live_bytes"
    )
    .unwrap();
    execute(
        "LLFree",
        &workload,
        &|cpu| Box::new(LlWorker(&ll.alloc, cpu)),
        threads,
        &orders,
        iterations,
        &mut out,
    );
    execute(
        "GRAB",
        &workload,
        &|cpu| Box::new(new_grab_worker(cpu)),
        threads,
        &orders,
        iterations,
        &mut out,
    );
}

fn usage() -> ! {
    eprintln!(
        "Usage: joint-runner --workload <claim_pressure|steal_pressure|fragmentation|needle> --orders 0,1,...,9 --iterations N --outfile PATH (THREADS=N; needle supports orders 6 and 9)"
    );
    std::process::exit(2)
}
