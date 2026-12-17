use std::cell::UnsafeCell;
use std::fs::File;
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicU16, AtomicU64};
use std::sync::{Barrier, OnceLock};
use std::time::Instant;

use grab_alloc::core::allocator::{
    GrabConfig, Handle, GrabAlloc, GrabMetadata, PaddedAtomicU64,
};
use grab_alloc::core::region::Region2Mb;
use grab_alloc::core::types::AllocationId;

const FRAME_SIZE_BYTES: usize = 4096;
const GIB: usize = 1024 * 1024 * 1024;
const MEM_SIZE_BYTES: usize = 8 * GIB;
const CPU_COUNT: usize = 16;

const BYTES_PER_REGION: usize = 2 * 1024 * 1024;
const TOTAL_REGIONS: usize = MEM_SIZE_BYTES / BYTES_PER_REGION;
const OWNERSHIP_WORDS: usize = TOTAL_REGIONS.div_ceil(64);

const MIN_REGIONS_HELD: usize = 8;
const RESERVED_SPACE_PER_CORE: usize = TOTAL_REGIONS / CPU_COUNT;
const MAX_SUPPORTED_ORDER: usize = 9;

static REGIONS: [Region2Mb; TOTAL_REGIONS] =
    [ const { Region2Mb::new() }; TOTAL_REGIONS ];
static SUMMARY0: [PaddedAtomicU64; TOTAL_REGIONS / 8] =
    [const { PaddedAtomicU64(AtomicU64::new(u64::MAX)) }; TOTAL_REGIONS / 8];
static SUMMARY1: [PaddedAtomicU64; TOTAL_REGIONS / 64] =
    [const { PaddedAtomicU64(AtomicU64::new(u64::MAX)) }; TOTAL_REGIONS / 64];
static LEVEL0: [AtomicU64; OWNERSHIP_WORDS] =
    [const { AtomicU64::new(u64::MAX) }; OWNERSHIP_WORDS];
static OWNER: [AtomicU16; TOTAL_REGIONS] =
    [const { AtomicU16::new(u16::MAX) }; TOTAL_REGIONS];
static RANGE: [[AtomicU64; 2]; CPU_COUNT] =
    [const { [const { AtomicU64::new(0) }; 2] }; CPU_COUNT];

static ALLOC: OnceLock<GrabAlloc<'static>> = OnceLock::new();

fn allocator() -> &'static GrabAlloc<'static> {
    ALLOC.get_or_init(|| {
        let metadata = GrabMetadata {
            regions: &REGIONS[..],
            summary0: &SUMMARY0[..],
            summary1: &SUMMARY1[..],
            level0: &LEVEL0[..],
            owner: &OWNER[..],
            range: &RANGE[..],
        };

        let config: GrabConfig = GrabConfig {
            page_count: MEM_SIZE_BYTES / FRAME_SIZE_BYTES,
            cpu_count: CPU_COUNT,
            min_regions_held: MIN_REGIONS_HELD,
            reserved_space_per_core: RESERVED_SPACE_PER_CORE,
        };
        GrabAlloc::new(metadata, config)
    })
}

fn new_owned_slice() -> &'static mut [u64] {
    let boxed: Box<[u64; OWNERSHIP_WORDS]> = Box::new([0u64; OWNERSHIP_WORDS]);
    &mut Box::leak(boxed)[..]
}

fn new_handle(cpu: usize) -> Handle {
    Handle::new(cpu, new_owned_slice(), allocator())
}

#[derive(Clone, Copy)]
enum Workload {
    Bulk,
    Repeat,
    Rand,
}

impl Workload {
    fn parse(value: &str) -> Self {
        match value {
            "bulk" => Self::Bulk,
            "repeat" => Self::Repeat,
            "rand" => Self::Rand,
            _ => usage(),
        }
    }
}

#[derive(Default)]
struct Perf {
    get_min: u128,
    get_avg: u128,
    get_max: u128,
    put_min: u128,
    put_avg: u128,
    put_max: u128,
    init: u128,
    total: u128,
    allocs: usize,
}

impl Perf {
    fn aggregate(items: Vec<Self>, allocs: usize) -> Self {
        assert!(!items.is_empty());
        let count = items.len() as u128;
        Self {
            get_min: items.iter().map(|p| p.get_avg).min().unwrap(),
            get_avg: items.iter().map(|p| p.get_avg).sum::<u128>() / count,
            get_max: items.iter().map(|p| p.get_avg).max().unwrap(),
            put_min: items.iter().map(|p| p.put_avg).min().unwrap(),
            put_avg: items.iter().map(|p| p.put_avg).sum::<u128>() / count,
            put_max: items.iter().map(|p| p.put_avg).max().unwrap(),
            init: items.iter().map(|p| p.init).sum::<u128>() / count,
            total: items.iter().map(|p| p.total).sum::<u128>() / count,
            allocs,
        }
    }

    fn csv(&self) -> String {
        format!(
            "{},{},{},{},{},{},{},{},{}",
            self.get_min,
            self.get_avg,
            self.get_max,
            self.put_min,
            self.put_avg,
            self.put_max,
            self.init,
            self.total,
            self.allocs
        )
    }
}

fn online_cpus() -> usize {
    #[cfg(target_os = "linux")]
    {
        let count = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
        assert!(count > 0, "sysconf(_SC_NPROCESSORS_ONLN) failed");
        count as usize
    }
    #[cfg(not(target_os = "linux"))]
    compile_error!("This benchmark's LLFree-compatible pinning currently supports Linux only");
}

/// Match llfree-rs/eval/src/thread.rs::pin for stride=1 and offset=0.
fn pin_worker(cpu: usize) {
    let max = online_cpus();
    assert!(cpu < max, "not enough online CPUs: {cpu} !< {max}");
    let core = (cpu / max) + (cpu % max);
    let mut set = unsafe { std::mem::zeroed::<libc::cpu_set_t>() };
    unsafe { libc::CPU_SET(core, &mut set) };
    let ret = unsafe {
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set)
    };
    assert_eq!(ret, 0, "sched_setaffinity failed for CPU {core}");
}

fn usage() -> ! {
    eprintln!(
        "Usage: runner <bulk|repeat|rand> --threads N --x N[,N...] --orders N[,N...] --iterations N --outfile PATH"
    );
    std::process::exit(2)
}

fn option(args: &[String], name: &str) -> String {
    args.windows(2)
        .find(|pair| pair[0] == name)
        .map(|pair| pair[1].clone())
        .unwrap_or_else(|| usage())
}

fn parse_list(value: &str) -> Vec<usize> {
    value
        .split(',')
        .map(|part| part.parse().unwrap_or_else(|_| usage()))
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // `cargo bench` appends `--bench` when it launches a harness-free bench.
    if args.first().map(String::as_str) == Some("--print-memory-gib")
        && args[1..].iter().all(|arg| arg == "--bench")
    {
        assert_eq!(
            MEM_SIZE_BYTES % GIB,
            0,
            "backend capacity must be a whole number of GiB for LLFree parity"
        );
        println!("{}", MEM_SIZE_BYTES / GIB);
        return;
    }
    if args.len() < 2 {
        usage();
    }
    let workload = Workload::parse(&args[0]);
    let max_threads: usize = option(&args, "--threads")
        .parse()
        .unwrap_or_else(|_| usage());
    let x_values = parse_list(&option(&args, "--x"));
    let orders = parse_list(&option(&args, "--orders"));
    let iterations: usize = option(&args, "--iterations")
        .parse()
        .unwrap_or_else(|_| usage());
    let outfile = option(&args, "--outfile");

    assert!(
        max_threads > 0 && max_threads <= CPU_COUNT,
        "requested owner count exceeds the selected GrabAlloc backend limit"
    );
    assert!(iterations > 0);
    assert!(x_values.iter().all(|&x| x > 0 && x <= max_threads));
    assert!(
        orders.iter().all(|&order| order <= MAX_SUPPORTED_ORDER),
        "requested order is unsupported by the GrabAlloc backend"
    );

    let cores = online_cpus();
    assert!(
        x_values.iter().all(|&x| x <= cores),
        "requested more threads than online CPUs"
    );

    let _ = allocator();

    let mut out = BufWriter::new(File::create(outfile).expect("create output CSV"));
    writeln!(
        out,
        "alloc,x,order,iteration,memory,get_min,get_avg,get_max,put_min,put_avg,put_max,init,total,allocs"
    )
    .unwrap();

    let memory_gib = MEM_SIZE_BYTES / GIB;
    for &x in &x_values {
        for &order in &orders {
            for iteration in 0..iterations {
                let perf = run(workload, order, max_threads, x);
                writeln!(
                    out,
                    "GrabAlloc,{x},{order},{iteration},{memory_gib},{}",
                    perf.csv()
                )
                .unwrap();
                out.flush().unwrap();
            }
        }
    }
}

fn run(
    workload: Workload,
    order: usize,
    max_threads: usize,
    threads: usize,
) -> Perf {
    allocator().reset();
    let allocs = (MEM_SIZE_BYTES / FRAME_SIZE_BYTES) / max_threads / 2 / (1 << order);
    assert!(allocs > 0);
    let repetitions = 1 << order;
    if matches!(workload, Workload::Rand) {
        return rand_run(order, threads, allocs, repetitions);
    }

    let mut owners: Vec<Handle> = (0..threads).map(new_handle).collect();
    let barrier = Barrier::new(threads);

    std::thread::scope(|scope| {
        let handles: Vec<_> = owners
            .iter_mut()
            .enumerate()
            .map(|(cpu, handle)| {
                let barrier = &barrier;
                scope.spawn(move || match workload {
                    Workload::Bulk => {
                        bulk_worker(handle, cpu, order, allocs, repetitions, barrier)
                    }
                    Workload::Repeat => {
                        repeat_worker(handle, cpu, order, allocs, repetitions, barrier)
                    }
                    Workload::Rand => unreachable!(),
                })
            })
            .collect();
        let mut results = Vec::with_capacity(threads);
        for handle in handles {
            results.push(handle.join().unwrap());
        }
        Perf::aggregate(results, allocs)
    })
}

fn bulk_worker(
    handle: &mut Handle,
    cpu: usize,
    order: usize,
    allocs: usize,
    repetitions: usize,
    barrier: &Barrier,
) -> Perf {
    let total = Instant::now();
    let init = total.elapsed().as_millis();
    let mut pages = Vec::with_capacity(allocs);
    let mut get_ns = 0;
    let mut put_ns = 0;

    for _ in 0..repetitions {
        pin_worker(cpu);
        barrier.wait();
        let timer = Instant::now();
        for _ in 0..allocs {
            pages.push(black_box(
                handle.alloc(order).expect("GrabAlloc allocation failed"),
            ));
        }
        get_ns += timer.elapsed().as_nanos() / allocs as u128;

        barrier.wait();
        let timer = Instant::now();
        while let Some(page) = pages.pop() {
            handle.free(page);
        }
        put_ns += timer.elapsed().as_nanos() / allocs as u128;
    }

    Perf {
        get_avg: get_ns / repetitions as u128,
        put_avg: put_ns / repetitions as u128,
        init,
        total: total.elapsed().as_millis(),
        ..Perf::default()
    }
}

fn repeat_worker(
    handle: &mut Handle,
    cpu: usize,
    order: usize,
    allocs: usize,
    repetitions: usize,
    barrier: &Barrier,
) -> Perf {
    pin_worker(cpu);
    for _ in 0..allocs {
        black_box(handle.alloc(order).expect("GrabAlloc allocation failed"));
    }

    barrier.wait();
    let timer = Instant::now();
    for _ in 0..repetitions {
        for _ in 0..allocs {
            let page = black_box(handle.alloc(order).expect("GrabAlloc allocation failed"));
            handle.free(page);
        }
    }
    let per_op = timer.elapsed().as_nanos() / (allocs * repetitions) as u128;

    Perf {
        get_avg: per_op,
        put_avg: per_op,
        total: timer.elapsed().as_millis(),
        ..Perf::default()
    }
}

struct SharedSlots(Box<[UnsafeCell<AllocationId>]>);
// SAFETY: each worker writes and reads only its own range. A barrier separates
// allocation writes, the coordinator's whole-array shuffle, and free reads.
unsafe impl Sync for SharedSlots {}

impl SharedSlots {
    fn new(size: usize) -> Self {
        Self((0..size).map(|_| UnsafeCell::new(AllocationId::new())).collect())
    }

    fn get(&self, i: usize) -> AllocationId {
        unsafe { *self.0[i].get() }
    }

    fn set(&self, i: usize, value: AllocationId) {
        unsafe {
            *self.0[i].get() = value;
        }
    }

    fn swap(&self, a: usize, b: usize) {
        unsafe {
            std::ptr::swap(self.0[a].get(), self.0[b].get());
        }
    }
}

/// The same WyRand generator and forward shuffle used by LLFree's eval harness.
struct WyRand {
    seed: u64,
}

impl WyRand {
    fn new(seed: u64) -> Self {
        Self { seed }
    }

    fn generate(&mut self) -> u64 {
        self.seed = self.seed.wrapping_add(0xa076_1d64_78bd_642f);
        let product = (self.seed as u128)
            .wrapping_mul((self.seed ^ 0xe703_7ed1_a0b4_28db) as u128);
        (product.wrapping_shr(64) ^ product) as u64
    }

    fn range(&mut self, start: usize, end: usize) -> usize {
        debug_assert!(start < end);
        start + (self.generate() % (end - start) as u64) as usize
    }

    fn shuffle(&mut self, slots: &SharedSlots, len: usize) {
        for i in 0..len.saturating_sub(1) {
            slots.swap(i, self.range(i, len));
        }
    }
}

fn rand_run(
    order: usize,
    threads: usize,
    allocs: usize,
    repetitions: usize,
) -> Perf {
    let mut owners: Vec<Handle> = (0..threads).map(new_handle).collect();
    let slots = SharedSlots::new(allocs * threads);
    let barrier = Barrier::new(threads);

    std::thread::scope(|scope| {
        let handles: Vec<_> = owners
            .iter_mut()
            .enumerate()
            .map(|(cpu, handle)| {
                let barrier = &barrier;
                let slots = &slots;
                scope.spawn(move || {
                    pin_worker(cpu);
                    let total = Instant::now();
                    let mut get_ns = 0;
                    let mut put_ns = 0;

                    for _ in 0..repetitions {
                        barrier.wait();
                        let timer = Instant::now();
                        for offset in 0..allocs {
                            slots.set(
                                cpu * allocs + offset,
                                black_box(
                                    handle.alloc(order).expect("GrabAlloc allocation failed"),
                                ),
                            );
                        }
                        get_ns += timer.elapsed().as_nanos() / allocs as u128;

                        barrier.wait();
                        if cpu == 0 {
                            // Match LLFree's WyRand::new(42).shuffle(...) exactly.
                            WyRand::new(42).shuffle(slots, allocs * threads);
                        }
                        barrier.wait();

                        let timer = Instant::now();
                        for offset in 0..allocs {
                            handle.free(slots.get(cpu * allocs + offset));
                        }
                        put_ns += timer.elapsed().as_nanos() / allocs as u128;
                    }

                    Perf {
                        get_avg: get_ns / repetitions as u128,
                        put_avg: put_ns / repetitions as u128,
                        total: total.elapsed().as_millis(),
                        ..Perf::default()
                    }
                })
            })
            .collect();
        let results = handles.into_iter().map(|h| h.join().unwrap()).collect();
        Perf::aggregate(results, allocs)
    })
}
