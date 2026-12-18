# GRAB (`grab_alloc`)

A `no_std` zero-dependency physical frame and 2 MiB region allocator for x86_64, built in Rust.

## Introduction

GRAB (*Granular Region Allocation with Bitmasks*) is a page allocator designed to be as fast as possible, while balancing speed with fragmentation. To achieve this, it uses bitmasks instead of free lists and atomics instead of global locks.

GRAB divides memory into 2 MiB *regions*, each broken down into smaller 256 KiB *nodes*. Each 4 KiB frame in a node is represented by a bit. Order availability is encoded compactly using two levels of *summary* bitmasks. Summaries are allowed to go stale-high, but never stale-low. This means that a search may waste some time in scanning regions that do not have the necessary order, but will never skip a region with the available order.

GRAB also partitions the available memory by CPU core. Each core gets a *reserved region*, which is the first place it starts allocating from. If it fails to do so, however, the core resorts to allocating into other cores' regions.

In total, GRAB's bookkeeping structures require 73 bytes of memory per 2 MiB region.

## Usage

GRAB is designed for in-kernel, `no_std` usage, and it also needs memory to hold its bookkeeping structures. As such, it is recommended to have a basic setup allocator that can allocate memory for the necessary structures.

## Constraints

- GRAB currently only supports x86-64 due to memory ordering assumptions and constraints that may not hold on ARM architectures. (Specifically, it relies on locked atomic RMW instructions acting as full store-to-load barriers.)
- GRAB only supports explicit allocation of orders 0-6 and 9. If an allocation of order 7 or 8 is attempted, it falls back to an order 9 allocation.
- GRAB makes no attempt to align allocations of orders 1-5, but it will never cross a node (256 KiB) boundary. Orders 6 and 9 are always aligned, and order 0 is trivially aligned.
- GRAB does not detect double-frees or invalid frees. It assumes that the `AllocationId` provided to it is valid.

## Comparison with LLFree

LLFree's performance was chosen as a reference point for GRAB because of its similar design and raw speed.

### Setup
Tests were run with the following configuration:
- **Host Machine**: ROG Zephyrus G14 GA403UM_GA403UM (1.0)
- **OS**: Fedora Linux 43 (Kernel: Linux 7.0.10-101.fc43.x86_64)
- **CPU**: AMD Ryzen 9 270
- **RAM**: 16 GiB

Tests were run at 8 GiB and 64 GiB, using the default run script.

### Results at a glance (8 GiB)

Get = allocate; put = free. Values are **ns per operation**, median of 20 iteration averages; lower is better. Both allocators use the same runner and release builds.

| Workload | Threads / order | GRAB get / put | LLFree get / put |
| --- | ---: | ---: | ---: |
| Bulk · allocate and free a batch | 16 / 0 (4 KiB) | **23 / 7** | 30 / 30 |
| Repeat · allocate and free one block repeatedly | 16 / 0 (4 KiB) | **30 / 30** | 49 / 49 |
| Random · randomized cross-thread frees | 16 / 0 (4 KiB) | **23 / 36** | 30 / 86.5 |
| Steal · reuse holes in another worker's regions | 2 / 0 (4 KiB) | **49 / 8** | 56 / 12 |
| Repeat · large block reuse | 1 / 9 (2 MiB) | 24 / 24 | **18 / 18** |

| Churn · mixed sizes, 16 threads, 50% live | GRAB | LLFree |
| --- | ---: | ---: |
| Churn latency · ns per call, lower is better | **55.5** | 232 |
| Free 2 MiB regions preserved · % of ideal, higher is better | **82.2%** | 58.1% |

## License

Licensed under either of

* Apache License, Version 2.0
  ([LICENSE-APACHE](LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
* MIT license
  ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.

## Contribution

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in the work by you, as defined in the
Apache-2.0 license, shall be dual licensed as above, without any
additional terms or conditions.   
