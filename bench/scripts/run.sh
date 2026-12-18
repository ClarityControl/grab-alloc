#!/usr/bin/env bash
# Runs every benchmark for GRAB and LLFree with the single `runner` binary.
#
# Usage: ./run.sh [workload ...]     (default: all of them)
#   workloads: bulk repeat rand claim_pressure steal_pressure fragmentation needle churn
#
# Environment (all optional):
#   MAX_THREADS    largest thread count (default 16); also the thread count for claim_pressure
#                  and fragmentation, and the per-thread share for bulk/repeat/rand
#   THREAD_COUNTS  thread counts swept by bulk/repeat/rand, space separated
#                  (default: powers of two up to MAX_THREADS)
#   CHURN_THREADS  thread counts for churn, comma separated (default: MAX_THREADS), e.g. 8,16
#   ITERATIONS     samples per data point (default 20)
#   ORDERS         orders for the non-needle workloads (default "0 1 2 3 4 5 6 9")
#   NEEDLE_ORDERS  orders for needle, 6 and/or 9 (default "6 9")
#   CHURN_LIVE / CHURN_PROFILES / CHURN_FACTOR   churn settings (25,50,75 / small,mixed,thp / 4)
#   CPUS           core count handed to both allocators (default 16, read by the runner)
#   WORKERS        claim_pressure worker cap (default 8, read by the runner)
#   OUT_DIR        where the CSVs go (default ./results)
#   MEMORY_GIB     memory size in GiB, baked in at build (default 8)
#   RUNNER_BIN     use this prebuilt runner binary instead of `cargo run --release`
#   RUNNER_MANIFEST  Cargo.toml of the runner crate (default ../Cargo.toml)
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNNER_BIN="${RUNNER_BIN:-}"
export MEMORY_GIB   # read at build time by the runner (default 8); ignored with RUNNER_BIN
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/results64}"
MAX_THREADS="${MAX_THREADS:-16}"
ITERATIONS="${ITERATIONS:-20}"
ORDERS="${ORDERS:-0 1 2 3 4 5 6 9}"
NEEDLE_ORDERS="${NEEDLE_ORDERS:-6 9}"
CHURN_THREADS="${CHURN_THREADS:-$MAX_THREADS}"
CHURN_LIVE="${CHURN_LIVE:-25,50,75}"
CHURN_PROFILES="${CHURN_PROFILES:-small,mixed,thp}"
CHURN_FACTOR="${CHURN_FACTOR:-4}"

RUNNER_MANIFEST="${RUNNER_MANIFEST:-$SCRIPT_DIR/../Cargo.toml}"
RUNNER_MANIFEST="$(cd -- "$(dirname -- "$RUNNER_MANIFEST")" && pwd)/$(basename -- "$RUNNER_MANIFEST")"
RUNNER_ROOT="$(dirname -- "$RUNNER_MANIFEST")"

if (( MAX_THREADS <= 0 || MAX_THREADS > 16 )); then
    echo "MAX_THREADS=$MAX_THREADS must be between 1 and 16" >&2
    exit 2
fi

csv() { local IFS=,; echo "$*"; }

if [[ -n "${THREAD_COUNTS:-}" ]]; then
    read -r -a THREAD_VALUES <<< "$THREAD_COUNTS"
else
    THREAD_VALUES=()
    for ((n = 1; n <= MAX_THREADS; n *= 2)); do
        THREAD_VALUES+=("$n")
    done
fi
read -r -a ORDER_VALUES <<< "$ORDERS"
read -r -a NEEDLE_VALUES <<< "$NEEDLE_ORDERS"
if ((${#NEEDLE_VALUES[@]} == 0)); then
    echo "NEEDLE_ORDERS must contain 6 and/or 9" >&2
    exit 2
fi
for n in "${NEEDLE_VALUES[@]}"; do
    if [[ "$n" != 6 && "$n" != 9 ]]; then
        echo "NEEDLE_ORDERS only supports orders 6 and 9 (got $n)" >&2
        exit 2
    fi
done

THREADS_CSV="$(csv "${THREAD_VALUES[@]}")"
ORDERS_CSV="$(csv "${ORDER_VALUES[@]}")"
NEEDLE_CSV="$(csv "${NEEDLE_VALUES[@]}")"

if (($#)); then
    BENCHMARKS=("$@")
else
    BENCHMARKS=(bulk repeat rand claim_pressure steal_pressure fragmentation needle churn)
fi

mkdir -p "$OUT_DIR"

run_runner() {
    if [[ -n "$RUNNER_BIN" ]]; then
        "$RUNNER_BIN" "$@"
    else
        (cd -- "$RUNNER_ROOT" && cargo +stable run --quiet --release --locked \
            --manifest-path "$RUNNER_MANIFEST" --bin runner -- "$@")
    fi
}

for bench in "${BENCHMARKS[@]}"; do
    case "$bench" in
        bulk|repeat|rand)
            args=(--threads "$THREADS_CSV" --max-threads "$MAX_THREADS" --orders "$ORDERS_CSV") ;;
        claim_pressure|steal_pressure|fragmentation)
            args=(--threads "$MAX_THREADS" --orders "$ORDERS_CSV") ;;
        needle)
            args=(--threads 1 --orders "$NEEDLE_CSV") ;;
        churn)
            args=(--threads "$CHURN_THREADS" --live "$CHURN_LIVE" \
                  --profiles "$CHURN_PROFILES" --churn "$CHURN_FACTOR") ;;
        *)
            echo "Unknown workload: $bench (use bulk, repeat, rand, claim_pressure, steal_pressure, fragmentation, needle, churn)" >&2
            exit 2
            ;;
    esac

    echo "== $bench: LLFree + GRAB =="
    run_runner --workload "$bench" "${args[@]}" \
        --iterations "$ITERATIONS" --outfile "$OUT_DIR/joint_${bench}.csv"
done

echo "CSV results are in: $OUT_DIR"