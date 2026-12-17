#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNNER_BIN="${RUNNER_BIN:-}"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/results}"
MAX_THREADS="${MAX_THREADS:-16}"
ITERATIONS="${ITERATIONS:-20}"
ORDERS="${ORDERS:-0 1 2 3 4 5 6 9}"

MEMORY_GIB="${MEMORY_GIB:-8}"

RUNNER_MANIFEST="${RUNNER_MANIFEST:-$SCRIPT_DIR/../Cargo.toml}"
LLFREE_MANIFEST="${LLFREE_MANIFEST:-$SCRIPT_DIR/../../llfree-rs/eval/Cargo.toml}"
RUNNER_MANIFEST="$(cd -- "$(dirname -- "$RUNNER_MANIFEST")" && pwd)/$(basename -- "$RUNNER_MANIFEST")"
LLFREE_MANIFEST="$(cd -- "$(dirname -- "$LLFREE_MANIFEST")" && pwd)/$(basename -- "$LLFREE_MANIFEST")"
RUNNER_ROOT="$(dirname -- "$RUNNER_MANIFEST")"
LLFREE_ROOT="$(cd -- "$(dirname -- "$LLFREE_MANIFEST")/.." && pwd)"

if (( MAX_THREADS <= 0 || MAX_THREADS > 16 )); then
    echo "MAX_THREADS=$MAX_THREADS must be between 1 and 16" >&2
    exit 2
fi

if [[ -n "${THREAD_COUNTS:-}" ]]; then
    read -r -a THREAD_VALUES <<< "$THREAD_COUNTS"
else
    THREAD_VALUES=()
    for ((n = 1; n <= MAX_THREADS; n *= 2)); do
        THREAD_VALUES+=("$n")
    done
fi
read -r -a ORDER_VALUES <<< "$ORDERS"

if (($#)); then
    BENCHMARKS=("$@")
else
    BENCHMARKS=(bulk repeat rand)
fi

mkdir -p "$OUT_DIR"

GRAB_X="$(IFS=,; echo "${THREAD_VALUES[*]}")"
GRAB_ORDERS="$(IFS=,; echo "${ORDER_VALUES[*]}")"

LLFREE_X_ARGS=()
for n in "${THREAD_VALUES[@]}"; do
    LLFREE_X_ARGS+=(--x "$n")
done

LLFREE_ORDER_ARGS=()
for n in "${ORDER_VALUES[@]}"; do
    LLFREE_ORDER_ARGS+=(--order "$n")
done


run_runner() {
    if [[ -n "$RUNNER_BIN" ]]; then
        "$RUNNER_BIN" "$@"
    else
        (cd -- "$RUNNER_ROOT" && cargo +stable bench \
            --locked --manifest-path "$RUNNER_MANIFEST" --bench runner -- "$@")
    fi
}

run_llfree() {
    (cd -- "$LLFREE_ROOT" && \
        RUST_LOG="${LLFREE_RUST_LOG:-off}" cargo +stable run \
            --quiet \
            --locked \
            --release \
            --manifest-path "$LLFREE_MANIFEST" \
            --bin bench \
            -- "$@")
}

if [[ -n "$RUNNER_BIN" ]]; then
    RUNNER_MEMORY_GIB=$("$RUNNER_BIN" --print-memory-gib)
else
    RUNNER_MEMORY_GIB=$(cd -- "$RUNNER_ROOT" && cargo +stable bench \
        --quiet --locked --manifest-path "$RUNNER_MANIFEST" --bench runner -- --print-memory-gib)
fi

if [[ ! "$MEMORY_GIB" =~ ^[0-9]+$ ]] || (( MEMORY_GIB != RUNNER_MEMORY_GIB )); then
    echo "MEMORY_GIB=$MEMORY_GIB must match the GRAB runner capacity (${RUNNER_MEMORY_GIB} GiB)" >&2
    exit 2
fi

for bench in "${BENCHMARKS[@]}"; do
    case "$bench" in
        bulk|repeat|rand) ;;
        *)
            echo "Unknown workload: $bench (use bulk, repeat, rand)" >&2
            exit 2
            ;;
    esac

    echo "== $bench: LLFree =="

    run_llfree \
        "$bench" LLFree \
        --threads "$MAX_THREADS" \
        --iterations "$ITERATIONS" \
        --memory "$MEMORY_GIB" \
        --stride 1 \
        --outfile "$OUT_DIR/llfree_${bench}.csv" \
        "${LLFREE_X_ARGS[@]}" \
        "${LLFREE_ORDER_ARGS[@]}"

    echo "== $bench: GRAB =="
    run_runner \
        "$bench" \
        --threads "$MAX_THREADS" \
        --iterations "$ITERATIONS" \
        --x "$GRAB_X" \
        --orders "$GRAB_ORDERS" \
        --outfile "$OUT_DIR/GRAB_${bench}.csv"
done

echo "CSV results are in: $OUT_DIR"
