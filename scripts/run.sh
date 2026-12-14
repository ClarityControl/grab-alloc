#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNNER_MANIFEST="${RUNNER_MANIFEST:-$SCRIPT_DIR/../Cargo.toml}"
RUNNER_BIN="${RUNNER_BIN:-}"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/results}"
MAX_THREADS="${MAX_THREADS:-16}"
ITERATIONS="${ITERATIONS:-20}"
ORDERS="${ORDERS:-0 1 2 3 4 5 6 9}"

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

HOARDER_X="$(IFS=,; echo "${THREAD_VALUES[*]}")"
HOARDER_ORDERS="$(IFS=,; echo "${ORDER_VALUES[*]}")"

run_runner() {
    if [[ -n "$RUNNER_BIN" ]]; then
        "$RUNNER_BIN" "$@"
    else
        cargo bench --locked --manifest-path "$RUNNER_MANIFEST" --bench runner -- "$@"
    fi
}

for bench in "${BENCHMARKS[@]}"; do
    case "$bench" in
        bulk|repeat|rand) ;;
        *)
            echo "Unknown workload: $bench (use bulk, repeat, rand)" >&2
            exit 2
            ;;
    esac

    echo "== $bench: HOARDER =="
    run_runner \
        "$bench" \
        --threads "$MAX_THREADS" \
        --iterations "$ITERATIONS" \
        --x "$HOARDER_X" \
        --orders "$HOARDER_ORDERS" \
        --outfile "$OUT_DIR/hoarder_${bench}.csv"
done

echo "CSV results are in: $OUT_DIR"