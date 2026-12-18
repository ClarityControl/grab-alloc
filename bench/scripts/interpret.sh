#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
INPUT_DIR="${1:-$SCRIPT_DIR/results64}"
OUTPUT_HTML="${2:-$SCRIPT_DIR/results_GRAB.html}"

exec python3 "$SCRIPT_DIR/interpret.py" "$INPUT_DIR" --out "$OUTPUT_HTML"
