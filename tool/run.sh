#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <in.fasta> <out.afa> [threads]" >&2
    exit 1
fi

IN_FASTA="$1"
OUT_AFA="$2"
THREADS="${3:-1}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="$SCRIPT_DIR/bin/stratamsa"

if [ ! -x "$BIN" ]; then
    "$SCRIPT_DIR/build.sh"
fi

exec "$BIN" "$IN_FASTA" "$OUT_AFA" "$THREADS"
