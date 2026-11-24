#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$SCRIPT_DIR/bin"

ARCH="$(uname -m || true)"
OPT_FLAGS="-O3 -std=c++17 -pthread -fno-math-errno -funroll-loops"
if [ "$ARCH" = "x86_64" ]; then
    # Use x86-64-v3 (AVX2 + FMA + BMI2 + POPCNT) when supported by compiler and host
    if grep -qw avx2 /proc/cpuinfo 2>/dev/null && g++ -march=x86-64-v3 -x c++ -c /dev/null -o /dev/null 2>/dev/null; then
        OPT_FLAGS="$OPT_FLAGS -march=x86-64-v3"
    elif g++ -march=native -x c++ -c /dev/null -o /dev/null 2>/dev/null; then
        OPT_FLAGS="$OPT_FLAGS -march=native"
    fi
fi

g++ $OPT_FLAGS -I"$SCRIPT_DIR/src" "$SCRIPT_DIR/src/main.cpp" -o "$SCRIPT_DIR/bin/stratamsa"
