#!/usr/bin/env bash
set -euo pipefail

cargo build --release
exec target/release/krnl \
  data/data.wav \
  50000 \
  8e-5 \
  2e-4 \
  0.7 \
  0.08 \
  2e-4 \
  slices.json \
  0.2 \
  0.005 \
  0.1 \
  0.4 \
  1e-3 \
  0.08 \
  0.15 \
  --serve 127.0.0.1:8080

