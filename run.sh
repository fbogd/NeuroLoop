#!/usr/bin/env bash
set -euo pipefail

cargo build --release

args=(
  "data/data.wav"        # [0] wav_path: input WAV (PCM16)
  "50000"                # [1] epochs: training epochs (default: 3000)
  "8e-5"                 # [2] lr_enc: encoder learning rate (default: 8e-5)
  "2e-4"                 # [3] lr_dec: decoder learning rate (default: 2e-4)
  "0.7"                  # [4] jitter_prob: latent jitter probability (default: 0.7)
  "0.08"                 # [5] jitter_scale: latent jitter scale, annealed (default: 0.08)
  "2e-4"                 # [6] lambda_h2: weight on mean(h_mixed^2) (default: 2e-4)
  "slices.json"          # [7] slices_path: slice time ranges [start, end] in s
  "0.2"                  # [8] lambda_overlap: pairwise latent pull/distance weight
  "0.005"                # [9] lambda_z2: encoder pre-activation z^2 penalty
  "0.1"                  # [10] enc_init_scale: w_enc init scale
  "0.4"                  # [11] anneal_start_frac: epoch fraction (0.0-0.95) for annealing
  "1e-3"                 # [12] lambda_mix: m_mix regularization toward identity
  "0.08"                 # [13] mix_rand_scale: random m_mix jitter for latent_rand_*.wav
  "0.15"                 # [14] mix_blend_eye: identity blend (0.0-1.0) for random mix
  "--serve" "127.0.0.1:8080" # start HTTP server after run
  # "--resume"           # optional (also --continue): resume from weights.bin
  # "500"                # optional extra_epochs for --resume
)

exec target/release/krnl "${args[@]}"

