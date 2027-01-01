# NeuroLoop // Morpher

NeuroLoop is a Neural Network, it embeds audio inside a latent space, forming a neighborhood of related patterns that can be morphed through for remixes, sound effects, collages and beat building blocks.

It is written in pure Rust (no ext libs) and comes with a mobile-first HTML page. It runs train and infer on my cheap smartphone with 1 to 2 mio params.

## How does it work?

The net, an AutoEncoder with Dynamic Channel Mixing as Hyper-Net (similar to Attention) takes audio slices and puts them in a very small latent space. From there, these compressed points of audio you see in the 3D plot, their mixed form will be used to reconstruct the original. Because the latent space is so tiny and compressed (usually only about 1% of the original waveform) the net is forced to learn general patterns in the slices' waveform. Since many points overlap in latent, the net is able to generate new audio from these overlaps, which it has not seen in the training data before (generative model).

![Architecture](architecture.svg)

The fun thing here is, although the net is capable of learning many songs, cool results can be generated with only 1 song as training data:

- [Bones - DellGriffith](./audio/bones_dellgriffith_neuroloop_morph.wav)
- [Chrissy Jeey - Als du gingst](./audio/alsdugingst_neuroloop_morph.wav)

The results are somewhat dreamy, collage like, and they differ from the original, because all learned slices influenced each other, you can hear it in rhythmic morphs and blends. Play with the tempo in the frontend, this way, you turn your favorite songs into meditative loops with the highlights. Another cool use case is beat production, if you want to give your audio stems some morphy tunes. 

## Run it 

Being a small net with only five layers, the parameters are determined by the slice length. The longer your audio is, the longer the compute. On a Smartphone, you can train some 7s slices in an hour.

Parameters are to be fine tuned to the case, the initial values are the ones that worked for me. Make sure your wav data is mono and in the right sample rate.

So, find your parameters, slices (json) and sample rate of your.wav file and then compile it:

```bash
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
```

You will see the epoch log on console. If weights.bin is found, train will be skipped. 

```bash
ep 1100 | mse 1.7381e-2 | mean(h^2) 0.0593 | pull 0.0275 | max|z| 0.49 | sat 0.00 | p_cur 0.2000
ep 1125 | mse 1.6633e-2 | mean(h^2) 0.0575 | pull 0.0314 | max|z| 0.49 | sat 0.00 | p_cur 0.2000
ep 1150 | mse 1.5822e-2 | mean(h^2) 0.0552 | pull 0.0342 | max|z| 0.55 | sat 0.00 | p_cur 0.2000
```

After all, the server is running locally and gives the front end.

Kind regards,
Felix Bogdanski 

![Web Front-End](frontend.png)
