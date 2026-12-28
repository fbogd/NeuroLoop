# NeuroLoop // Morpher

NeuroLoop is a Neural Network, it embeds audio inside a latent space, forming a neighborhood of related patterns that can be morphed through for remixes, sound effects, collages and beat building blocks.

It is written in pure Rust (no ext libs) and comes with a mobile-first HTML page. It runs train and infer on my cheap Smartphone with 1 to 2 mio params.

## How does it work?

The net, an AutoEncoder with Dynamic Channel Mixing as Hyper-Net (similar to Attention) takes audio slices of arbitrary length and puts them in a very small latent space. From there, these compressed points of audio you see in the 3D plot, their mixed form will be used to reconstruct the original. Because the latent space is so tiny and compressed (usually only about 1% of the original waveform) the net is forced to learn general patterns in the slices' waveform. Since many points overlap in latent, the net is able to generate new audio from these overlaps, which it has not seen in the training data before (generative model).

![Architecture](architecture.svg)

The fun thing here is, although the net is capable of learning many songs, cool results can be generated with only 1 song as training data:

- [Bones - DellGriffith](./audio/dellgriffith.wav) 
- [Chrissy Jeey - Als du gingst](./audio/alsdugingst.wav)

The results are somewhat dreamy, collage like, and they differ from the original, because all learned slices influenced each other, you can hear it in rhythmic morphs and blends. This way, you turn your favorite songs into meditative loops with the highlights. Another use case is beat production, if you want to give your audio stems some morphy tunes. 

## Run it 

Being a small net with only five layers, the parameters are determined by the slice length. The longer your audio is, the longer the compute. On a Smartphone, you can train some 7s slices in an hour.

Parameters are to be fine tuned to the case, the initial values are the ones that worked for me. Make sure your wav data is mono and in the right sample rate.

So, find your parameters, slices (json) and sample rate of your.wav file and then compile it:

```bash
cargo compile --release
```
Then run:

```bash
Usage: krnl <data.wav> [epochs] [lr_enc] [lr_dec] [jitter_prob] [jitter_scale] [lambda_h2] [slices.json] [lambda_overlap] [lambda_z2] [enc_init_scale] [anneal_start_frac] [lambda_mix] [mix_rand_scale] [mix_blend_eye] [--serve [bind_addr]]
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
