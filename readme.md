# NeuroLoop · Sequencer

Generate dreamy loops of Audio for Beats and Remixes using a Recurrent Neural Net.

## 1. What the Sequencer Does & Role of the Neural Network

**NeuroLoop** embeds audio sequentially in fixed-size chunks inside a shared latent tensor space, forming a neighborhood of related patterns that can be looped for remixes or beat building blocks.

It is written in Rust and comes with a Web Front-End, to generate Loops.

![Web Front-End](frontend.png)
