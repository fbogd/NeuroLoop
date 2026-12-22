# NeuroLoop · Article, Mathematics & Architecture

Generate dreamy loops of Audio for beats and remixes using a Recurrent Neural Net.

## 1. What the Sequencer Does & Role of the Neural Network

**NeuroLoop** embeds audio sequentially in fixed-size chunks inside a shared latent tensor space, forming a neighborhood of related patterns that can be looped for remixes or beat building blocks[span_1](start_span)[span_1](end_span). The raw wave $\mathcal{X}_n \in [-1,1]^{128 \times 128}$ is partitioned in 3D blocks $\mathcal{G} = \operatorname{Grid}_h \times \operatorname{Grid}_w$ into windows or tiles of size $W_h \times W_w$[span_2](start_span)[span_2](end_span). Larger windows $(W_h, W_w)$ capture longer temporal/spectral context (calmer, more coherent loops), whereas smaller windows preserve finer transients but tend to produce edge or phasing artifacts in loops[span_3](start_span)[span_3](end_span).

The neural network maps $\mathcal{X}_n$ through a dense LeakyReLU path and a forget gate ($\ge 0.25$) into the compact latent tensor $\mathcal{H}_n \in \mathbb{R}^{4 \times 4}$, then decodes it linearly into $\mathcal{X}_{n+1} \in \mathbb{R}^{128 \times 128}$ under $\mathcal{L}_{\text{MSE}} + \mathcal{L}_{\text{decorr}} + \mathcal{L}_{\text{balance}}$[span_4](start_span)[span_4](end_span).

## 2. Sequencer Mathematics & Latent Walks

With window dimensions $W_h = \lceil 128 / \text{Grid}_h \rceil$ and $W_w = \lceil 128 / \text{Grid}_w \rceil$ (as well as overlap factor $\beta \in [0,1)$), $\text{Grid}_{h,w}$ determines both the effective window span $\Delta t_w = W_w / f_s$ and the tile count within the loop[span_5](start_span)[span_5](end_span). If $\text{Grid}_{h,w}$ is too coarse, local detail fidelity under pitch-shifting drops; if the grid is too fine, the number of transitions rises and increases the risk of jumps during the walk[span_6](start_span)[span_6](end_span).

With flattened input tensor $\mathbf{x}_n = \operatorname{vec}(\mathcal{X}_n) \in \mathbb{R}^{16384}$, latent state $\mathbf{h}_n = \operatorname{vec}(\mathcal{H}_n) \in \mathbb{R}^{16}$, and gate tensor $\mathbf{g}_n = \max\!\big(0.25,\, \sigma(\mathbf{W}_g \mathbf{x}_n + \mathbf{b}_g)\big) \in [0.25, 1]^{16}$, the transition score matrix $S_{u,v}$ for the walk is[span_7](start_span)[span_7](end_span):

$$S_{u,v} = (1 - \alpha)\, s_{\text{lat}}(\mathbf{h}_u, \mathbf{h}_v) + \alpha\, \bar{g}_u\, s_{\text{fb}}(\mathbf{h}_u, \mathbf{h}_v) - \lambda_{\text{cd}}\, c_v, \qquad \bar{g}_u = \frac{1}{16}\sum_{i=1}^{16} g_{u,i}$$

For track tensor $k$, $\rho_k = 2^{o_k + \Delta\text{ct}_k / 1200}$; the output tensor $\mathbf{y}(t)$ blends $\mathcal{X}_n$ and activated pitch tracks using the gate mask $\mathbb{I}_{[a_k, b_k]}(t)$[span_8](start_span)[span_8](end_span).

## 3. Memory Block & Neural Connection

In the window cascade $\mathcal{F}_{i,j} \in \mathbb{R}^{W_h \times W_w}$, $(\text{Grid}_h, \text{Grid}_w)$ sets how many windows are chained per loop cycle: a small grid (e.g., $4 \times 4$) produces long, smooth loops with low loop frequency, whereas a large grid (e.g., $16 \times 16$) produces short, dense loops with stronger modulation and higher OLA crossfade demand[span_9](start_span)[span_9](end_span).

<svg viewBox="0 0 720 220" role="img" aria-label="Diagram of the Memory Block and the neural connection" style="width:100%;height:auto;display:block;border-radius:10px;background:#080c1c;border:1px solid rgba(34,243,255,0.22);">
  <defs>
    <marker id="arrCyan" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
      <path d="M0,0 L8,4 L0,8 Z" fill="#22f3ff" />
    </marker>
    <marker id="arrMag" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
      <path d="M0,0 L8,4 L0,8 Z" fill="#ff3ea5" />
    </marker>
    <marker id="arrSolar" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
      <path d="M0,0 L8,4 L0,8 Z" fill="#ffb84d" />
    </marker>
  </defs>

  <rect x="20" y="34" width="165" height="150" rx="10" fill="#121a35" stroke="#22f3ff" stroke-width="1.5" />
  <text x="102" y="58" fill="#22f3ff" font-size="12" font-weight="700" text-anchor="middle">MEMORY BLOCK</text>
  <rect x="36" y="72" width="133" height="24" rx="5" fill="#1c274d" stroke="rgba(34,243,255,0.4)" />
  <text x="102" y="88" fill="#eef4ff" font-size="10.5" text-anchor="middle">X_n ∈ [-1,1]^(128×128)</text>
  <rect x="36" y="104" width="133" height="24" rx="5" fill="#1c274d" stroke="rgba(255,62,165,0.4)" />
  <text x="102" y="120" fill="#ff9fd0" font-size="10.5" text-anchor="middle">Latent H_n ∈ R^(4×4)</text>
  <rect x="36" y="136" width="133" height="34" rx="5" fill="#1c274d" stroke="rgba(255,184,77,0.45)" />
  <text x="102" y="157" fill="#ffe0a6" font-size="10.5" text-anchor="middle">c_v &amp; Route (Z_n→Z_n+1)</text>

  <rect x="265" y="46" width="185" height="126" rx="10" fill="#1d1332" stroke="#ff3ea5" stroke-width="1.5" />
  <text x="357" y="70" fill="#ff9fd0" font-size="12" font-weight="700" text-anchor="middle">NEURAL NETWORK</text>
  <circle cx="305" cy="108" r="10" fill="#22f3ff" opacity="0.85" />
  <circle cx="305" cy="142" r="10" fill="#22f3ff" opacity="0.85" />
  <circle cx="362" cy="112" r="11" fill="#ff3ea5" opacity="0.9" />
  <circle cx="362" cy="144" r="11" fill="#ff3ea5" opacity="0.9" />
  <circle cx="416" cy="128" r="12" fill="#ffb84d" opacity="0.95" />
  <line x1="315" y1="108" x2="351" y2="112" stroke="#eef4ff" stroke-opacity="0.45" />
  <line x1="315" y1="108" x2="351" y2="144" stroke="#eef4ff" stroke-opacity="0.3" />
  <line x1="315" y1="142" x2="351" y2="112" stroke="#eef4ff" stroke-opacity="0.3" />
  <line x1="315" y1="142" x2="351" y2="144" stroke="#eef4ff" stroke-opacity="0.45" />
  <line x1="373" y1="112" x2="404" y2="128" stroke="#ffb84d" stroke-opacity="0.7" />
  <line x1="373" y1="144" x2="404" y2="128" stroke="#ffb84d" stroke-opacity="0.7" />

  <rect x="528" y="54" width="172" height="110" rx="10" fill="#121c2e" stroke="#ffb84d" stroke-width="1.5" />
  <text x="614" y="78" fill="#ffe0a6" font-size="12" font-weight="700" text-anchor="middle">SEQUENCER BUS</text>
  <text x="614" y="104" fill="#eef4ff" font-size="10.5" text-anchor="middle">K Pitch Tracks (OLA)</text>
  <text x="614" y="126" fill="#8ef9ff" font-size="10.5" text-anchor="middle">Reverb + Echo (≤ 10 s)</text>
  <text x="614" y="148" fill="#ffb84d" font-size="10.5" text-anchor="middle">Master &amp; WAV Export</text>

  <line x1="185" y1="110" x2="262" y2="110" stroke="#22f3ff" stroke-width="2" marker-end="url(#arrCyan)" />
  <line x1="450" y1="110" x2="525" y2="110" stroke="#ffb84d" stroke-width="2" marker-end="url(#arrSolar)" />
  <path d="M 357,172 C 357,208 102,208 102,186" fill="none" stroke="#ff3ea5" stroke-width="2" stroke-dasharray="5,4" marker-end="url(#arrMag)" />
  <text x="232" y="201" fill="#ff9fd0" font-size="10" text-anchor="middle">Gate g_n(≥0.25) &amp; Mix α</text>
</svg>

## 4. Parameter Count & Computation (803,120 Weights)

Window size and latent tensor space size determine the parameter count[span_10](start_span)[span_10](end_span). With $D_{\text{in}} = 128 \cdot 128 = 16{,}384$ and $D_{\text{lat}} = 4 \cdot 4 = 16$, the total parameter count of the dense tensor contractions remains unchanged, while $\text{Grid}_h \times \text{Grid}_w$ sets the window size $(W_h, W_w) = (128/\text{Grid}_h, 128/\text{Grid}_w)$ for loop segmentation[span_11](start_span)[span_11](end_span):

$$N_{\text{params}} = \underbrace{\big(D_{\text{lat}} D_{\text{in}} + D_{\text{lat}}\big)}_{\text{LeakyReLU path}} + \underbrace{\big(D_{\text{lat}} D_{\text{in}} + D_{\text{lat}}\big)}_{\text{Forget gate}} + \underbrace{\big(D_{\text{in}} D_{\text{lat}} + D_{\text{in}}\big)}_{\text{Linear decoder}} + \Delta_{\text{head}} = 803{,}120$$

Consequences for loops: a small window area $W_h \cdot W_w$ (large $\text{Grid}_{h,w}$) breaks the loop into many short, rapid repetitions with higher edge and click propensity; a large window area (small $\text{Grid}_{h,w}$) smooths the loop trajectory, but reduces local transient sharpness during pitch tracking[span_12](start_span)[span_12](end_span). Active status from `/api/state` is populated dynamically in the UI (`#modelDimSummary`)[span_13](start_span)[span_13](end_span).

| Tensor Block | Tensor Dimensions | Parameters |
| :--- | :--- | :--- |
| Dense LeakyReLU | $\mathbf{W}_{\text{enc}} \in \mathbb{R}^{16 \times 16384},\; \mathbf{b}_{\text{enc}} \in \mathbb{R}^{16}$ | $16 \cdot 16384 + 16 = 262{,}160$ |
| Forget Gate ($\min = 0.25$) | $\mathbf{W}_g \in \mathbb{R}^{16 \times 16384},\; \mathbf{b}_g \in \mathbb{R}^{16}$ | $16 \cdot 16384 + 16 = 262{,}160$ |
| Linear Dense Decoder | $\mathbf{W}_{\text{dec}} \in \mathbb{R}^{16384 \times 16},\; \mathbf{b}_{\text{dec}} \in \mathbb{R}^{16384}$ | $16384 \cdot 16 + 16384 = 278{,}528$ |
| Remainder / Head Offset $\Delta_{\text{head}}$ | $803{,}120 - 802{,}848$ (e.g., extra bias/norm) | $272$[span_14](start_span)[span_14](end_span) |

