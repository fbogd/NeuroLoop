use std::env;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const SAMPLE_RATE: usize = 16_384;
const DEFAULT_SLICE_SAMPLES: usize = SAMPLE_RATE * 3; // Fallback without slices.json
const LATENT_DIM: usize = 18;
const MIX_LEN: usize = LATENT_DIM * LATENT_DIM;
const BEST_SEED: u64 = 0x9E37_79B9_D1B5_4A32;
const LATENT_BMP: &str = "latent_3d.bmp";
const WEIGHTS_FILE: &str = "weights.bin";
const WEIGHTS_MAGIC: &[u8; 8] = b"KRNLAE02";
const SAVE_EVERY_EPOCHS: usize = 250;
const RAND_WAV_COUNT: usize = 4;
const WALK_CHUNK_SAMPLES: usize = 57_344; // ~3.5 s at 16384 Hz (7 s at 8192 Hz)
const WALK_XFADE_SAMPLES: usize = 512; // Weichere Übergänge in /generate
const MAX_STUCK_CHUNKS: usize = 3; // Nach max. 3 sehr ähnlichen Chunks weiterdriften
const STUCK_DELTA_EPS: f32 = 0.015;
const PERM_TARGET_PEAK: f32 = 1.0;
const LAMBDA_RMS: f32 = 1.0;
const HYPER_MIX_SCALE: f32 = 0.20;
const HYPER_L2_REG: f32 = 1e-5;
const BEZIER_ARC_SCALE: f32 = 0.42;

#[derive(Clone)]
struct TrainEpochLog {
    epoch: usize,
    mse: f32,
    mean_h2: f32,
    pull: f32,
    max_abs_z: f32,
    sat_ratio: f64,
    cur_pull: f32,
}

#[derive(Clone)]
struct TrainReport {
    loaded_from_weights: bool,
    wav_path: String,
    slices_path: String,
    slice_dim: usize,
    latent_dim: usize,
    sample_rate: usize,
    epochs_configured: usize,
    best_epoch: usize,
    best_mse: f32,
    best_sat_ratio: f64,
    best_score: f64,
    m_mix_min: f32,
    m_mix_max: f32,
    m_mix_frob_norm: f32,
    epochs: Vec<TrainEpochLog>,
}

struct ServerState {
    ae: DenseAE,
    neuroloop_html_path: PathBuf,
    wav_path: String,
    song_wav_bytes: Vec<u8>,
    slices_json_raw: String,
    slice_names: Vec<String>,
    slice_latents: Vec<Vec<f32>>,
    slice_rms: Vec<f32>,
    train_report: TrainReport,
}

struct Adam1D {
    m: Vec<f32>,
    v: Vec<f32>,
    t: usize,
}

impl Adam1D {
    fn new(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
        }
    }

    fn step(&mut self, p: &mut [f32], g: &[f32], lr: f32) {
        self.t += 1;
        let bc1 = 1.0 - 0.9_f32.powi(self.t as i32);
        let bc2 = 1.0 - 0.999_f32.powi(self.t as i32);
        for i in 0..p.len() {
            self.m[i] = 0.9 * self.m[i] + 0.1 * g[i];
            self.v[i] = 0.999 * self.v[i] + 0.001 * g[i] * g[i];
            p[i] -= lr * (self.m[i] / bc1) / ((self.v[i] / bc2).sqrt() + 1e-8);
        }
    }
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn splitmix64_f32(state: &mut u64) -> f32 {
    let z = splitmix64_next(state);
    ((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
}

#[inline]
fn splitmix64_u01(state: &mut u64) -> f32 {
    let z = splitmix64_next(state);
    ((z >> 40) as f32) / ((1u32 << 24) as f32)
}

#[inline]
fn pow2_jitter(rng: &mut u64, prob: f32, jitter_scale: f32) -> f32 {
    if jitter_scale <= 0.0 || splitmix64_u01(rng) >= prob {
        return 0.0;
    }
    let u = splitmix64_u01(rng);
    let x = -8.0 + u * 7.0;
    let sign = if (splitmix64_next(rng) & 1) == 0 {
        1.0
    } else {
        -1.0
    };
    sign * (2.0_f32).powf(x) * jitter_scale
}

#[derive(Clone)]
struct AeWeights {
    w_enc: Vec<f32>,
    b_enc: Vec<f32>,
    m_mix: Vec<f32>,
    w_hyper: Vec<f32>,
    b_hyper: Vec<f32>,
    w_dec: Vec<f32>,
    b_dec: Vec<f32>,
}

fn write_f32_slice<W: Write>(w: &mut W, data: &[f32]) -> io::Result<()> {
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_f32_vec<R: Read>(r: &mut R, len: usize) -> io::Result<Vec<f32>> {
    let mut out = vec![0.0_f32; len];
    let mut buf = [0u8; 4];
    for v in out.iter_mut() {
        r.read_exact(&mut buf)?;
        *v = f32::from_le_bytes(buf);
    }
    Ok(out)
}

fn save_weights_bin(path: &Path, dim: usize, snap: &AeWeights) -> io::Result<()> {
    let tmp_path = path.with_extension("bin.tmp");
    {
        let mut w = BufWriter::new(File::create(&tmp_path)?);
        w.write_all(WEIGHTS_MAGIC)?;
        w.write_all(&(dim as u32).to_le_bytes())?;
        w.write_all(&(LATENT_DIM as u32).to_le_bytes())?;
        write_f32_slice(&mut w, &snap.w_enc)?;
        write_f32_slice(&mut w, &snap.b_enc)?;
        write_f32_slice(&mut w, &snap.m_mix)?;
        write_f32_slice(&mut w, &snap.w_hyper)?;
        write_f32_slice(&mut w, &snap.b_hyper)?;
        write_f32_slice(&mut w, &snap.w_dec)?;
        write_f32_slice(&mut w, &snap.b_dec)?;
        w.flush()?;
    }
    if path.exists() {
        std::fs::remove_file(path)?;
    }
    std::fs::rename(&tmp_path, path)
}

fn load_weights_bin(path: &Path, expected_dim: usize) -> io::Result<AeWeights> {
    let mut r = BufReader::new(File::open(path)?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != WEIGHTS_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid magic header in weights.bin (expected KRNLAE02)",
        ));
    }
    let mut u4 = [0u8; 4];
    r.read_exact(&mut u4)?;
    let dim = u32::from_le_bytes(u4) as usize;
    r.read_exact(&mut u4)?;
    let latent_dim = u32::from_le_bytes(u4) as usize;

    if dim != expected_dim || latent_dim != LATENT_DIM {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Dimension mismatch in weights.bin: file has {}x{}, expected {}x{}",
                dim, latent_dim, expected_dim, LATENT_DIM
            ),
        ));
    }

    let w_enc = read_f32_vec(&mut r, LATENT_DIM * dim)?;
    let b_enc = read_f32_vec(&mut r, LATENT_DIM)?;
    let m_mix = read_f32_vec(&mut r, MIX_LEN)?;
    let w_hyper = read_f32_vec(&mut r, MIX_LEN * LATENT_DIM)?;
    let b_hyper = read_f32_vec(&mut r, MIX_LEN)?;
    let w_dec = read_f32_vec(&mut r, dim * LATENT_DIM)?;
    let b_dec = read_f32_vec(&mut r, dim)?;

    Ok(AeWeights {
        w_enc,
        b_enc,
        m_mix,
        w_hyper,
        b_hyper,
        w_dec,
        b_dec,
    })
}

#[derive(Clone)]
struct DenseAE {
    dim: usize,
    w_enc: Vec<f32>,
    b_enc: Vec<f32>,
    m_mix: Vec<f32>,
    w_hyper: Vec<f32>,
    b_hyper: Vec<f32>,
    w_dec: Vec<f32>,
    b_dec: Vec<f32>,
    opt_we: Adam1D,
    opt_be: Adam1D,
    opt_mix: Adam1D,
    opt_whyper: Adam1D,
    opt_bhyper: Adam1D,
    opt_wd: Adam1D,
    opt_bd: Adam1D,
    jitter_rng: u64,
}

impl Clone for Adam1D {
    fn clone(&self) -> Self {
        Self {
            m: self.m.clone(),
            v: self.v.clone(),
            t: self.t,
        }
    }
}

impl DenseAE {
    fn new(dim: usize, seed: u64, enc_init_scale: f32) -> Self {
        let mut s = seed;
        let xavier_enc = (6.0 / (dim + LATENT_DIM) as f32).sqrt() * enc_init_scale;
        let xavier_dec = (6.0 / (LATENT_DIM + dim) as f32).sqrt();

        let w_enc: Vec<f32> = (0..LATENT_DIM * dim)
            .map(|_| splitmix64_f32(&mut s) * xavier_enc)
            .collect();
        let w_dec: Vec<f32> = (0..dim * LATENT_DIM)
            .map(|_| splitmix64_f32(&mut s) * xavier_dec)
            .collect();

        let mut m_mix = vec![0.0_f32; MIX_LEN];
        for r in 0..LATENT_DIM {
            for c in 0..LATENT_DIM {
                let base = if r == c { 1.0 } else { 0.0 };
                m_mix[r * LATENT_DIM + c] = base + splitmix64_f32(&mut s) * 0.01;
            }
        }

        let w_hyper = vec![0.0_f32; MIX_LEN * LATENT_DIM];
        let b_hyper = vec![0.0_f32; MIX_LEN];

        Self {
            opt_we: Adam1D::new(w_enc.len()),
            opt_be: Adam1D::new(LATENT_DIM),
            opt_mix: Adam1D::new(m_mix.len()),
            opt_whyper: Adam1D::new(w_hyper.len()),
            opt_bhyper: Adam1D::new(b_hyper.len()),
            opt_wd: Adam1D::new(w_dec.len()),
            opt_bd: Adam1D::new(dim),
            dim,
            w_enc,
            b_enc: vec![0.0; LATENT_DIM],
            m_mix,
            w_hyper,
            b_hyper,
            w_dec,
            b_dec: vec![0.0; dim],
            jitter_rng: seed ^ 0xD1B5_4A32_9E37_79B9,
        }
    }

    fn snapshot(&self) -> AeWeights {
        AeWeights {
            w_enc: self.w_enc.clone(),
            b_enc: self.b_enc.clone(),
            m_mix: self.m_mix.clone(),
            w_hyper: self.w_hyper.clone(),
            b_hyper: self.b_hyper.clone(),
            w_dec: self.w_dec.clone(),
            b_dec: self.b_dec.clone(),
        }
    }

    fn restore(&mut self, snap: &AeWeights) {
        self.w_enc.copy_from_slice(&snap.w_enc);
        self.b_enc.copy_from_slice(&snap.b_enc);
        self.m_mix.copy_from_slice(&snap.m_mix);
        self.w_hyper.copy_from_slice(&snap.w_hyper);
        self.b_hyper.copy_from_slice(&snap.b_hyper);
        self.w_dec.copy_from_slice(&snap.w_dec);
        self.b_dec.copy_from_slice(&snap.b_dec);
    }

    fn encode_deterministic(&self, x: &[f32]) -> Vec<f32> {
        let mut z = vec![0.0_f32; LATENT_DIM];
        for j in 0..LATENT_DIM {
            let mut acc = self.b_enc[j];
            let row = &self.w_enc[j * self.dim..(j + 1) * self.dim];
            for i in 0..self.dim {
                acc += row[i] * x[i];
            }
            z[j] = acc.tanh();
        }
        z
    }

    fn compute_hyper_mix_from_base(&self, h: &[f32], m_base: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut hyper_th = vec![0.0_f32; MIX_LEN];
        let mut m_dyn = vec![0.0_f32; MIX_LEN];
        for k in 0..MIX_LEN {
            let mut acc = self.b_hyper[k];
            let row = &self.w_hyper[k * LATENT_DIM..(k + 1) * LATENT_DIM];
            for j in 0..LATENT_DIM {
                acc += row[j] * h[j];
            }
            let th = acc.tanh();
            hyper_th[k] = th;
            m_dyn[k] = m_base[k] + HYPER_MIX_SCALE * th;
        }
        (m_dyn, hyper_th)
    }

    fn compute_dynamic_mix(&self, h: &[f32]) -> Vec<f32> {
        self.compute_hyper_mix_from_base(h, &self.m_mix).0
    }

    fn mix_latent(&self, h: &[f32]) -> Vec<f32> {
        let m_dyn = self.compute_dynamic_mix(h);
        mix_latent_with_matrix(h, &m_dyn)
    }

    fn decode(&self, h: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0_f32; self.dim];
        for i in 0..self.dim {
            let mut acc = self.b_dec[i];
            let row = &self.w_dec[i * LATENT_DIM..(i + 1) * LATENT_DIM];
            for j in 0..LATENT_DIM {
                acc += row[j] * h[j];
            }
            y[i] = acc;
        }
        y
    }

    fn decode_with_mix(&self, h: &[f32], m_mix: &[f32]) -> Vec<f32> {
        let h_mixed = mix_latent_with_matrix(h, m_mix);
        self.decode(&h_mixed)
    }

    fn decode_with_hyper_base(&self, h: &[f32], m_base: &[f32]) -> Vec<f32> {
        let m_dyn = self.compute_hyper_mix_from_base(h, m_base).0;
        self.decode_with_mix(h, &m_dyn)
    }

    fn forward(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let h = self.encode_deterministic(x);
        let h_mixed = self.mix_latent(&h);
        let y = self.decode(&h_mixed);
        (h, y)
    }

    #[allow(clippy::too_many_arguments)]
    fn train_full_batch(
        &mut self,
        batch: &[&[f32]],
        active_lens: &[usize],
        lr_enc: f32,
        lr_dec: f32,
        lr_mix: f32,
        jitter_prob: f32,
        jitter_scale: f32,
        lambda_h2: f32,
        lambda_overlap: f32,
        lambda_z2: f32,
        lambda_mix: f32,
        lambda_rms: f32,
    ) -> (f32, f32, f32, f32) {
        let b_len = batch.len().max(1);
        let n = b_len as f32;
        let inv_k = 1.0 / LATENT_DIM as f32;

        let mut g_we = vec![0.0_f32; self.w_enc.len()];
        let mut g_be = vec![0.0_f32; LATENT_DIM];
        let mut g_mix = vec![0.0_f32; MIX_LEN];
        let mut g_whyper = vec![0.0_f32; self.w_hyper.len()];
        let mut g_bhyper = vec![0.0_f32; MIX_LEN];
        let mut g_wd = vec![0.0_f32; self.w_dec.len()];
        let mut g_bd = vec![0.0_f32; self.dim];

        let mut zs = vec![0.0_f32; b_len * LATENT_DIM];
        let mut hs = vec![0.0_f32; b_len * LATENT_DIM];
        let mut m_dyns = vec![0.0_f32; b_len * MIX_LEN];
        let mut hyper_ths = vec![0.0_f32; b_len * MIX_LEN];
        let mut h_mixes = vec![0.0_f32; b_len * LATENT_DIM];
        let mut d_h_mixes = vec![0.0_f32; b_len * LATENT_DIM];

        let mut mse = 0.0_f64;
        let mut h2_sum = 0.0_f64;
        let mut max_abs_z = 0.0_f32;

        for (bi, &x) in batch.iter().enumerate() {
            let z_slice = &mut zs[bi * LATENT_DIM..(bi + 1) * LATENT_DIM];
            for j in 0..LATENT_DIM {
                let mut acc = self.b_enc[j];
                let row = &self.w_enc[j * self.dim..(j + 1) * self.dim];
                for i in 0..self.dim {
                    acc += row[i] * x[i];
                }
                z_slice[j] = acc;
                max_abs_z = max_abs_z.max(acc.abs());
            }

            let h_slice = &mut hs[bi * LATENT_DIM..(bi + 1) * LATENT_DIM];
            for j in 0..LATENT_DIM {
                let base = z_slice[j].tanh();
                let delta = pow2_jitter(&mut self.jitter_rng, jitter_prob, jitter_scale);
                h_slice[j] = (base + delta).clamp(-1.0, 1.0);
            }

            let m_dyn_slice = &mut m_dyns[bi * MIX_LEN..(bi + 1) * MIX_LEN];
            let hth_slice = &mut hyper_ths[bi * MIX_LEN..(bi + 1) * MIX_LEN];
            for k in 0..MIX_LEN {
                let mut acc = self.b_hyper[k];
                let row = &self.w_hyper[k * LATENT_DIM..(k + 1) * LATENT_DIM];
                for j in 0..LATENT_DIM {
                    acc += row[j] * h_slice[j];
                }
                let th = acc.tanh();
                hth_slice[k] = th;
                m_dyn_slice[k] = self.m_mix[k] + HYPER_MIX_SCALE * th;
            }

            let hm_slice = &mut h_mixes[bi * LATENT_DIM..(bi + 1) * LATENT_DIM];
            for r in 0..LATENT_DIM {
                let mut acc = 0.0_f32;
                let row = &m_dyn_slice[r * LATENT_DIM..(r + 1) * LATENT_DIM];
                for c in 0..LATENT_DIM {
                    acc += row[c] * h_slice[c];
                }
                hm_slice[r] = acc;
            }

            let y = self.decode(hm_slice);

            let act_len = active_lens
                .get(bi)
                .copied()
                .unwrap_or(self.dim)
                .clamp(1, self.dim);
            let inv_act = 1.0_f32 / act_len as f32;
            let eps_rms = 1e-12_f32;

            let mut sum_x2 = 0.0_f32;
            let mut sum_y2 = 0.0_f32;
            for i in 0..act_len {
                sum_x2 += x[i] * x[i];
                sum_y2 += y[i] * y[i];
            }
            let rms_x = (sum_x2 * inv_act + eps_rms).sqrt();
            let rms_y = (sum_y2 * inv_act + eps_rms).sqrt();
            let rms_diff = rms_y - rms_x;
            let d_rms_coeff = if lambda_rms > 0.0 {
                (2.0 * lambda_rms * rms_diff) * inv_act / rms_y
            } else {
                0.0
            };

            let d_hm_slice = &mut d_h_mixes[bi * LATENT_DIM..(bi + 1) * LATENT_DIM];
            for i in 0..self.dim {
                let err = y[i] - x[i];
                mse += (err * err) as f64;
                let mut gy = (2.0 / self.dim as f32) * err;
                if i < act_len && d_rms_coeff != 0.0 {
                    gy += d_rms_coeff * y[i];
                }
                g_bd[i] += gy;
                let row = &self.w_dec[i * LATENT_DIM..(i + 1) * LATENT_DIM];
                for j in 0..LATENT_DIM {
                    g_wd[i * LATENT_DIM + j] += gy * hm_slice[j];
                    d_hm_slice[j] += gy * row[j];
                }
            }

            let mut sample_h2 = 0.0_f64;
            for j in 0..LATENT_DIM {
                sample_h2 += (h_slice[j] * h_slice[j]) as f64;
            }
            h2_sum += sample_h2 * inv_k as f64;
        }

        let mut d_hs = vec![0.0_f32; b_len * LATENT_DIM];
        let mut d_m_dyns = vec![0.0_f32; b_len * MIX_LEN];

        for bi in 0..b_len {
            let m_dyn = &m_dyns[bi * MIX_LEN..(bi + 1) * MIX_LEN];
            let h = &hs[bi * LATENT_DIM..(bi + 1) * LATENT_DIM];
            let hm = &h_mixes[bi * LATENT_DIM..(bi + 1) * LATENT_DIM];
            let d_hm_slice = &d_h_mixes[bi * LATENT_DIM..(bi + 1) * LATENT_DIM];
            let d_h_slice = &mut d_hs[bi * LATENT_DIM..(bi + 1) * LATENT_DIM];
            let d_m_slice = &mut d_m_dyns[bi * MIX_LEN..(bi + 1) * MIX_LEN];

            for r in 0..LATENT_DIM {
                let d_hm = d_hm_slice[r] + (2.0 * lambda_h2 * inv_k) * hm[r];
                let row = &m_dyn[r * LATENT_DIM..(r + 1) * LATENT_DIM];
                for c in 0..LATENT_DIM {
                    let idx = r * LATENT_DIM + c;
                    d_m_slice[idx] += d_hm * h[c];
                    d_h_slice[c] += d_hm * row[c];
                }
            }
        }

        let mut pull_sum = 0.0_f64;
        let mut pair_count = 0usize;
        if lambda_overlap > 0.0 && b_len > 1 {
            for a in 0..b_len {
                for b in (a + 1)..b_len {
                    let mut dist2_mean = 0.0_f32;
                    for j in 0..LATENT_DIM {
                        let diff = h_mixes[a * LATENT_DIM + j] - h_mixes[b * LATENT_DIM + j];
                        dist2_mean += diff * diff;
                    }
                    dist2_mean *= inv_k;
                    pull_sum += dist2_mean as f64;
                    pair_count += 1;
                }
            }

            let pair_inv = 1.0 / pair_count as f32;
            let grad_scale = lambda_overlap * pair_inv * 4.0 * inv_k;
            for a in 0..b_len {
                for b in (a + 1)..b_len {
                    for j in 0..LATENT_DIM {
                        let diff = h_mixes[a * LATENT_DIM + j] - h_mixes[b * LATENT_DIM + j];
                        let grad = grad_scale * diff;
                        let row_a = &m_dyns[a * MIX_LEN + j * LATENT_DIM..a * MIX_LEN + (j + 1) * LATENT_DIM];
                        let row_b = &m_dyns[b * MIX_LEN + j * LATENT_DIM..b * MIX_LEN + (j + 1) * LATENT_DIM];
                        for c in 0..LATENT_DIM {
                            let idx_a = a * MIX_LEN + j * LATENT_DIM + c;
                            let idx_b = b * MIX_LEN + j * LATENT_DIM + c;
                            d_m_dyns[idx_a] += grad * hs[a * LATENT_DIM + c];
                            d_m_dyns[idx_b] -= grad * hs[b * LATENT_DIM + c];
                            d_hs[a * LATENT_DIM + c] += grad * row_a[c];
                            d_hs[b * LATENT_DIM + c] -= grad * row_b[c];
                        }
                    }
                }
            }
        }

        for bi in 0..b_len {
            let h = &hs[bi * LATENT_DIM..(bi + 1) * LATENT_DIM];
            let hyper_th = &hyper_ths[bi * MIX_LEN..(bi + 1) * MIX_LEN];
            let d_m = &d_m_dyns[bi * MIX_LEN..(bi + 1) * MIX_LEN];
            let d_h_slice = &mut d_hs[bi * LATENT_DIM..(bi + 1) * LATENT_DIM];
            for k in 0..MIX_LEN {
                let dm = d_m[k];
                g_mix[k] += dm;
                let d_pre = dm * HYPER_MIX_SCALE * (1.0 - hyper_th[k] * hyper_th[k]);
                g_bhyper[k] += d_pre;
                let w_row = &self.w_hyper[k * LATENT_DIM..(k + 1) * LATENT_DIM];
                for j in 0..LATENT_DIM {
                    g_whyper[k * LATENT_DIM + j] += d_pre * h[j];
                    d_h_slice[j] += d_pre * w_row[j];
                }
            }
        }

        for (bi, &x) in batch.iter().enumerate() {
            let z = &zs[bi * LATENT_DIM..(bi + 1) * LATENT_DIM];
            let d_h_slice = &d_hs[bi * LATENT_DIM..(bi + 1) * LATENT_DIM];
            for j in 0..LATENT_DIM {
                let th = z[j].tanh();
                let gz_recon = d_h_slice[j] * (1.0 - th * th);
                let gz_z2 = (2.0 * lambda_z2 * inv_k) * z[j];
                let gz = gz_recon + gz_z2;

                g_be[j] += gz;
                let dst_row = &mut g_we[j * self.dim..(j + 1) * self.dim];
                for i in 0..self.dim {
                    dst_row[i] += gz * x[i];
                }
            }
        }

        if lambda_mix > 0.0 {
            for r in 0..LATENT_DIM {
                for c in 0..LATENT_DIM {
                    let target = if r == c { 1.0 } else { 0.0 };
                    let idx = r * LATENT_DIM + c;
                    g_mix[idx] += 2.0 * lambda_mix * (self.m_mix[idx] - target) * n;
                }
            }
        }

        if HYPER_L2_REG > 0.0 {
            for v in g_whyper.iter_mut().zip(self.w_hyper.iter()) {
                *v.0 += 2.0 * HYPER_L2_REG * (*v.1) * n;
            }
            for v in g_bhyper.iter_mut().zip(self.b_hyper.iter()) {
                *v.0 += 2.0 * HYPER_L2_REG * (*v.1) * n;
            }
        }

        let inv = 1.0 / n;
        for g in [
            &mut g_we,
            &mut g_be,
            &mut g_mix,
            &mut g_whyper,
            &mut g_bhyper,
            &mut g_wd,
            &mut g_bd,
        ] {
            for v in g.iter_mut() {
                *v *= inv;
            }
        }

        let lr_hyper = lr_mix * 0.5;
        self.opt_we.step(&mut self.w_enc, &g_we, lr_enc);
        self.opt_be.step(&mut self.b_enc, &g_be, lr_enc);
        self.opt_mix.step(&mut self.m_mix, &g_mix, lr_mix);
        self.opt_whyper.step(&mut self.w_hyper, &g_whyper, lr_hyper);
        self.opt_bhyper.step(&mut self.b_hyper, &g_bhyper, lr_hyper);
        self.opt_wd.step(&mut self.w_dec, &g_wd, lr_dec);
        self.opt_bd.step(&mut self.b_dec, &g_bd, lr_dec);

        let mse_out = (mse / (b_len * self.dim) as f64) as f32;
        let h2_out = (h2_sum / b_len as f64) as f32;
        let pull_out = if pair_count > 0 {
            (pull_sum / pair_count as f64) as f32
        } else {
            0.0
        };
        (mse_out, h2_out, pull_out, max_abs_z)
    }
}

fn compute_rms(samples: &[f32], len: usize) -> f32 {
    let n = len.min(samples.len()).max(1);
    let sum2: f64 = samples[..n].iter().map(|&v| (v as f64) * (v as f64)).sum();
    (sum2 / n as f64).sqrt() as f32
}

fn mix_latent_with_matrix(h: &[f32], m_mix: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; LATENT_DIM];
    for r in 0..LATENT_DIM {
        let mut acc = 0.0_f32;
        let row = &m_mix[r * LATENT_DIM..(r + 1) * LATENT_DIM];
        for c in 0..LATENT_DIM {
            acc += row[c] * h[c];
        }
        out[r] = acc;
    }
    out
}

fn matrix_stats(m: &[f32]) -> (f32, f32, f32) {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut norm2 = 0.0_f64;
    for &v in m {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
        norm2 += (v * v) as f64;
    }
    (min_v, max_v, norm2.sqrt() as f32)
}

fn limit_peak_if_needed(samples: &mut [f32], max_peak: f32) -> (f32, f32) {
    let peak = samples.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
    if max_peak > 0.0 && peak > max_peak {
        let gain = max_peak / peak;
        for s in samples.iter_mut() {
            *s *= gain;
        }
        (peak, gain)
    } else {
        (peak, 1.0)
    }
}

fn randomize_mix_matrix(
    base: &[f32],
    rng: &mut u64,
    jitter_amount: f32,
    blend_identity: f32,
) -> Vec<f32> {
    let mut m = vec![0.0_f32; MIX_LEN];
    let b = blend_identity.clamp(0.0_f32, 1.0_f32);
    for r in 0..LATENT_DIM {
        for c in 0..LATENT_DIM {
            let idx = r * LATENT_DIM + c;
            let eye = if r == c { 1.0 } else { 0.0 };
            let anchored = (1.0 - b) * base[idx] + b * eye;
            let delta = splitmix64_f32(rng) * jitter_amount;
            m[idx] = (anchored + delta).clamp(-1.5, 1.5);
        }
    }
    m
}

#[derive(Clone, Copy)]
struct SliceSpec {
    start_sample: usize,
    len_samples: usize,
}

fn parse_f64_pair(slice_str: &str) -> Option<(f64, f64)> {
    let start_bracket = slice_str.find('[')?;
    let end_bracket = slice_str[start_bracket + 1..].find(']')? + start_bracket + 1;
    let inner = &slice_str[start_bracket + 1..end_bracket];
    let mut parts = inner.split(',');
    let start_sec = parts.next()?.trim().parse::<f64>().ok()?;
    let end_sec = parts.next()?.trim().parse::<f64>().ok()?;
    Some((start_sec, end_sec))
}

fn load_slices_json(path: &Path, sample_rate: usize) -> io::Result<Vec<(String, SliceSpec)>> {
    let raw = std::fs::read_to_string(path)?;
    let mut entries: Vec<(String, SliceSpec)> = Vec::new();
    let mut rest = raw.as_str();

    while let Some(q1) = rest.find('"') {
        let after_q1 = &rest[q1 + 1..];
        let Some(q2) = after_q1.find('"') else {
            break;
        };
        let key = after_q1[..q2].to_string();
        let after_key = &after_q1[q2 + 1..];

        let Some(colon) = after_key.find(':') else {
            break;
        };
        let after_colon = after_key[colon + 1..].trim_start();

        if after_colon.starts_with('[') {
            if let Some(end_rel) = after_colon.find(']') {
                let pair_str = &after_colon[..=end_rel];
                if let Some((start_sec, end_sec)) = parse_f64_pair(pair_str) {
                    let start_sample = (start_sec.max(0.0) * sample_rate as f64).round() as usize;
                    let dur_sec = (end_sec - start_sec).max(0.0);
                    let len_samples = ((dur_sec * sample_rate as f64).round() as usize).max(1);
                    entries.push((
                        key,
                        SliceSpec {
                            start_sample,
                            len_samples,
                        },
                    ));
                }
                rest = &after_colon[end_rel + 1..];
                continue;
            }
        }
        rest = after_colon;
    }

    if entries.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "No valid [start, end] slices found in slices.json",
        ));
    }

    entries.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(entries)
}

struct BmpCanvas {
    width: usize,
    height: usize,
    pixels: Vec<(u8, u8, u8)>,
}

impl BmpCanvas {
    fn new(width: usize, height: usize, bg: (u8, u8, u8)) -> Self {
        Self {
            width,
            height,
            pixels: vec![bg; width * height],
        }
    }

    fn set_pixel(&mut self, x: i32, y: i32, color: (u8, u8, u8)) {
        if x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height {
            self.pixels[y as usize * self.width + x as usize] = color;
        }
    }

    fn draw_line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, color: (u8, u8, u8)) {
        let mut x0 = x0;
        let mut y0 = y0;
        let dx = (x1 - x0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let dy = -(y1 - y0).abs();
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        loop {
            self.set_pixel(x0, y0, color);
            if x0 == x1 && y0 == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x0 += sx;
            }
            if e2 <= dx {
                err += dx;
                y0 += sy;
            }
        }
    }

    fn draw_disc(&mut self, cx: i32, cy: i32, r: i32, color: (u8, u8, u8)) {
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r * r {
                    self.set_pixel(cx + dx, cy + dy, color);
                }
            }
        }
    }

    fn save(&self, path: &Path) -> io::Result<()> {
        let row_stride = self.width * 3;
        let pad = (4 - (row_stride % 4)) % 4;
        let data_size = ((row_stride + pad) * self.height) as u32;
        let file_size = 54 + data_size;

        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(b"BM")?;
        w.write_all(&file_size.to_le_bytes())?;
        w.write_all(&0u32.to_le_bytes())?;
        w.write_all(&54u32.to_le_bytes())?;

        w.write_all(&40u32.to_le_bytes())?;
        w.write_all(&(self.width as i32).to_le_bytes())?;
        w.write_all(&(self.height as i32).to_le_bytes())?;
        w.write_all(&1u16.to_le_bytes())?;
        w.write_all(&24u16.to_le_bytes())?;
        w.write_all(&0u32.to_le_bytes())?;
        w.write_all(&data_size.to_le_bytes())?;
        w.write_all(&2835u32.to_le_bytes())?;
        w.write_all(&2835u32.to_le_bytes())?;
        w.write_all(&0u32.to_le_bytes())?;
        w.write_all(&0u32.to_le_bytes())?;

        let pad_bytes = [0u8; 3];
        for y in (0..self.height).rev() {
            for x in 0..self.width {
                let (r, g, b) = self.pixels[y * self.width + x];
                w.write_all(&[b, g, r])?;
            }
            if pad > 0 {
                w.write_all(&pad_bytes[..pad])?;
            }
        }
        w.flush()
    }
}

fn project_3d(p: [f32; 3], width: usize, height: usize) -> (i32, i32, f32) {
    let yaw = 0.65_f32;
    let pitch = -0.38_f32;
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();

    let x1 = p[0] * cy - p[2] * sy;
    let z1 = p[0] * sy + p[2] * cy;
    let y2 = p[1] * cp - z1 * sp;
    let z2 = p[1] * sp + z1 * cp;

    let cam_dist = 9.0_f32;
    let scale = 220.0_f32;
    let persp = cam_dist / (cam_dist - z2).max(2.5);
    let sx = (width as f32 * 0.5) + x1 * scale * persp;
    let sy_px = (height as f32 * 0.5) - y2 * scale * persp;
    (sx.round() as i32, sy_px.round() as i32, z2)
}

fn shade_color(base: (u8, u8, u8), depth_t: f32, win_t: f32) -> (u8, u8, u8) {
    let shade = (0.45 + 0.55 * depth_t.clamp(0.0, 1.0)) * (0.6 + 0.4 * win_t.clamp(0.0, 1.0));
    (
        (base.0 as f32 * shade).clamp(0.0, 255.0).round() as u8,
        (base.1 as f32 * shade).clamp(0.0, 255.0).round() as u8,
        (base.2 as f32 * shade).clamp(0.0, 255.0).round() as u8,
    )
}

fn save_latent_3d_points_bmp(path: &Path, latents: &[Vec<f32>]) -> io::Result<()> {
    let width = 1024usize;
    let height = 768usize;
    let mut canvas = BmpCanvas::new(width, height, (14, 17, 24));

    let num_windows = LATENT_DIM.saturating_sub(2);

    let corners = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];
    for (a, b) in edges {
        let (x0, y0, _) = project_3d(corners[a], width, height);
        let (x1, y1, _) = project_3d(corners[b], width, height);
        canvas.draw_line(x0, y0, x1, y1, (34, 41, 54));
    }

    let slice_bases = [
        (255, 85, 85),
        (85, 235, 130),
        (95, 180, 255),
    ];

    let mut points: Vec<(f32, i32, i32, i32, (u8, u8, u8), (u8, u8, u8))> = Vec::new();
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;

    for (slice_idx, h) in latents.iter().enumerate() {
        let base = slice_bases[slice_idx % slice_bases.len()];
        for off in 0..num_windows {
            let p = [
                h.get(off).copied().unwrap_or(0.0),
                h.get(off + 1).copied().unwrap_or(0.0),
                h.get(off + 2).copied().unwrap_or(0.0),
            ];
            let (sx, sy, z_depth) = project_3d(p, width, height);
            z_min = z_min.min(z_depth);
            z_max = z_max.max(z_depth);

            let radius = if off == 0 { 9 } else { 5 + (off % 3) as i32 };
            let ring = if off == 0 {
                (255, 230, 120)
            } else {
                (220, 228, 240)
            };
            points.push((z_depth, sx, sy, radius, base, ring));
        }
    }

    points.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let z_span = (z_max - z_min).max(1e-4);

    for (idx, (z_depth, sx, sy, radius, base, ring)) in points.into_iter().enumerate() {
        let depth_t = (z_depth - z_min) / z_span;
        let win_t = (idx % num_windows) as f32 / num_windows.max(1) as f32;
        let fill = shade_color(base, depth_t, win_t);
        canvas.draw_disc(sx, sy, radius + 1, ring);
        canvas.draw_disc(sx, sy, radius, fill);
    }

    canvas.save(path)
}

fn load_wav_pcm16(path: &Path) -> io::Result<Vec<f32>> {
    let mut b = Vec::new();
    File::open(path)?.read_to_end(&mut b)?;
    let mut pos = 12;
    while pos + 8 <= b.len() {
        let size = u32::from_le_bytes([b[pos + 4], b[pos + 5], b[pos + 6], b[pos + 7]]) as usize;
        if &b[pos..pos + 4] == b"data" {
            let chunk = &b[pos + 8..(pos + 8 + size).min(b.len())];
            return Ok(chunk
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                .collect());
        }
        pos += 8 + size + (size % 2);
    }
    Err(io::Error::new(io::ErrorKind::InvalidData, "Missing data chunk"))
}

fn encode_wav_pcm16_bytes(sr: u32, samples: &[f32]) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let mut buf = Vec::with_capacity(44 + samples.len() * 2);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&sr.to_le_bytes());
    buf.extend_from_slice(&(sr * 2).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf
}

fn save_wav_pcm16(path: &Path, sr: u32, samples: &[f32]) -> io::Result<()> {
    let bytes = encode_wav_pcm16_bytes(sr, samples);
    let mut w = BufWriter::new(File::create(path)?);
    w.write_all(&bytes)?;
    w.flush()
}

fn export_random_latent_wavs(
    ae: &DenseAE,
    latents: &[Vec<f32>],
    count: usize,
    mix_rand_scale: f32,
    mix_blend_eye: f32,
) -> io::Result<()> {
    let mut rng = BEST_SEED ^ 0xA5A3_564E_243F_6A88;
    for k in 0..count {
        let mut h = vec![0.0_f32; LATENT_DIM];

        if !latents.is_empty() {
            let n = latents.len() as f32;
            let mut mean = vec![0.0_f32; LATENT_DIM];
            let mut min_v = vec![f32::INFINITY; LATENT_DIM];
            let mut max_v = vec![f32::NEG_INFINITY; LATENT_DIM];

            for sl in latents {
                for j in 0..LATENT_DIM {
                    let v = sl[j];
                    mean[j] += v / n;
                    min_v[j] = min_v[j].min(v);
                    max_v[j] = max_v[j].max(v);
                }
            }

            let mut std = vec![0.0_f32; LATENT_DIM];
            for sl in latents {
                for j in 0..LATENT_DIM {
                    let d = sl[j] - mean[j];
                    std[j] += d * d / n;
                }
            }
            for j in 0..LATENT_DIM {
                std[j] = std[j].sqrt().max(0.03);
            }

            let mut weights = vec![0.0_f32; latents.len()];
            let mut w_sum = 0.0_f32;
            for w in weights.iter_mut() {
                let u = splitmix64_u01(&mut rng).max(1e-4);
                *w = u;
                w_sum += u;
            }
            for w in weights.iter_mut() {
                *w /= w_sum;
            }

            for j in 0..LATENT_DIM {
                let mut mix = 0.0_f32;
                for (si, sl) in latents.iter().enumerate() {
                    mix += weights[si] * sl[j];
                }
                let r = splitmix64_f32(&mut rng);
                let span = ((max_v[j] - min_v[j]) * 0.5).max(std[j]);
                let jitter = r * span * 0.65;
                h[j] = (mix + jitter).clamp(-1.0, 1.0);
            }
        } else {
            for j in 0..LATENT_DIM {
                h[j] = splitmix64_f32(&mut rng) * 0.15;
            }
        }

        let frac = (k as f32 + 1.0) / (count.max(1) as f32);
        let m_base_rand = randomize_mix_matrix(&ae.m_mix, &mut rng, mix_rand_scale * frac, mix_blend_eye);
        let m_dyn = ae.compute_hyper_mix_from_base(&h, &m_base_rand).0;
        let (m_min, m_max, m_norm) = matrix_stats(&m_dyn);
        let audio = ae.decode_with_mix(&h, &m_dyn);
        let filename = format!("latent_rand_{}.wav", k);
        save_wav_pcm16(Path::new(&filename), SAMPLE_RATE as u32, &audio)?;
        println!(
            "Wrote: {} | h[0..4] = [{:+.3}, {:+.3}, {:+.3}, {:+.3}] | mix=[{:+.2}, {:+.2}] norm={:.2}",
            filename, h[0], h[1], h[2], h[3], m_min, m_max, m_norm
        );
    }
    Ok(())
}

#[inline]
fn exp_anneal(start_val: f32, min_ratio: f32, progress: f32) -> f32 {
    let p = progress.clamp(0.0, 1.0);
    let min_val = start_val * min_ratio;
    if start_val <= 0.0 {
        return 0.0;
    }
    start_val * (min_val / start_val).powf(p)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn fmt_f32_vec(v: &[f32]) -> String {
    let mut s = String::from("[");
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        if x.is_finite() {
            s.push_str(&format!("{:.6}", x));
        } else {
            s.push_str("0.0");
        }
    }
    s.push(']');
    s
}

fn fmt_matrix_latent(m: &[f32]) -> String {
    let mut s = String::from("[");
    for r in 0..LATENT_DIM {
        if r > 0 {
            s.push(',');
        }
        let start = r * LATENT_DIM;
        let end = (start + LATENT_DIM).min(m.len());
        s.push_str(&fmt_f32_vec(&m[start..end]));
    }
    s.push(']');
    s
}

fn parse_f32_array_at(bytes: &[u8], mut pos: usize) -> Option<(Vec<f32>, usize)> {
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    if pos >= bytes.len() || bytes[pos] != b'[' {
        return None;
    }
    pos += 1;
    let mut vals = Vec::new();
    let mut token = String::new();

    while pos < bytes.len() {
        let b = bytes[pos];
        if b == b']' {
            let t = token.trim();
            if !t.is_empty() {
                vals.push(t.parse::<f32>().ok()?);
            }
            return Some((vals, pos + 1));
        } else if b == b',' {
            let t = token.trim();
            if !t.is_empty() {
                vals.push(t.parse::<f32>().ok()?);
            }
            token.clear();
        } else if b == b'[' {
            token.push(' ');
        } else {
            token.push(b as char);
        }
        pos += 1;
    }
    None
}

fn find_key_array(body: &str, key: &str) -> Option<Vec<f32>> {
    let needle = format!("\"{}\"", key);
    let mut search_from = 0usize;
    while let Some(idx) = body[search_from..].find(&needle) {
        let abs_idx = search_from + idx + needle.len();
        let rest = &body[abs_idx..];
        if let Some(colon_rel) = rest.find(':') {
            let after_colon = abs_idx + colon_rel + 1;
            let bytes = body.as_bytes();
            let mut p = after_colon;
            while p < bytes.len() && bytes[p].is_ascii_whitespace() {
                p += 1;
            }
            if p < bytes.len() && bytes[p] == b'[' {
                if let Some((vals, _)) = parse_f32_array_at(bytes, p) {
                    return Some(vals);
                }
            }
        }
        search_from = abs_idx;
    }
    None
}

fn find_bool_key(body: &str, key: &str) -> Option<bool> {
    let needle = format!("\"{}\"", key);
    let idx = body.find(&needle)?;
    let rest = &body[idx + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if after.starts_with("true") {
        Some(true)
    } else if after.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn find_usize_key(body: &str, key: &str) -> Option<usize> {
    let needle = format!("\"{}\"", key);
    let idx = body.find(&needle)?;
    let rest = &body[idx + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let num_str: String = after
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    num_str.parse::<usize>().ok()
}

fn find_f32_key(body: &str, key: &str) -> Option<f32> {
    let needle = format!("\"{}\"", key);
    let idx = body.find(&needle)?;
    let rest = &body[idx + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let num_str: String = after
        .chars()
        .take_while(|c| {
            c.is_ascii_digit() || *c == '.' || *c == '-' || *c == '+' || *c == 'e' || *c == 'E'
        })
        .collect();
    num_str.parse::<f32>().ok()
}

#[derive(Clone, Copy)]
enum NormalizeOption {
    Off,
    Peak(f32),
}

fn parse_normalize_option(body: &str) -> NormalizeOption {
    if let Some(b) = find_bool_key(body, "normalize") {
        return if b {
            NormalizeOption::Peak(PERM_TARGET_PEAK)
        } else {
            NormalizeOption::Off
        };
    }
    if let Some(v) = find_f32_key(body, "normalize") {
        if v.is_finite() && v > 0.0 {
            return NormalizeOption::Peak(v.clamp(1e-4, 1.0));
        }
    }
    NormalizeOption::Off
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MorphCurve {
    Linear,
    Smoothstep,
    Bezier,
}

fn parse_morph_curve(body: &str) -> MorphCurve {
    for key in ["morph_curve", "curve", "walk_curve"] {
        let needle = format!("\"{}\"", key);
        if let Some(idx) = body.find(&needle) {
            let rest = &body[idx + needle.len()..];
            if let Some(colon) = rest.find(':') {
                let after = rest[colon + 1..].trim_start();
                if let Some(q1) = after.find('"') {
                    let inner = &after[q1 + 1..];
                    if let Some(q2) = inner.find('"') {
                        let val = &inner[..q2];
                        if val.eq_ignore_ascii_case("smoothstep") {
                            return MorphCurve::Smoothstep;
                        }
                        if val.eq_ignore_ascii_case("bezier")
                            || val.eq_ignore_ascii_case("arc")
                            || val.eq_ignore_ascii_case("curve")
                        {
                            return MorphCurve::Bezier;
                        }
                    }
                }
            }
        }
    }
    MorphCurve::Linear
}

#[inline]
fn apply_morph_curve(t: f32, curve: MorphCurve) -> f32 {
    let t = t.clamp(0.0, 1.0);
    match curve {
        MorphCurve::Linear => t,
        MorphCurve::Smoothstep => t * t * (3.0 - 2.0 * t),
        MorphCurve::Bezier => t,
    }
}

fn segment_seed(seg_idx: usize, a: &[f32], b: &[f32]) -> u64 {
    let mut seed = BEST_SEED ^ ((seg_idx as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
        let qa = (va * 1024.0).round() as i64 as u64;
        let qb = (vb * 1024.0).round() as i64 as u64;
        seed ^= qa
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left((i % 31) as u32);
        seed ^= qb
            .wrapping_mul(0xBF58_476D_1CE4_E5B9)
            .rotate_right((i % 29) as u32);
        seed = splitmix64_next(&mut seed);
    }
    seed
}

fn bezier_curve_vec(seg_idx: usize, a: &[f32], b: &[f32], t: f32) -> Vec<f32> {
    let t = t.clamp(0.0, 1.0);
    let n = a.len().max(b.len());
    let mut rng = segment_seed(seg_idx, a, b);

    // Zufälliger Kontrollpunkt im Latent-Raum (links/rechts/oben/unten in beliebigen Achsen)
    let mut ctrl = vec![0.0_f32; n];
    let mut dot_d = 0.0_f32;
    let mut norm2_d = 0.0_f32;
    let mut delta = vec![0.0_f32; n];

    for i in 0..n {
        let va = a.get(i).copied().unwrap_or(0.0);
        let vb = b.get(i).copied().unwrap_or(0.0);
        let d = vb - va;
        delta[i] = d;
        norm2_d += d * d;

        let mid = 0.5 * (va + vb);
        let rnd = splitmix64_f32(&mut rng);
        let c = (mid + rnd * BEZIER_ARC_SCALE).clamp(-1.0, 1.0);
        ctrl[i] = c;
        dot_d += (c - mid) * d;
    }

    // Komponente parallel zur Strecke abziehen, damit der Bogen wirklich seitlich durch den Raum fährt
    let inv_norm2 = if norm2_d > 1e-6 { dot_d / norm2_d } else { 0.0 };
    let mut out = vec![0.0_f32; n];
    let u = 1.0 - t;
    let w_a = u * u;
    let w_c = 2.0 * u * t;
    let w_b = t * t;

    for i in 0..n {
        let va = a.get(i).copied().unwrap_or(0.0);
        let vb = b.get(i).copied().unwrap_or(0.0);
        let mid = 0.5 * (va + vb);
        let ortho = (ctrl[i] - mid) - inv_norm2 * delta[i];
        let c_ortho = (mid + ortho).clamp(-1.0, 1.0);
        out[i] = (w_a * va + w_c * c_ortho + w_b * vb).clamp(-1.0, 1.0);
    }
    out
}

struct GenerateStep {
    latent: Vec<f32>,
    m_mix: Option<Vec<f32>>,
    duration_sec: Option<f32>,
    at_sec: Option<f32>,
}

struct GenerateRequest {
    steps: Vec<GenerateStep>,
    fade_sec: Option<f32>,
    chunk_samples: usize,
    xfade_samples: usize,
    walk_slices: usize,
    morph_curve: MorphCurve,
    normalize: NormalizeOption,
}

fn parse_steps_array(body: &str, key: &str, default_mix: &[f32]) -> Result<Vec<GenerateStep>, String> {
    let mut steps = Vec::new();
    let needle = format!("\"{}\"", key);
    let Some(steps_idx) = body.find(&needle) else {
        return Ok(steps);
    };
    let after_key = &body[steps_idx + needle.len()..];
    let Some(colon_rel) = after_key.find(':') else {
        return Ok(steps);
    };
    let bytes = body.as_bytes();
    let mut p = steps_idx + needle.len() + colon_rel + 1;
    while p < bytes.len() && bytes[p] != b'[' {
        p += 1;
    }
    if p < bytes.len() && bytes[p] == b'[' {
        let mut depth = 0usize;
        let mut obj_start: Option<usize> = None;
        let mut i = p;
        while i < bytes.len() {
            match bytes[i] {
                b'[' => depth += 1,
                b']' => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                b'{' => {
                    if depth == 1 && obj_start.is_none() {
                        obj_start = Some(i);
                    }
                }
                b'}' => {
                    if depth == 1 {
                        if let Some(s) = obj_start.take() {
                            let obj_str = &body[s..=i];
                            let latent = find_key_array(obj_str, "latent")
                                .ok_or_else(|| "Step is missing 'latent'".to_string())?;
                            if latent.len() != LATENT_DIM {
                                return Err(format!(
                                    "latent must have length {}, got {}",
                                    LATENT_DIM,
                                    latent.len()
                                ));
                            }
                            let m_mix = find_key_array(obj_str, "m_mix").map(|m| {
                                if m.len() == MIX_LEN {
                                    m
                                } else {
                                    default_mix.to_vec()
                                }
                            });
                            let step_dur = find_f32_key(obj_str, "duration_sec")
                                .or_else(|| find_f32_key(obj_str, "weight"))
                                .filter(|v| v.is_finite() && *v > 0.0);
                            let at_sec = find_f32_key(obj_str, "at_sec")
                                .or_else(|| find_f32_key(obj_str, "t_sec"))
                                .filter(|v| v.is_finite() && *v >= 0.0);
                            steps.push(GenerateStep {
                                latent,
                                m_mix,
                                duration_sec: step_dur,
                                at_sec,
                            });
                        }
                    }
                }
                _ => {}
            }
            i += 1;
        }
    }
    Ok(steps)
}

fn parse_generate_request(body: &str, default_mix: &[f32]) -> Result<GenerateRequest, String> {
    let chunk_samples = find_usize_key(body, "chunk_samples")
        .unwrap_or(WALK_CHUNK_SAMPLES)
        .clamp(64, SAMPLE_RATE * 10);
    let xfade_samples = find_usize_key(body, "xfade_samples").unwrap_or(WALK_XFADE_SAMPLES);
    let fade_sec = find_f32_key(body, "fade_sec")
        .or_else(|| find_f32_key(body, "morph_fade_sec"))
        .filter(|v| v.is_finite() && *v >= 0.0);
    let walk_slices = find_usize_key(body, "walk_slices")
        .or_else(|| find_usize_key(body, "slices_count"))
        .unwrap_or(1)
        .clamp(1, 64);
    let morph_curve = parse_morph_curve(body);
    let normalize = parse_normalize_option(body);

    let mut steps = parse_steps_array(body, "chunk_walk", default_mix)?;
    if steps.is_empty() {
        steps = parse_steps_array(body, "steps", default_mix)?;
    }

    if steps.is_empty() {
        let latent = find_key_array(body, "latent")
            .ok_or_else(|| "No valid 'chunk_walk', 'steps', or 'latent' found in JSON".to_string())?;
        if latent.len() != LATENT_DIM {
            return Err(format!(
                "latent must have length {}, got {}",
                LATENT_DIM,
                latent.len()
            ));
        }
        let m_mix = find_key_array(body, "m_mix").map(|m| {
            if m.len() == MIX_LEN {
                m
            } else {
                default_mix.to_vec()
            }
        });
        steps.push(GenerateStep {
            latent,
            m_mix,
            duration_sec: None,
            at_sec: Some(0.0),
        });
    }

    Ok(GenerateRequest {
        steps,
        fade_sec,
        chunk_samples,
        xfade_samples,
        walk_slices,
        morph_curve,
        normalize,
    })
}

fn lerp_vec(a: &[f32], b: &[f32], t: f32) -> Vec<f32> {
    let n = a.len().max(b.len());
    let mut out = vec![0.0_f32; n];
    for i in 0..n {
        let va = a.get(i).copied().unwrap_or(0.0);
        let vb = b.get(i).copied().unwrap_or(0.0);
        out[i] = (1.0 - t) * va + t * vb;
    }
    out
}

fn step_timeline_positions(steps: &[GenerateStep], total_target: usize) -> Vec<usize> {
    if steps.len() <= 1 || total_target <= 1 {
        return vec![0; steps.len().max(1)];
    }

    let max_idx = (total_target - 1) as f32;
    let has_at = steps.iter().any(|s| s.at_sec.is_some());

    if has_at {
        let mut last_t = 0.0_f32;
        let times: Vec<f32> = steps
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let t = s.at_sec.unwrap_or_else(|| {
                    if i == 0 {
                        0.0
                    } else {
                        last_t + s.duration_sec.unwrap_or(1.0)
                    }
                });
                last_t = t.max(last_t);
                last_t
            })
            .collect();
        let max_t = times.last().copied().unwrap_or(0.0);
        if max_t > 1e-6 {
            return times
                .into_iter()
                .map(|t| ((t / max_t) * max_idx).round() as usize)
                .collect();
        }
    }

    let weights: Vec<f32> = steps
        .iter()
        .take(steps.len() - 1)
        .map(|s| s.duration_sec.unwrap_or(1.0).max(1e-4))
        .collect();
    let w_sum: f32 = weights.iter().sum::<f32>().max(1e-4);

    let mut pos_list = Vec::with_capacity(steps.len());
    let mut acc = 0.0_f32;
    pos_list.push(0);
    for w in weights {
        acc += w / w_sum;
        pos_list.push((acc * max_idx).round() as usize);
    }
    pos_list
}

fn sample_step_lerp(
    ae: &DenseAE,
    steps: &[GenerateStep],
    step_pos: &[usize],
    sample_idx: usize,
    curve: MorphCurve,
) -> (Vec<f32>, Vec<f32>) {
    if steps.len() <= 1 {
        let s = &steps[0];
        return (
            s.latent.clone(),
            s.m_mix.clone().unwrap_or_else(|| ae.m_mix.clone()),
        );
    }

    let mut seg_idx = 0usize;
    for i in 0..steps.len() - 1 {
        if sample_idx >= step_pos[i] {
            seg_idx = i;
        }
    }
    seg_idx = seg_idx.min(steps.len() - 2);

    let p0 = step_pos[seg_idx];
    let p1 = step_pos[seg_idx + 1].max(p0 + 1);
    let raw_t = (sample_idx.saturating_sub(p0)) as f32 / (p1 - p0) as f32;
    let local_t = apply_morph_curve(raw_t, curve);

    let sa = &steps[seg_idx];
    let sb = &steps[seg_idx + 1];

    let h = match curve {
        MorphCurve::Bezier => bezier_curve_vec(seg_idx, &sa.latent, &sb.latent, raw_t),
        MorphCurve::Linear | MorphCurve::Smoothstep => lerp_vec(&sa.latent, &sb.latent, local_t),
    };
    let ma = sa.m_mix.as_deref().unwrap_or(&ae.m_mix);
    let mb = sb.m_mix.as_deref().unwrap_or(&ae.m_mix);
    let m = lerp_vec(ma, mb, local_t);
    (h, m)
}

fn latent_delta(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().max(b.len()).max(1);
    let sum2: f32 = (0..n)
        .map(|i| {
            let d = a.get(i).copied().unwrap_or(0.0) - b.get(i).copied().unwrap_or(0.0);
            d * d
        })
        .sum();
    (sum2 / n as f32).sqrt()
}

fn morph_window_params(
    req: &GenerateRequest,
    slice_len: usize,
    h_prev: &[f32],
    h_cur: &[f32],
    h_next: &[f32],
) -> (usize, usize, usize) {
    let sr = SAMPLE_RATE as f32;
    let base_seg = req.chunk_samples.clamp(1024, slice_len);
    let min_seg = (slice_len / 3).max(1024).min(base_seg);
    let max_seg = slice_len;

    let speed = (0.5 * (latent_delta(h_prev, h_cur) + latent_delta(h_cur, h_next)) * 3.0)
        .clamp(0.0, 1.0);

    let seg_len = ((max_seg as f32) * (1.0 - 0.30 * speed) + (min_seg as f32) * (0.30 * speed))
        .round()
        .clamp(min_seg as f32, max_seg as f32) as usize;

    let ov = if req.xfade_samples > 0 {
        req.xfade_samples.min(seg_len / 2)
    } else if let Some(f) = req.fade_sec {
        ((f * sr).round() as usize).clamp(256, seg_len / 2)
    } else {
        ((seg_len as f32) * 0.35).round() as usize
    }
    .clamp(256, (seg_len / 2).max(256));

    let min_hop = (seg_len / 3).max(256);
    let hop = ((seg_len.saturating_sub(ov)) as f32 * (1.0 - 0.15 * speed))
        .round()
        .clamp(min_hop as f32, seg_len.saturating_sub(1).max(min_hop) as f32) as usize;

    (seg_len, ov, hop)
}

fn render_steps_wav(
    ae: &DenseAE,
    req: &GenerateRequest,
    _slice_latents: &[Vec<f32>],
    slice_rms: &[f32],
) -> (Vec<f32>, f32, f32) {
    let slice_len = ae.dim.max(1);
    let walk_slices = req.walk_slices.max(1);
    let total_target = slice_len * walk_slices;
    let step_pos = step_timeline_positions(&req.steps, total_target);

    let mut out = vec![0.0_f32; total_target + slice_len];
    let mut norm_win = vec![0.0_f32; total_target + slice_len];

    let mut pos = 0usize;
    let mut guard = 0usize;
    let max_iters = (total_target / 32).max(16) + 16;

    let mut prev_h: Option<Vec<f32>> = None;
    let mut stuck_count = 0usize;
    let mut drift_phase = 0.0_f32;

    while pos < total_target && guard < max_iters {
        guard += 1;

        let look_back = pos.saturating_sub(SAMPLE_RATE / 4);
        let look_ahead = (pos + SAMPLE_RATE / 4).min(total_target.saturating_sub(1));

        let (h_prev, _) = sample_step_lerp(ae, &req.steps, &step_pos, look_back, req.morph_curve);
        let (mut h_cur, _m_interp) = sample_step_lerp(ae, &req.steps, &step_pos, pos, req.morph_curve);
        let (h_next, _) = sample_step_lerp(ae, &req.steps, &step_pos, look_ahead, req.morph_curve);

        if let Some(ref ph) = prev_h {
            if latent_delta(ph, &h_cur) < STUCK_DELTA_EPS {
                stuck_count += 1;
            } else {
                stuck_count = 0;
            }
        }
        if stuck_count >= MAX_STUCK_CHUNKS {
            drift_phase += 0.45;
            for (j, v) in h_cur.iter_mut().enumerate() {
                let nudge = 0.06 * ((drift_phase + j as f32 * 0.7).sin());
                *v = (*v + nudge).clamp(-1.0, 1.0);
            }
        }
        prev_h = Some(h_cur.clone());

        let (seg_len, ov, hop) = morph_window_params(req, slice_len, &h_prev, &h_cur, &h_next);

        let m_base = req
            .steps
            .first()
            .and_then(|s| s.m_mix.as_deref())
            .unwrap_or(&ae.m_mix);
        let seg = ae.decode_with_hyper_base(&h_cur, m_base);
        let n = seg.len().min(seg_len).min(out.len().saturating_sub(pos));

        for i in 0..n {
            let w = if ov > 0 && i < ov {
                let x = i as f32 / ov as f32;
                (0.5 * std::f32::consts::PI * x).sin()
            } else if ov > 0 && i >= n - ov {
                let x = (n - i) as f32 / ov as f32;
                (0.5 * std::f32::consts::PI * x).sin()
            } else {
                1.0
            };
            let idx = pos + i;
            out[idx] += seg[i] * w;
            norm_win[idx] += w * w;
        }

        pos += hop.max(1);
    }

    let final_len = total_target.min(out.len());
    out.truncate(final_len);
    for i in 0..final_len {
        if norm_win[i] > 1e-4 {
            out[i] /= norm_win[i].sqrt();
        }
    }

    // 1. Einmaliger Grundabgleich auf Ziel-RMS der Slices
    let mut gain = 1.0_f32;
    let valid_rms: Vec<f32> = slice_rms
        .iter()
        .copied()
        .filter(|r| r.is_finite() && *r > 1e-8)
        .collect();
    let target_rms = if !valid_rms.is_empty() {
        Some(valid_rms.iter().sum::<f32>() / valid_rms.len() as f32)
    } else {
        None
    };

    if let (Some(t_rms), true) = (target_rms, final_len > 0) {
        let out_rms = compute_rms(&out, final_len);
        if out_rms > 1e-8 {
            let rms_gain = (t_rms / out_rms).clamp(0.5, 3.0);
            for s in out.iter_mut() {
                *s *= rms_gain;
            }
            gain *= rms_gain;
        }
    }

    // 2. Träges Level-Riding gegen "Badewannen"-Täler (Fenster ~0.5s, eng geclampt)
    if let (Some(t_rms), true) = (target_rms, final_len > SAMPLE_RATE) {
        let win = (SAMPLE_RATE / 2).max(256);
        let hop = (win / 2).max(128);
        let num_frames = (final_len + hop - 1) / hop;
        let mut frame_gains = vec![1.0_f32; num_frames];

        let floor_rms = t_rms * 0.18;
        for (fi, fg) in frame_gains.iter_mut().enumerate() {
            let start = fi * hop;
            let end = (start + win).min(final_len);
            let local_rms = compute_rms(&out[start..end], end - start);
            if local_rms > floor_rms {
                let ratio = (t_rms / local_rms).powf(0.55);
                *fg = ratio.clamp(0.80, 1.85);
            }
        }

        let mut smooth = frame_gains[0];
        for fg in frame_gains.iter_mut() {
            smooth = 0.85 * smooth + 0.15 * (*fg);
            *fg = smooth;
        }

        for i in 0..final_len {
            let fpos = i as f32 / hop as f32;
            let i0 = (fpos.floor() as usize).min(num_frames - 1);
            let i1 = (i0 + 1).min(num_frames - 1);
            let frac = fpos - i0 as f32;
            let g = (1.0 - frac) * frame_gains[i0] + frac * frame_gains[i1];
            out[i] *= g;
        }
    }

    let peak = match req.normalize {
        NormalizeOption::Peak(max_peak) => {
            let (p, lim_gain) = limit_peak_if_needed(&mut out, max_peak);
            gain *= lim_gain;
            p.min(max_peak)
        }
        NormalizeOption::Off => out.iter().fold(0.0_f32, |m, &v| m.max(v.abs())),
    };
    (out, peak, gain)
}

fn resolve_neuroloop_html_path() -> PathBuf {
    let cwd_candidate = PathBuf::from("neuroloop.html");
    if cwd_candidate.exists() {
        return cwd_candidate;
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("neuroloop.html")
}

fn write_http_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    extra_headers: &str,
    body: &[u8],
) -> io::Result<()> {
    let header = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, PUT, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nConnection: close\r\n{}\r\n",
        status,
        content_type,
        body.len(),
        extra_headers
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn handle_client(mut stream: TcpStream, state: Arc<ServerState>) {
    let mut buf = Vec::with_capacity(8192);
    let mut tmp = [0u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut content_length = 0usize;

    loop {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let end = pos + 4;
                        header_end = Some(end);
                        let head_str = String::from_utf8_lossy(&buf[..pos]);
                        for line in head_str.lines() {
                            if let Some((k, v)) = line.split_once(':') {
                                if k.trim().eq_ignore_ascii_case("content-length") {
                                    content_length = v.trim().parse::<usize>().unwrap_or(0);
                                }
                            }
                        }
                    }
                }
                if let Some(end) = header_end {
                    if buf.len() >= end + content_length {
                        break;
                    }
                }
            }
            Err(_) => return,
        }
    }

    let Some(end) = header_end else {
        return;
    };
    let head_str = String::from_utf8_lossy(&buf[..end]);
    let first_line = head_str.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_path = parts.next().unwrap_or("/");
    let path = raw_path.split('?').next().unwrap_or("/");
    let body_bytes = &buf[end..(end + content_length).min(buf.len())];

    if method == "OPTIONS" {
        let _ = write_http_response(&mut stream, "204 No Content", "text/plain", "", &[]);
        return;
    }

    match (method, path) {
        ("GET", "/") | ("GET", "/neuroloop.html") => {
            match std::fs::read(&state.neuroloop_html_path) {
                Ok(html_bytes) => {
                    let _ = write_http_response(
                        &mut stream,
                        "200 OK",
                        "text/html; charset=utf-8",
                        "Cache-Control: no-store\r\n",
                        &html_bytes,
                    );
                }
                Err(e) => {
                    let msg = format!(
                        "{{\"error\":\"unable to read neuroloop.html ({}): {}\"}}",
                        state.neuroloop_html_path.display(),
                        e
                    );
                    let _ = write_http_response(
                        &mut stream,
                        "404 Not Found",
                        "application/json; charset=utf-8",
                        "",
                        msg.as_bytes(),
                    );
                }
            }
        }
        ("GET", "/song") => {
            let disp = format!(
                "Content-Disposition: inline; filename=\"{}\"\r\n",
                Path::new(&state.wav_path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("song.wav")
            );
            let _ = write_http_response(
                &mut stream,
                "200 OK",
                "audio/wav",
                &disp,
                &state.song_wav_bytes,
            );
        }
        ("GET", "/slices") => {
            let _ = write_http_response(
                &mut stream,
                "200 OK",
                "application/json; charset=utf-8",
                "",
                state.slices_json_raw.as_bytes(),
            );
        }
        ("GET", "/latent") => {
            let mut items = Vec::with_capacity(state.slice_latents.len());
            for (i, h) in state.slice_latents.iter().enumerate() {
                let h_mixed = state.ae.mix_latent(h);
                let name = state
                    .slice_names
                    .get(i)
                    .map(String::as_str)
                    .unwrap_or("slice");
                items.push(format!(
                    "{{\"name\":{},\"latent\":{},\"latent_mixed\":{}}}",
                    json_escape(name),
                    fmt_f32_vec(h),
                    fmt_f32_vec(&h_mixed)
                ));
            }
            let json = format!(
                "{{\"latent_dim\":{},\"jitter\":false,\"hyper_mix\":true,\"m_mix\":{},\"slices\":[{}]}}",
                LATENT_DIM,
                fmt_matrix_latent(&state.ae.m_mix),
                items.join(",")
            );
            let _ = write_http_response(
                &mut stream,
                "200 OK",
                "application/json; charset=utf-8",
                "",
                json.as_bytes(),
            );
        }
        ("POST" | "PUT", "/generate") => {
            let body_str = String::from_utf8_lossy(body_bytes);
            match parse_generate_request(&body_str, &state.ae.m_mix) {
                Ok(req) => {
                    let walk_slices = req.walk_slices;
                    let (samples, peak, gain) = render_steps_wav(
                        &state.ae,
                        &req,
                        &state.slice_latents,
                        &state.slice_rms,
                    );
                    let wav_bytes = encode_wav_pcm16_bytes(SAMPLE_RATE as u32, &samples);
                    let extra = format!(
                        "X-Sample-Rate: {}\r\nX-Peak: {:.4}\r\nX-Gain: {:.4}\r\nX-Walk-Slices: {}\r\n",
                        SAMPLE_RATE, peak, gain, walk_slices
                    );
                    let _ = write_http_response(
                        &mut stream,
                        "200 OK",
                        "audio/wav",
                        &extra,
                        &wav_bytes,
                    );
                }
                Err(msg) => {
                    let err_json = format!("{{\"error\":{}}}", json_escape(&msg));
                    let _ = write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json; charset=utf-8",
                        "",
                        err_json.as_bytes(),
                    );
                }
            }
        }
        ("GET", "/train") => {
            let r = &state.train_report;
            let ep_json: Vec<String> = r
                .epochs
                .iter()
                .map(|e| {
                    format!(
                        "{{\"epoch\":{},\"mse\":{:.6e},\"mean_h2\":{:.6},\"pull\":{:.6},\"max_abs_z\":{:.4},\"sat_ratio\":{:.6},\"cur_pull\":{:.6}}}",
                        e.epoch, e.mse, e.mean_h2, e.pull, e.max_abs_z, e.sat_ratio, e.cur_pull
                    )
                })
                .collect();
            let json = format!(
                "{{\"loaded_from_weights\":{},\"wav_path\":{},\"slices_path\":{},\"slice_dim\":{},\"latent_dim\":{},\"sample_rate\":{},\"epochs_configured\":{},\"best_checkpoint\":{{\"epoch\":{},\"mse\":{:.6e},\"sat_ratio\":{:.6},\"score\":{:.6e}}},\"m_mix_stats\":{{\"min\":{:.4},\"max\":{:.4},\"frob_norm\":{:.4}}},\"epochs\":[{}]}}",
                r.loaded_from_weights,
                json_escape(&r.wav_path),
                json_escape(&r.slices_path),
                r.slice_dim,
                r.latent_dim,
                r.sample_rate,
                r.epochs_configured,
                r.best_epoch,
                r.best_mse,
                r.best_sat_ratio,
                r.best_score,
                r.m_mix_min,
                r.m_mix_max,
                r.m_mix_frob_norm,
                ep_json.join(",")
            );
            let _ = write_http_response(
                &mut stream,
                "200 OK",
                "application/json; charset=utf-8",
                "",
                json.as_bytes(),
            );
        }
        _ => {
            let _ = write_http_response(
                &mut stream,
                "404 Not Found",
                "application/json; charset=utf-8",
                "",
                b"{\"error\":\"not found\"}",
            );
        }
    }
}

fn run_http_server(bind_addr: &str, state: Arc<ServerState>) -> io::Result<()> {
    let listener = TcpListener::bind(bind_addr)?;
    println!(
        "HTTP server listening on http://{} (UI: {})",
        bind_addr,
        state.neuroloop_html_path.display()
    );
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let st = Arc::clone(&state);
                std::thread::spawn(move || handle_client(stream, st));
            }
            Err(e) => eprintln!("Accept error: {}", e),
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let wav_path = args.first().expect(
        "Usage: krnl <data.wav> [epochs] [lr_enc] [lr_dec] [jitter_prob] [jitter_scale] [lambda_h2] [slices.json] [lambda_overlap] [lambda_z2] [enc_init_scale] [anneal_start_frac] [lambda_mix] [mix_rand_scale] [mix_blend_eye] [--serve [bind_addr]]",
    );

    let mut serve_addr: Option<String> = None;
    let mut i = 1usize;
    while i < args.len() {
        if args[i] == "--serve" {
            let addr = args
                .get(i + 1)
                .filter(|s| !s.starts_with("--"))
                .cloned()
                .unwrap_or_else(|| "127.0.0.1:8080".to_string());
            serve_addr = Some(addr);
            break;
        }
        i += 1;
    }

    let epochs: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(3000);
    let lr_enc: f32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8e-5);
    let lr_dec: f32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2e-4);
    let jitter_prob: f32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0.7);
    let jitter_scale: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.08);
    let lambda_h2: f32 = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(2e-4);
    let slices_path = args
        .get(7)
        .filter(|s| !s.starts_with("--"))
        .cloned()
        .unwrap_or_else(|| "slices.json".to_string());
    let lambda_overlap: f32 = args.get(8).and_then(|s| s.parse().ok()).unwrap_or(0.2);
    let lambda_z2: f32 = args.get(9).and_then(|s| s.parse().ok()).unwrap_or(0.005);
    let enc_init_scale: f32 = args.get(10).and_then(|s| s.parse().ok()).unwrap_or(0.1);
    let anneal_start_frac: f32 = args
        .get(11)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.4_f32)
        .clamp(0.0_f32, 0.95_f32);
    let lambda_mix: f32 = args.get(12).and_then(|s| s.parse().ok()).unwrap_or(1e-3);
    let mix_rand_scale: f32 = args
        .get(13)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.08_f32)
        .max(0.0_f32);
    let mix_blend_eye: f32 = args
        .get(14)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.15_f32)
        .clamp(0.0_f32, 1.0_f32);

    let song_wav_bytes = std::fs::read(wav_path).expect("Failed to read source WAV");
    let audio = load_wav_pcm16(Path::new(wav_path)).expect("Failed to load WAV");

    let (entries, slices_json_raw) = if Path::new(&slices_path).exists() {
        let raw = std::fs::read_to_string(&slices_path).unwrap_or_else(|_| "{}".to_string());
        let parsed = load_slices_json(Path::new(&slices_path), SAMPLE_RATE)
            .expect("Failed to load slices.json");
        (parsed, raw)
    } else {
        let fallback: Vec<(String, SliceSpec)> = (0..3)
            .map(|k| {
                (
                    format!("slice_{}", k),
                    SliceSpec {
                        start_sample: k * DEFAULT_SLICE_SAMPLES,
                        len_samples: DEFAULT_SLICE_SAMPLES,
                    },
                )
            })
            .collect();
        let raw = format!(
            "{{\"slice_0\":[0.0,3.0],\"slice_1\":[3.0,6.0],\"slice_2\":[6.0,9.0]}}"
        );
        (fallback, raw)
    };

    let slice_names: Vec<String> = entries.iter().map(|(n, _)| n.clone()).collect();
    let slice_dim = entries
        .iter()
        .map(|(_, spec)| spec.len_samples)
        .max()
        .unwrap_or(DEFAULT_SLICE_SAMPLES)
        .max(1);

    let mut slice_active_lens: Vec<usize> = Vec::with_capacity(entries.len());
    let slices: Vec<Vec<f32>> = entries
        .iter()
        .map(|(name, spec)| {
            let mut v = vec![0.0_f32; slice_dim];
            if spec.start_sample < audio.len() {
                let take = spec
                    .len_samples
                    .min(slice_dim)
                    .min(audio.len() - spec.start_sample)
                    .max(1);
                v[..take].copy_from_slice(&audio[spec.start_sample..spec.start_sample + take]);
                slice_active_lens.push(take);
                println!(
                    "Slice {}: start={} ({:.2}s), len={} ({:.2}s)",
                    name,
                    spec.start_sample,
                    spec.start_sample as f64 / SAMPLE_RATE as f64,
                    take,
                    take as f64 / SAMPLE_RATE as f64
                );
            } else {
                slice_active_lens.push(slice_dim);
                println!(
                    "Slice {}: start={} outside WAV bounds (zero-padded)",
                    name, spec.start_sample
                );
            }
            v
        })
        .collect();

    let slice_rms: Vec<f32> = slices
        .iter()
        .zip(slice_active_lens.iter())
        .map(|(s, &len)| compute_rms(s, len))
        .collect();

    let batch: Vec<&[f32]> = slices.iter().map(Vec::as_slice).collect();
    let mut ae = DenseAE::new(slice_dim, BEST_SEED, enc_init_scale);
    let weights_path = Path::new(WEIGHTS_FILE);

    let loaded_weights = if weights_path.exists() {
        match load_weights_bin(weights_path, slice_dim) {
            Ok(w) => {
                ae.restore(&w);
                println!(
                    "Loaded: {} (dim={}, latent={}) -> skipping training",
                    WEIGHTS_FILE, slice_dim, LATENT_DIM
                );
                true
            }
            Err(e) => {
                eprintln!(
                    "Warning: could not load {} ({}) -> restarting training",
                    WEIGHTS_FILE, e
                );
                false
            }
        }
    } else {
        false
    };

    let mut epoch_logs: Vec<TrainEpochLog> = Vec::new();
    let mut best_ep = 0usize;
    let mut best_mse = f32::INFINITY;
    let mut best_sat_ratio = 0.0_f64;
    let mut best_score = f64::INFINITY;

    if !loaded_weights {
        let anneal_start_ep = ((epochs as f32) * anneal_start_frac).round() as usize;

        println!(
            "Full-Batch: {} ({:.2}s) -> {} tanh -> hyper-mix({}x{}, scale={:.2}) -> {} | slices={} | seed=0x{:016X} epochs={} (anneal@{}) lr_enc={:.1e} lr_dec={:.1e} jitter(p={:.2}, s={:.3}) lambda_h2={:.1e} pull={:.3} z2={:.3} mix_reg={:.1e} mix_rand={:.3} blend_I={:.2} enc_init={:.2} rms={:.3}",
            slice_dim,
            slice_dim as f64 / SAMPLE_RATE as f64,
            LATENT_DIM,
            LATENT_DIM,
            LATENT_DIM,
            HYPER_MIX_SCALE,
            slice_dim,
            slices.len(),
            BEST_SEED,
            epochs,
            anneal_start_ep,
            lr_enc,
            lr_dec,
            jitter_prob,
            jitter_scale,
            lambda_h2,
            lambda_overlap,
            lambda_z2,
            lambda_mix,
            mix_rand_scale,
            mix_blend_eye,
            enc_init_scale,
            LAMBDA_RMS
        );

        let mut best_snap: Option<AeWeights> = None;
        best_sat_ratio = 1.0_f64;

        for ep in 1..=epochs {
            let progress = if ep <= anneal_start_ep || epochs <= anneal_start_ep {
                0.0
            } else {
                (ep - anneal_start_ep) as f32 / (epochs - anneal_start_ep).max(1) as f32
            };

            let cur_pull = exp_anneal(lambda_overlap, 0.01, progress);
            let cur_z2 = exp_anneal(lambda_z2, 0.01, progress);
            let cur_jitter = exp_anneal(jitter_scale, 0.1, progress);
            let cur_lr_enc = exp_anneal(lr_enc, 0.5, progress);
            let cur_lr_dec = exp_anneal(lr_dec, 0.5, progress);
            let cur_lr_mix = cur_lr_enc * 0.25;
            let cur_mix_reg = exp_anneal(lambda_mix, 0.1, progress);
            let cur_h2 = exp_anneal(lambda_h2, 0.05, progress);

            let (mse, h2_mean, pull_mean, max_abs_z) = ae.train_full_batch(
                &batch,
                &slice_active_lens,
                cur_lr_enc,
                cur_lr_dec,
                cur_lr_mix,
                jitter_prob,
                cur_jitter,
                cur_h2,
                cur_pull,
                cur_z2,
                cur_mix_reg,
                LAMBDA_RMS,
            );

            let mut sat_total = 0usize;
            let mut elem_total = 0usize;
            for sl in &slices {
                let h = ae.encode_deterministic(sl);
                sat_total += h.iter().filter(|v| v.abs() > 0.95).count();
                elem_total += h.len();
            }
            let sat_ratio = if elem_total > 0 {
                sat_total as f64 / elem_total as f64
            } else {
                0.0
            };
            let score = (mse as f64) * (1.0 + 10.0 * sat_ratio);
            if score < best_score {
                best_score = score;
                best_snap = Some(ae.snapshot());
                best_ep = ep;
                best_mse = mse;
                best_sat_ratio = sat_ratio;
            }

            if ep % SAVE_EVERY_EPOCHS == 0 {
                let snap = ae.snapshot();
                save_weights_bin(weights_path, slice_dim, &snap)
                    .expect("Failed to save weights.bin checkpoint");
                println!("Saved checkpoint: {} @ ep {}", WEIGHTS_FILE, ep);
            }

            if ep == 1 || ep == 10 || ep % 25 == 0 || ep == epochs {
                println!(
                    "ep {:>4} | mse {:.4e} | mean(h^2) {:.4} | pull {:.4} | max|z| {:.2} | sat {:.2} | p_cur {:.4}",
                    ep, mse, h2_mean, pull_mean, max_abs_z, sat_ratio, cur_pull
                );
                epoch_logs.push(TrainEpochLog {
                    epoch: ep,
                    mse,
                    mean_h2: h2_mean,
                    pull: pull_mean,
                    max_abs_z,
                    sat_ratio,
                    cur_pull,
                });
            }
        }

        if let Some(ref snap) = best_snap {
            ae.restore(snap);
            save_weights_bin(weights_path, slice_dim, snap)
                .expect("Failed to save best weights.bin checkpoint");
            println!(
                "Best checkpoint @ ep {} | mse {:.4e} | sat_ratio {:.3} | score {:.4e} -> {}",
                best_ep, best_mse, best_sat_ratio, best_score, WEIGHTS_FILE
            );
        }
    }

    let (m_min, m_max, m_norm) = matrix_stats(&ae.m_mix);
    let (h_min, h_max, h_norm) = matrix_stats(&ae.w_hyper);
    println!(
        "m_mix stats: min={:+.3} max={:+.3} frob_norm={:.3} | w_hyper stats: min={:+.3} max={:+.3} frob_norm={:.3}",
        m_min, m_max, m_norm, h_min, h_max, h_norm
    );

    let mut latents = Vec::with_capacity(slices.len());
    let mut recon0 = Vec::new();
    for (idx, sl) in slices.iter().enumerate() {
        let (h, y) = ae.forward(sl);
        let sat = h.iter().filter(|v| v.abs() > 0.95).count();
        let h2 = h.iter().map(|v| v * v).sum::<f32>() / h.len() as f32;
        let min_h = h.iter().copied().fold(f32::INFINITY, f32::min);
        let max_h = h.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mean_h = h.iter().sum::<f32>() / h.len() as f32;
        let std_h = (h.iter().map(|v| (v - mean_h).powi(2)).sum::<f32>() / h.len() as f32).sqrt();
        println!(
            "slice {} latent[0..3] = [{:.4}, {:.4}, {:.4}] | min={:+.3} max={:+.3} std={:.3} | mean(h^2)={:.4} | sat(|h|>0.95)={}/{}",
            idx, h[0], h[1], h[2], min_h, max_h, std_h, h2, sat, h.len()
        );
        if idx == 0 {
            recon0 = y;
        }
        latents.push(h);
    }

    save_wav_pcm16(Path::new("out0.wav"), SAMPLE_RATE as u32, &recon0)
        .expect("Failed to write out0.wav");
    save_latent_3d_points_bmp(Path::new(LATENT_BMP), &latents)
        .expect("Failed to write latent_3d.bmp");
    export_random_latent_wavs(&ae, &latents, RAND_WAV_COUNT, mix_rand_scale, mix_blend_eye)
        .expect("Failed to export random latent WAVs");

    println!(
        "Wrote: out0.wav, {}, {}, and {}x latent_rand_*.wav",
        WEIGHTS_FILE, LATENT_BMP, RAND_WAV_COUNT
    );

    if let Some(addr) = serve_addr {
        let neuroloop_html_path = resolve_neuroloop_html_path();
        let report = TrainReport {
            loaded_from_weights: loaded_weights,
            wav_path: wav_path.clone(),
            slices_path,
            slice_dim,
            latent_dim: LATENT_DIM,
            sample_rate: SAMPLE_RATE,
            epochs_configured: epochs,
            best_epoch: best_ep,
            best_mse: if best_mse.is_finite() { best_mse } else { 0.0 },
            best_sat_ratio,
            best_score: if best_score.is_finite() { best_score } else { 0.0 },
            m_mix_min: m_min,
            m_mix_max: m_max,
            m_mix_frob_norm: m_norm,
            epochs: epoch_logs,
        };
        let state = Arc::new(ServerState {
            ae,
            neuroloop_html_path,
            wav_path: wav_path.clone(),
            song_wav_bytes,
            slices_json_raw,
            slice_names,
            slice_latents: latents,
            slice_rms,
            train_report: report,
        });
        run_http_server(&addr, state).expect("HTTP server failed");
    }
}
