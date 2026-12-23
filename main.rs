use std::env;
use std::f32::consts::{LN_2, PI};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;

const TARGET_SAMPLE_RATE: usize = 16_384;
const EXPORT_SAMPLE_RATE: u32 = 16_384;
const CLIP_SECONDS: usize = 20;
const CLIP_SAMPLES: usize = TARGET_SAMPLE_RATE * CLIP_SECONDS;
const DEFAULT_START_SECOND: f32 = 29.0;

const GRID_H: usize = 128;
const GRID_W: usize = 128;
const TILE_DIM: usize = GRID_H * GRID_W;

const BOTTLENECK_H: usize = 8;
const BOTTLENECK_W: usize = 8;
const BOTTLENECK_DIM: usize = BOTTLENECK_H * BOTTLENECK_W;

const WAVE_GRID_W: usize = 16;
const WAVE_GRID_H: usize = 16;
const WAVE_PREVIEW_SAMPLES: usize = WAVE_GRID_W * WAVE_GRID_H;

const LEAKY_ALPHA: f32 = 0.1;
const FORGET_MIN: f32 = 0.25;
const FORGET_SPAN: f32 = 1.0 - FORGET_MIN;

const DECORR_WEIGHT: f32 = 3.0e-8;
const ENERGY_BALANCE_WEIGHT: f32 = 1.0e-8;
const LATENT_NORM_WEIGHT: f32 = 1.0e-8;

const MORPH_SUBSTEPS: usize = 8;
const MORPH_ORDER: [usize; 12] = [0, 5, 9, 2, 11, 4, 8, 1, 10, 6, 3, 7];

const NEIGHBOR_WALK_STEPS: usize = 24;
const NEIGHBOR_RANK: usize = 1;
const NEIGHBOR_SKIP_NATURAL_NEXT: bool = true;
const NEIGHBOR_FEEDBACK_MIX: f32 = 0.70;
const NEIGHBOR_COOLDOWN_PENALTY: f32 = 0.35;
const NEIGHBOR_COOLDOWN_DECAY: f32 = 0.70;

const DEFAULT_HORIZON: usize = 1;
const DEFAULT_EPOCHS: usize = 50000;
const DEFAULT_LR_START: f32 = 0.001;
const DEFAULT_LR_END: f32 = 0.0001;

const WEIGHTS_PATH: &str = "weights.bin";
const SAVE_WEIGHTS_EVERY_N_STEPS: usize = 250;
const WEIGHTS_MAGIC: &[u8; 8] = b"NLOOPW01";

const ROLLOUT_PATH: &str = "rollout.wav";
const MULTI_ROLLOUT_PATH: &str = "rollout_all12.wav";
const MORPH_ROLLOUT_PATH: &str = "rollout_latent_morph.wav";
const WALK_FB25_PATH: &str = "rollout_latent_walk.wav";
const WALK_NOFB_PATH: &str = "rollout_latent_walk_nofb.wav";
const WALK_FB70_PATH: &str = "rollout_latent_walk_fb70.wav";
const WALK_CUSTOM_PATH: &str = "rollout_latent_walk_custom.wav";
const LATENT_BMP_PATH: &str = "latent.bmp";
const DEFAULT_SERVER_ADDR: &str = "127.0.0.1:7878";

const ALLOWED_AUDIO_FILES: [&str; 7] = [
    WALK_NOFB_PATH,
    WALK_FB25_PATH,
    WALK_FB70_PATH,
    WALK_CUSTOM_PATH,
    MORPH_ROLLOUT_PATH,
    ROLLOUT_PATH,
    MULTI_ROLLOUT_PATH,
];

fn neighbor_walk_steps_for_clip_seconds(clip_seconds: usize) -> usize {
    let total_samples = TARGET_SAMPLE_RATE.saturating_mul(clip_seconds);
    total_samples.div_ceil(TILE_DIM).max(1)
}

fn write_f32_slice<W: Write>(w: &mut W, s: &[f32]) -> io::Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    for &v in s {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_f32_vec<R: Read>(r: &mut R, expected_len: usize) -> io::Result<Vec<f32>> {
    let mut len_buf = [0u8; 8];
    r.read_exact(&mut len_buf)?;
    let len = u64::from_le_bytes(len_buf) as usize;
    if len != expected_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Gewichtslaenge passt nicht: erwartet {expected_len}, erhalten {len}"),
        ));
    }
    let mut out = vec![0.0_f32; len];
    let mut buf = [0u8; 4];
    for v in &mut out {
        r.read_exact(&mut buf)?;
        *v = f32::from_le_bytes(buf);
    }
    Ok(out)
}

fn save_weights_bin(path: &Path, net: &Net) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp_path = path.with_extension("bin.tmp");
    {
        let mut w = BufWriter::new(File::create(&tmp_path)?);
        w.write_all(WEIGHTS_MAGIC)?;
        w.write_all(&(TILE_DIM as u32).to_le_bytes())?;
        w.write_all(&(BOTTLENECK_DIM as u32).to_le_bytes())?;
        for l in [&net.enc, &net.fg_z, &net.fg_h, &net.dec] {
            write_f32_slice(&mut w, &l.w)?;
            write_f32_slice(&mut w, &l.b)?;
        }
        w.flush()?;
    }
    fs::rename(tmp_path, path)
}

fn load_weights_bin(path: &Path, net: &mut Net) -> io::Result<()> {
    let mut r = BufReader::new(File::open(path)?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != WEIGHTS_MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Ungueltiger weights.bin-Header"));
    }
    let mut dim_buf = [0u8; 4];
    r.read_exact(&mut dim_buf)?;
    let tile_dim = u32::from_le_bytes(dim_buf) as usize;
    r.read_exact(&mut dim_buf)?;
    let bn_dim = u32::from_le_bytes(dim_buf) as usize;
    if tile_dim != TILE_DIM || bn_dim != BOTTLENECK_DIM {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Dimensionen passen nicht: {tile_dim}x{bn_dim}"),
        ));
    }
    for l in [&mut net.enc, &mut net.fg_z, &mut net.fg_h, &mut net.dec] {
        l.w = read_f32_vec(&mut r, l.w.len())?;
        l.b = read_f32_vec(&mut r, l.b.len())?;
    }
    Ok(())
}

#[derive(Clone)]
struct ServerState {
    mse: f32,
    cos2: f32,
    f_gate: f32,
    seq: Vec<Vec<f32>>,
    net_slices: Vec<Vec<f32>>,
    wave_previews_json: String,
    h_vecs: Vec<Vec<f32>>,
    h_vecs_json: String,
    peaks: Vec<f32>,
    route_fb25: Vec<usize>,
    route_nofb: Vec<usize>,
    route_fb70: Vec<usize>,
    route_custom: Vec<usize>,
    custom_mix: f32,
    custom_rank: usize,
    net: Arc<Net>,
    work_dir: PathBuf,
}

struct WavMono {
    sample_rate: u32,
    samples: Vec<f32>,
}

fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn load_wav_mono(path: &Path) -> io::Result<WavMono> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Ungueltige WAV-Datei"));
    }

    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_chunk: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = read_u32_le(&bytes, pos + 4) as usize;
        pos += 8;
        if pos + size > bytes.len() {
            break;
        }
        let chunk = &bytes[pos..pos + size];
        if id == b"fmt " && chunk.len() >= 16 {
            audio_format = read_u16_le(chunk, 0);
            channels = read_u16_le(chunk, 2);
            sample_rate = read_u32_le(chunk, 4);
            bits_per_sample = read_u16_le(chunk, 14);
        } else if id == b"data" {
            data_chunk = Some(chunk);
        }
        pos += size + (size % 2);
    }

    let data = data_chunk.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Kein data-Chunk"))?;
    let ch = channels.max(1) as usize;
    let mut mono = Vec::new();

    match (audio_format, bits_per_sample) {
        (1, 16) => {
            let frames = data.len() / (ch * 2);
            mono.reserve(frames);
            for i in 0..frames {
                let mut sum = 0.0_f32;
                for c in 0..ch {
                    let off = (i * ch + c) * 2;
                    sum += i16::from_le_bytes([data[off], data[off + 1]]) as f32 / 32768.0;
                }
                mono.push((sum / ch as f32).clamp(-1.0, 1.0));
            }
        }
        (3, 32) => {
            let frames = data.len() / (ch * 4);
            mono.reserve(frames);
            for i in 0..frames {
                let mut sum = 0.0_f32;
                for c in 0..ch {
                    let off = (i * ch + c) * 4;
                    sum += f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
                }
                mono.push((sum / ch as f32).clamp(-1.0, 1.0));
            }
        }
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("Format={}, bits={}", audio_format, bits_per_sample),
            ));
        }
    }

    Ok(WavMono { sample_rate, samples: mono })
}

fn resample_linear(samples: &[f32], src_sr: u32, target_sr: usize) -> Vec<f32> {
    if samples.is_empty() || src_sr as usize == target_sr {
        return samples.to_vec();
    }
    let ratio = src_sr as f64 / target_sr as f64;
    let out_len = ((samples.len() as f64) / ratio).round().max(1.0) as usize;
    (0..out_len)
        .map(|i| {
            let pos = i as f64 * ratio;
            let i0 = pos.floor() as usize;
            let i1 = (i0 + 1).min(samples.len() - 1);
            let frac = (pos - i0 as f64) as f32;
            (samples[i0] * (1.0 - frac) + samples[i1] * frac).clamp(-1.0, 1.0)
        })
        .collect()
}

fn encode_wav_mono_pcm16_bytes(src_sr: usize, samples: &[f32]) -> io::Result<Vec<u8>> {
    let out_sr = EXPORT_SAMPLE_RATE.max(1);
    let resampled = resample_linear(samples, src_sr as u32, out_sr as usize);
    let channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let block_align: u16 = channels * (bits_per_sample / 8);
    let byte_rate: u32 = out_sr.saturating_mul(block_align as u32);

    let data_bytes_usize = resampled.len().saturating_mul(block_align as usize);
    let data_bytes = u32::try_from(data_bytes_usize)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "WAV zu gross fuer RIFF"))?;
    let riff_size = 36u32
        .checked_add(data_bytes)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "RIFF-Groesse Ueberlauf"))?;

    let mut out = Vec::with_capacity(44 + data_bytes_usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&out_sr.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    for &s in &resampled {
        let c = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
        let v = if c < 0.0 {
            (c * 32768.0).round().max(-32768.0) as i16
        } else {
            (c * 32767.0).round().min(32767.0) as i16
        };
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

fn save_wav_mono_pcm16(path: &Path, src_sr: usize, samples: &[f32]) -> io::Result<()> {
    let bytes = encode_wav_mono_pcm16_bytes(src_sr, samples)?;
    let mut out = BufWriter::new(File::create(path)?);
    out.write_all(&bytes)?;
    out.flush()
}

fn save_bmp_rgb(path: &Path, width: usize, height: usize, rgb: &[u8]) -> io::Result<()> {
    let row_bytes = width * 3;
    let pad = (4 - (row_bytes % 4)) % 4;
    let stride = row_bytes + pad;
    let pixel_data_size = (stride * height) as u32;
    let file_size = 14 + 40 + pixel_data_size;

    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(b"BM")?;
    f.write_all(&file_size.to_le_bytes())?;
    f.write_all(&0u16.to_le_bytes())?;
    f.write_all(&0u16.to_le_bytes())?;
    f.write_all(&(14 + 40u32).to_le_bytes())?;

    f.write_all(&40u32.to_le_bytes())?;
    f.write_all(&(width as i32).to_le_bytes())?;
    f.write_all(&(height as i32).to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?;
    f.write_all(&24u16.to_le_bytes())?;
    f.write_all(&0u32.to_le_bytes())?;
    f.write_all(&pixel_data_size.to_le_bytes())?;
    f.write_all(&0i32.to_le_bytes())?;
    f.write_all(&0i32.to_le_bytes())?;
    f.write_all(&0u32.to_le_bytes())?;
    f.write_all(&0u32.to_le_bytes())?;

    let pad_buf = [0u8; 3];
    for y in (0..height).rev() {
        for x in 0..width {
            let idx = (y * width + x) * 3;
            f.write_all(&[rgb[idx + 2], rgb[idx + 1], rgb[idx]])?;
        }
        if pad > 0 {
            f.write_all(&pad_buf[..pad])?;
        }
    }
    f.flush()
}

fn put_pixel_rgb(rgb: &mut [u8], width: usize, height: usize, x: isize, y: isize, col: [u8; 3]) {
    if x < 0 || y < 0 || x >= width as isize || y >= height as isize {
        return;
    }
    let idx = (y as usize * width + x as usize) * 3;
    rgb[idx..idx + 3].copy_from_slice(&col);
}

fn draw_line_rgb(rgb: &mut [u8], width: usize, height: usize, x0: isize, y0: isize, x1: isize, y1: isize, col: [u8; 3]) {
    let (mut x, mut y) = (x0, y0);
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;

    loop {
        put_pixel_rgb(rgb, width, height, x, y, col);
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

fn save_latent_wave_bmp_tiles(path: &Path, caches: &[StepCache]) -> io::Result<()> {
    let slices = caches.len().min(12).max(1);
    let (cols, rows, tile_w, tile_h, gap, pad_in) = (4usize, 3usize, 128usize, 64usize, 6usize, 4usize);
    let width = cols * (tile_w + gap) + gap;
    let height = rows * (tile_h + gap) + gap;

    let mut max_abs = 0.0_f32;
    let mut per_frame_max = Vec::with_capacity(slices);
    for c in caches.iter().take(slices) {
        let fmax = c.h_vec.iter().filter(|v| v.is_finite()).map(|v| v.abs()).fold(0.0_f32, f32::max);
        max_abs = max_abs.max(fmax);
        per_frame_max.push(fmax);
    }
    if max_abs < 1e-6 {
        max_abs = 1.0;
    }

    println!("Latent-Peak-Max (global={:.3}): {:?}", max_abs, per_frame_max);

    let mut rgb = vec![18u8; width * height * 3];
    let (bg_tile, border_col, zero_col, wave_col, peak_col) = (
        [28u8, 30u8, 36u8], [65u8, 72u8, 84u8], [52u8, 58u8, 68u8], [90u8, 215u8, 255u8], [255u8, 185u8, 80u8],
    );
    let sample_count = WAVE_GRID_W * WAVE_GRID_H;

    for s in 0..slices {
        let (x0, y0) = ((s % cols) * (tile_w + gap) + gap, (s / cols) * (tile_h + gap) + gap);
        for py in 0..tile_h {
            for px in 0..tile_w {
                put_pixel_rgb(&mut rgb, width, height, (x0 + px) as isize, (y0 + py) as isize, bg_tile);
            }
        }
        draw_line_rgb(&mut rgb, width, height, x0 as isize, y0 as isize, (x0 + tile_w - 1) as isize, y0 as isize, border_col);
        draw_line_rgb(&mut rgb, width, height, x0 as isize, (y0 + tile_h - 1) as isize, (x0 + tile_w - 1) as isize, (y0 + tile_h - 1) as isize, border_col);
        draw_line_rgb(&mut rgb, width, height, x0 as isize, y0 as isize, x0 as isize, (y0 + tile_h - 1) as isize, border_col);
        draw_line_rgb(&mut rgb, width, height, (x0 + tile_w - 1) as isize, y0 as isize, (x0 + tile_w - 1) as isize, (y0 + tile_h - 1) as isize, border_col);

        let (plot_x0, plot_y0) = (x0 + pad_in, y0 + pad_in);
        let (plot_w, plot_h) = (tile_w.saturating_sub(2 * pad_in).max(2), tile_h.saturating_sub(2 * pad_in).max(2));
        let mid_y = (plot_y0 + plot_h / 2) as isize;
        draw_line_rgb(&mut rgb, width, height, plot_x0 as isize, mid_y, (plot_x0 + plot_w - 1) as isize, mid_y, zero_col);

        let h_vec = &caches[s].h_vec;
        let n = h_vec.len().min(sample_count).max(1);
        let mut prev_pt: Option<(isize, isize, f32)> = None;
        for i in 0..n {
            let v = if h_vec[i].is_finite() { h_vec[i] } else { 0.0 };
            let norm = (v / max_abs).clamp(-1.0, 1.0);
            let frac_x = if n == 1 { 0.0 } else { i as f32 / (n - 1) as f32 };
            let px = plot_x0 as isize + (frac_x * (plot_w - 1) as f32).round() as isize;
            let py = mid_y - (norm * ((plot_h as f32 - 1.0) * 0.5)).round() as isize;
            if let Some((lx, ly, lv)) = prev_pt {
                let col = if (lv.abs() + norm.abs()) * 0.5 > 0.75 { peak_col } else { wave_col };
                draw_line_rgb(&mut rgb, width, height, lx, ly, px, py, col);
            }
            put_pixel_rgb(&mut rgb, width, height, px, py, peak_col);
            prev_pt = Some((px, py, norm));
        }
    }

    save_bmp_rgb(path, width, height, &rgb)
}

fn extract_segment(song: &[f32], sr: usize, start_sec: f32) -> Vec<f32> {
    if song.is_empty() {
        return vec![0.0; CLIP_SAMPLES];
    }
    let start = (start_sec * sr as f32).round().max(0.0) as usize;
    (0..CLIP_SAMPLES).map(|i| song[(start + i) % song.len()].clamp(-1.0, 1.0)).collect()
}

fn make_tensor_sequence(x_m11: &[f32]) -> Vec<Vec<f32>> {
    (0..CLIP_SAMPLES / TILE_DIM)
        .map(|t| x_m11[t * TILE_DIM..(t + 1) * TILE_DIM].to_vec())
        .collect()
}

fn build_single_wave_preview(slice: &[f32], out_len: usize) -> Vec<f32> {
    let n_out = out_len.max(2);
    if slice.is_empty() {
        return vec![0.0; n_out];
    }
    let max_abs = slice.iter().map(|v| v.abs()).fold(0.0_f32, f32::max).max(1e-6);
    (0..n_out)
        .map(|k| (slice[(k * (slice.len() - 1)) / (n_out - 1)] / max_abs).clamp(-1.0, 1.0))
        .collect()
}

fn build_wave_previews(seq: &[Vec<f32>], out_len: usize) -> Vec<Vec<f32>> {
    seq.iter().map(|slice| build_single_wave_preview(slice, out_len)).collect()
}

#[inline]
fn xorshift32(state: &mut u32) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    (x as f32) / (u32::MAX as f32)
}

#[inline]
fn sym_uniform(state: &mut u32, limit: f32) -> f32 {
    (xorshift32(state) * 2.0 - 1.0) * limit
}

#[inline]
fn leaky_relu(x: f32) -> f32 {
    if x >= 0.0 { x } else { LEAKY_ALPHA * x }
}

#[inline]
fn leaky_relu_deriv(x: f32) -> f32 {
    if x >= 0.0 { 1.0 } else { LEAKY_ALPHA }
}

#[inline]
fn sigmoid_2(x: f32) -> f32 {
    1.0 / (1.0 + (2.0_f32).powf(-x.clamp(-20.0, 20.0)))
}

#[inline]
fn smoothstep(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0_f32, 0.0_f32, 0.0_f32);
    for i in 0..a.len().min(b.len()) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-8)).clamp(-1.0, 1.0)
}

fn find_alt_neighbor_idx(
    h_vecs: &[Vec<f32>],
    cur_idx: usize,
    query_h: &[f32],
    rank: usize,
    skip_natural_next: bool,
    cooldown: &[f32],
    cooldown_penalty: f32,
) -> usize {
    let n = h_vecs.len();
    if n <= 1 {
        return 0;
    }
    let natural_next = (cur_idx + 1) % n;
    let mut scored: Vec<(usize, f32)> = h_vecs
        .iter()
        .enumerate()
        .filter(|&(idx, _)| idx != cur_idx && !(skip_natural_next && idx == natural_next && n > 2))
        .map(|(idx, h)| {
            let cd = cooldown.get(idx).copied().unwrap_or(0.0);
            (idx, cosine_similarity(query_h, h) - cooldown_penalty * cd)
        })
        .collect();
    if scored.is_empty() {
        return natural_next;
    }
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored[rank.saturating_sub(1).min(scored.len() - 1)].0
}

#[inline]
fn lr_cosine_decay(ep: usize, total_epochs: usize, lr_start: f32, lr_end: f32) -> f32 {
    if total_epochs <= 1 {
        return lr_start;
    }
    let progress = (ep as f32 / (total_epochs - 1) as f32).clamp(0.0, 1.0);
    lr_end + (lr_start - lr_end) * 0.5 * (1.0 + (PI * progress).cos())
}

struct Linear {
    w: Vec<f32>,
    b: Vec<f32>,
    in_dim: usize,
    out_dim: usize,
}

impl Linear {
    fn new(in_dim: usize, out_dim: usize, rng: &mut u32, init_bias: f32) -> Self {
        let lim = (1.0_f32 / in_dim as f32).sqrt();
        let w = (0..out_dim * in_dim).map(|_| sym_uniform(rng, lim)).collect();
        Self { w, b: vec![init_bias; out_dim], in_dim, out_dim }
    }

    #[inline]
    fn forward_into(&self, x: &[f32], y: &mut [f32]) {
        y.copy_from_slice(&self.b);
        for o in 0..self.out_dim {
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = y[o];
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            y[o] = acc;
        }
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0_f32; self.out_dim];
        self.forward_into(x, &mut y);
        y
    }

    fn positive_weight_count(&self) -> usize {
        self.w.iter().filter(|&&v| v > 0.0).count()
    }
}

struct Net {
    enc: Linear,
    fg_z: Linear,
    fg_h: Linear,
    dec: Linear,
}

struct StepCache {
    z_in: Vec<f32>,
    h_prev: Vec<f32>,
    f_sig: Vec<f32>,
    f_gate: Vec<f32>,
    h_pre: Vec<f32>,
    h_vec: Vec<f32>,
    pred: Vec<f32>,
}

struct Grads {
    d_enc_w: Vec<f32>,
    d_enc_b: Vec<f32>,
    d_fg_z_w: Vec<f32>,
    d_fg_z_b: Vec<f32>,
    d_fg_h_w: Vec<f32>,
    d_fg_h_b: Vec<f32>,
    d_dec_w: Vec<f32>,
    d_dec_b: Vec<f32>,
}

impl Grads {
    fn new(m: &Net) -> Self {
        Self {
            d_enc_w: vec![0.0; m.enc.w.len()],
            d_enc_b: vec![0.0; m.enc.b.len()],
            d_fg_z_w: vec![0.0; m.fg_z.w.len()],
            d_fg_z_b: vec![0.0; m.fg_z.b.len()],
            d_fg_h_w: vec![0.0; m.fg_h.w.len()],
            d_fg_h_b: vec![0.0; m.fg_h.b.len()],
            d_dec_w: vec![0.0; m.dec.w.len()],
            d_dec_b: vec![0.0; m.dec.b.len()],
        }
    }

    fn clip_and_scale(&mut self, scale: f32) {
        for s in [
            &mut self.d_enc_w, &mut self.d_enc_b, &mut self.d_fg_z_w, &mut self.d_fg_z_b,
            &mut self.d_fg_h_w, &mut self.d_fg_h_b, &mut self.d_dec_w, &mut self.d_dec_b,
        ] {
            for g in s.iter_mut() {
                *g *= scale;
            }
        }
    }
}

struct AdamSlot {
    m: Vec<f32>,
    v: Vec<f32>,
    t: usize,
}

impl AdamSlot {
    fn new(n: usize) -> Self {
        Self { m: vec![0.0; n], v: vec![0.0; n], t: 0 }
    }

    fn step(&mut self, w: &mut [f32], g: &[f32], lr: f32) {
        self.t += 1;
        let (b1, b2, eps) = (0.9_f32, 0.999_f32, 1e-8_f32);
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        for i in 0..w.len() {
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g[i];
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g[i] * g[i];
            w[i] -= lr * (self.m[i] / bc1) / ((self.v[i] / bc2).sqrt() + eps);
        }
    }
}

struct AdamState {
    enc_w: AdamSlot,
    enc_b: AdamSlot,
    fg_z_w: AdamSlot,
    fg_z_b: AdamSlot,
    fg_h_w: AdamSlot,
    fg_h_b: AdamSlot,
    dec_w: AdamSlot,
    dec_b: AdamSlot,
}

impl AdamState {
    fn new(m: &Net) -> Self {
        Self {
            enc_w: AdamSlot::new(m.enc.w.len()),
            enc_b: AdamSlot::new(m.enc.b.len()),
            fg_z_w: AdamSlot::new(m.fg_z.w.len()),
            fg_z_b: AdamSlot::new(m.fg_z.b.len()),
            fg_h_w: AdamSlot::new(m.fg_h.w.len()),
            fg_h_b: AdamSlot::new(m.fg_h.b.len()),
            dec_w: AdamSlot::new(m.dec.w.len()),
            dec_b: AdamSlot::new(m.dec.b.len()),
        }
    }
}

impl Net {
    fn new(seed: u32) -> Self {
        let mut rng = seed;
        Self {
            enc: Linear::new(TILE_DIM, BOTTLENECK_DIM, &mut rng, 0.0),
            fg_z: Linear::new(TILE_DIM, BOTTLENECK_DIM, &mut rng, 0.0),
            fg_h: Linear::new(BOTTLENECK_DIM, BOTTLENECK_DIM, &mut rng, 0.0),
            dec: Linear::new(BOTTLENECK_DIM, TILE_DIM, &mut rng, 0.0),
        }
    }

    fn total_params(&self) -> usize {
        self.enc.w.len() + self.enc.b.len() + self.fg_z.w.len() + self.fg_z.b.len()
            + self.fg_h.w.len() + self.fg_h.b.len() + self.dec.w.len() + self.dec.b.len()
    }

    fn positive_weight_counts(&self) -> (usize, usize) {
        let pos = self.enc.positive_weight_count() + self.fg_z.positive_weight_count()
            + self.fg_h.positive_weight_count() + self.dec.positive_weight_count();
        let total = self.enc.w.len() + self.fg_z.w.len() + self.fg_h.w.len() + self.dec.w.len();
        (pos, total)
    }

    fn print_summary(&self, horizon: usize) {
        println!(
            "Architektur: ({},{},Z_n[-1,1]) -> dense LeakyReLU + forget-gate(min={:.2}) -> ({},{},Z_n) -> linear dense -> ({},{},Z_n+{}) -> MSE+decorr+balance",
            GRID_H, GRID_W, FORGET_MIN, BOTTLENECK_H, BOTTLENECK_W, GRID_H, GRID_W, horizon
        );
        println!("Parameter gesamt: {}", self.total_params());
    }

    fn decode_from_latent(&self, h_vec: &[f32]) -> Vec<f32> {
        let mut h = vec![0.0_f32; BOTTLENECK_DIM];
        for i in 0..BOTTLENECK_DIM {
            let v = h_vec.get(i).copied().unwrap_or(0.0);
            h[i] = if v.is_finite() { v.clamp(-4.0, 4.0) } else { 0.0 };
        }
        self.dec
            .forward(&h)
            .into_iter()
            .map(|v| if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 })
            .collect()
    }

    fn step_cell(&self, z_in: &[f32], h_prev: &[f32]) -> StepCache {
        let mut enc_out = vec![0.0_f32; BOTTLENECK_DIM];
        let mut fz = vec![0.0_f32; BOTTLENECK_DIM];
        let mut fh = vec![0.0_f32; BOTTLENECK_DIM];
        self.enc.forward_into(z_in, &mut enc_out);
        self.fg_z.forward_into(z_in, &mut fz);
        self.fg_h.forward_into(h_prev, &mut fh);

        let mut f_sig = vec![0.0_f32; BOTTLENECK_DIM];
        let mut f_gate = vec![0.0_f32; BOTTLENECK_DIM];
        let mut h_pre = vec![0.0_f32; BOTTLENECK_DIM];
        let mut h_vec = vec![0.0_f32; BOTTLENECK_DIM];
        for i in 0..BOTTLENECK_DIM {
            let s = sigmoid_2(fz[i] + fh[i]);
            let f = FORGET_MIN + FORGET_SPAN * s;
            f_sig[i] = s;
            f_gate[i] = f;
            let pre = enc_out[i] + f * h_prev[i];
            h_pre[i] = pre;
            h_vec[i] = leaky_relu(pre);
        }

        let pred = self.dec.forward(&h_vec);
        StepCache { z_in: z_in.to_vec(), h_prev: h_prev.to_vec(), f_sig, f_gate, h_pre, h_vec, pred }
    }

    fn forward_sequence(&self, seq: &[Vec<f32>]) -> Vec<StepCache> {
        let mut caches = Vec::with_capacity(seq.len());
        let mut h_prev = vec![0.0_f32; BOTTLENECK_DIM];
        for z in seq {
            let c = self.step_cell(z, &h_prev);
            h_prev.copy_from_slice(&c.h_vec);
            caches.push(c);
        }
        caches
    }

    fn rollout_autoregressive(&self, z0: &[f32], steps: usize) -> Vec<f32> {
        let mut cur_z = z0.to_vec();
        let mut h_prev = vec![0.0_f32; BOTTLENECK_DIM];
        let mut out_m11 = Vec::with_capacity(steps * TILE_DIM);
        for _ in 0..steps {
            let c = self.step_cell(&cur_z, &h_prev);
            cur_z.clear();
            for &v in &c.pred {
                cur_z.push(if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 });
            }
            out_m11.extend_from_slice(&cur_z);
            h_prev.copy_from_slice(&c.h_vec);
        }
        out_m11
    }

    fn rollout_latent_morph_sharp(&self, caches: &[StepCache], order: &[usize], substeps: usize) -> Vec<f32> {
        if caches.is_empty() || order.is_empty() {
            return Vec::new();
        }
        let n_frames = caches.len();
        let sub = substeps.max(1);
        let mut out_m11 = Vec::with_capacity(order.len() * sub * TILE_DIM);
        let mut h_morph = vec![0.0_f32; BOTTLENECK_DIM];
        for k in 0..order.len() {
            let ha = &caches[order[k] % n_frames].h_vec;
            let hb = &caches[order[(k + 1) % order.len()] % n_frames].h_vec;
            for s in 0..sub {
                let alpha = smoothstep(s as f32 / sub as f32);
                for j in 0..BOTTLENECK_DIM {
                    h_morph[j] = (1.0 - alpha) * ha[j] + alpha * hb[j];
                }
                for &v in &self.dec.forward(&h_morph) {
                    out_m11.push(if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 });
                }
            }
        }
        out_m11
    }

    fn rollout_latent_neighbor_walk(
        &self,
        seq: &[Vec<f32>],
        h_vecs: &[Vec<f32>],
        steps: usize,
        rank: usize,
        skip_natural_next: bool,
        feedback_mix: f32,
        cooldown_penalty: f32,
        cooldown_decay: f32,
        tag: &str,
    ) -> (Vec<f32>, Vec<usize>) {
        if seq.is_empty() || h_vecs.is_empty() || steps == 0 {
            return (Vec::new(), Vec::new());
        }
        let n = h_vecs.len().min(seq.len());
        let h_slice = &h_vecs[..n];
        let mix = feedback_mix.clamp(0.0, 1.0);
        let mut cur_idx = 0usize;
        let mut cur_z = seq[0].clone();
        let mut h_prev = vec![0.0_f32; BOTTLENECK_DIM];
        let mut cooldown = vec![0.0_f32; n];
        cooldown[0] = 1.0;

        let mut out_m11 = Vec::with_capacity(steps * TILE_DIM);
        let mut route = Vec::with_capacity(steps + 1);
        route.push(cur_idx);

        for _ in 0..steps {
            let c = self.step_cell(&cur_z, &h_prev);
            let next_idx = find_alt_neighbor_idx(h_slice, cur_idx, &c.h_vec, rank, skip_natural_next, &cooldown, cooldown_penalty);
            let chosen_h = &h_slice[next_idx];
            let pred = self.dec.forward(chosen_h);

            let target_z = &seq[next_idx];
            for i in 0..TILE_DIM {
                let clamped = if pred[i].is_finite() { pred[i].clamp(-1.0, 1.0) } else { 0.0 };
                out_m11.push(clamped);
                cur_z[i] = ((1.0 - mix) * target_z[i] + mix * clamped).clamp(-1.0, 1.0);
            }
            h_prev.copy_from_slice(chosen_h);
            cur_idx = next_idx;
            route.push(cur_idx);

            for v in cooldown.iter_mut() {
                *v *= cooldown_decay;
            }
            cooldown[cur_idx] = (cooldown[cur_idx] + 1.0).min(2.0);
        }

        println!("Latent-Walk-Route ({}, mix={:.2}, rank={}): {:?}", tag, mix, rank, route);
        (out_m11, route)
    }

    fn rollout_all_starts_concat(&self, seq: &[Vec<f32>], steps_per_start: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(seq.len() * steps_per_start * TILE_DIM);
        for z0 in seq {
            out.extend_from_slice(&self.rollout_autoregressive(z0, steps_per_start));
        }
        out
    }

    fn compute_anti_collapse_dh(&self, caches: &[StepCache]) -> (Vec<Vec<f32>>, f32) {
        let t_len = caches.len();
        let mut dh_extra = vec![vec![0.0_f32; BOTTLENECK_DIM]; t_len];
        if t_len <= 1 {
            return (dh_extra, 0.0);
        }
        let eps = 1e-6_f32;
        let mut cos_sq_sum = 0.0_f32;
        let pairs = (t_len - 1) as f32;
        for t in 1..t_len {
            let (a, b) = (&caches[t - 1].h_vec, &caches[t].h_vec);
            let (mut dot, mut na_sq, mut nb_sq) = (0.0_f32, 0.0_f32, 0.0_f32);
            for j in 0..BOTTLENECK_DIM {
                dot += a[j] * b[j];
                na_sq += a[j] * a[j];
                nb_sq += b[j] * b[j];
            }
            let (na, nb) = ((na_sq + eps).sqrt(), (nb_sq + eps).sqrt());
            let cos = (dot / (na * nb)).clamp(-1.0, 1.0);
            cos_sq_sum += cos * cos;

            let scale = 2.0 * cos * DECORR_WEIGHT / pairs;
            let inv_na_nb = 1.0 / (na * nb);
            let dot_over_na3 = dot / (na_sq * na + eps);
            let dot_over_nb3 = dot / (nb_sq * nb + eps);
            for j in 0..BOTTLENECK_DIM {
                dh_extra[t - 1][j] += scale * (b[j] * inv_na_nb - a[j] * dot_over_na3);
                dh_extra[t][j] += scale * (a[j] * inv_na_nb - b[j] * dot_over_nb3);
            }
        }

        let t_f = t_len as f32;
        let energy_j: Vec<f32> = (0..BOTTLENECK_DIM)
            .map(|j| caches.iter().map(|c| c.h_vec[j] * c.h_vec[j]).sum::<f32>() / t_f)
            .collect();
        let mean_energy = energy_j.iter().sum::<f32>() / BOTTLENECK_DIM as f32;
        let bal_scale = 2.0 * ENERGY_BALANCE_WEIGHT / (t_f * BOTTLENECK_DIM as f32);
        for j in 0..BOTTLENECK_DIM {
            let diff_e = energy_j[j] - mean_energy;
            for t in 0..t_len {
                dh_extra[t][j] += bal_scale * diff_e * caches[t].h_vec[j];
            }
        }

        let norm_scale = 2.0 * LATENT_NORM_WEIGHT / (t_f * BOTTLENECK_DIM as f32);
        for t in 0..t_len {
            for j in 0..BOTTLENECK_DIM {
                dh_extra[t][j] += norm_scale * caches[t].h_vec[j];
            }
        }
        (dh_extra, cos_sq_sum / pairs)
    }

    fn train_mse(&self, seq: &[Vec<f32>], caches: &[StepCache], horizon: usize) -> (f32, f32, Grads) {
        let t_len = seq.len();
        let mut grads = Grads::new(self);
        let mut mse_sum = 0.0_f64;
        let mut count = 0usize;
        let scale = 2.0_f32 / TILE_DIM as f32;
        let (dh_extra, mean_cos_sq) = self.compute_anti_collapse_dh(caches);
        let mut d_h_carry = vec![0.0_f32; BOTTLENECK_DIM];
        let mut d_h = vec![0.0_f32; BOTTLENECK_DIM];
        let mut d_h_prev = vec![0.0_f32; BOTTLENECK_DIM];

        for t in (0..t_len).rev() {
            let c = &caches[t];
            for j in 0..BOTTLENECK_DIM {
                d_h[j] = d_h_carry[j] + dh_extra[t][j];
            }
            if t + horizon < t_len {
                let target = &seq[t + horizon];
                for o in 0..TILE_DIM {
                    let diff = c.pred[o] - target[o];
                    mse_sum += (diff * diff) as f64;
                    let go = diff * scale;
                    grads.d_dec_b[o] += go;
                    let row = &self.dec.w[o * BOTTLENECK_DIM..(o + 1) * BOTTLENECK_DIM];
                    let grow = &mut grads.d_dec_w[o * BOTTLENECK_DIM..(o + 1) * BOTTLENECK_DIM];
                    for j in 0..BOTTLENECK_DIM {
                        grow[j] += go * c.h_vec[j];
                        d_h[j] += go * row[j];
                    }
                }
                count += 1;
            }
            d_h_prev.fill(0.0);
            for o in 0..BOTTLENECK_DIM {
                let d_pre = d_h[o] * leaky_relu_deriv(c.h_pre[o]);
                grads.d_enc_b[o] += d_pre;
                let grow = &mut grads.d_enc_w[o * TILE_DIM..(o + 1) * TILE_DIM];
                for i in 0..TILE_DIM {
                    grow[i] += d_pre * c.z_in[i];
                }
                d_h_prev[o] += d_pre * c.f_gate[o];
                let s = c.f_sig[o];
                let d_f_pre = (d_pre * c.h_prev[o]) * FORGET_SPAN * s * (1.0 - s) * LN_2;
                grads.d_fg_z_b[o] += d_f_pre;
                let gz_row = &mut grads.d_fg_z_w[o * TILE_DIM..(o + 1) * TILE_DIM];
                for i in 0..TILE_DIM {
                    gz_row[i] += d_f_pre * c.z_in[i];
                }
                grads.d_fg_h_b[o] += d_f_pre;
                let gh_row = &self.fg_h.w[o * BOTTLENECK_DIM..(o + 1) * BOTTLENECK_DIM];
                let ggh_row = &mut grads.d_fg_h_w[o * BOTTLENECK_DIM..(o + 1) * BOTTLENECK_DIM];
                for j in 0..BOTTLENECK_DIM {
                    ggh_row[j] += d_f_pre * c.h_prev[j];
                    d_h_prev[j] += d_f_pre * gh_row[j];
                }
            }
            d_h_carry.copy_from_slice(&d_h_prev);
        }
        grads.clip_and_scale(if count > 0 { 1.0 / count as f32 } else { 1.0 });
        let mse = if count > 0 { (mse_sum / (count * TILE_DIM) as f64) as f32 } else { 0.0 };
        (mse, mean_cos_sq, grads)
    }

    fn apply_adam(&mut self, g: &Grads, adam: &mut AdamState, lr: f32) {
        adam.enc_w.step(&mut self.enc.w, &g.d_enc_w, lr);
        adam.enc_b.step(&mut self.enc.b, &g.d_enc_b, lr);
        adam.fg_z_w.step(&mut self.fg_z.w, &g.d_fg_z_w, lr);
        adam.fg_z_b.step(&mut self.fg_z.b, &g.d_fg_z_b, lr);
        adam.fg_h_w.step(&mut self.fg_h.w, &g.d_fg_h_w, lr);
        adam.fg_h_b.step(&mut self.fg_h.b, &g.d_fg_h_b, lr);
        adam.dec_w.step(&mut self.dec.w, &g.d_dec_w, lr);
        adam.dec_b.step(&mut self.dec.b, &g.d_dec_b, lr);
    }
}

fn print_epoch_stats(ep: usize, mse: f32, lr: f32, mean_cos_sq: f32, caches: &[StepCache], net: &Net) {
    let t_len = caches.len().max(1) as f64;
    let h_avg = caches.iter().map(|c| c.h_vec.iter().map(|&v| v as f64).sum::<f64>() / BOTTLENECK_DIM as f64).sum::<f64>() / t_len;
    let f_avg = caches.iter().map(|c| c.f_gate.iter().map(|&v| v as f64).sum::<f64>() / BOTTLENECK_DIM as f64).sum::<f64>() / t_len;
    let (pos_w, total_w) = net.positive_weight_counts();
    println!(
        "epoch {:>4} | mse {:.2e} | lr {:.2e} | cos2={:.3} | h={:.3} | f={:.3} | pos_w={}/{}",
        ep + 1, mse, lr, mean_cos_sq, h_avg as f32, f_avg as f32, pos_w, total_w
    );
}

fn find_html_path() -> PathBuf {
    let manifest_html = Path::new(env!("CARGO_MANIFEST_DIR")).join("neuroloop.html");
    if manifest_html.exists() { manifest_html } else { PathBuf::from("neuroloop.html") }
}

fn json_usize_array(vals: &[usize]) -> String {
    let inner: Vec<String> = vals.iter().map(|v| v.to_string()).collect();
    format!("[{}]", inner.join(","))
}

fn json_f32_array(vals: &[f32]) -> String {
    let inner: Vec<String> = vals.iter().map(|v| if v.is_finite() { format!("{:.6}", v) } else { "0.0".to_string() }).collect();
    format!("[{}]", inner.join(","))
}

fn json_f32_matrix(rows: &[Vec<f32>]) -> String {
    let inner: Vec<String> = rows.iter().map(|v| json_f32_array(v)).collect();
    format!("[{}]", inner.join(","))
}

fn extract_json_f32(body: &str, key: &str, default: f32) -> f32 {
    let pat = format!("\"{}\"", key);
    let Some(pos) = body.find(&pat) else { return default; };
    let rest = &body[pos + pat.len()..];
    let Some(colon) = rest.find(':') else { return default; };
    let num_str: String = rest[colon + 1..]
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-')
        .collect();
    num_str.parse::<f32>().unwrap_or(default)
}

fn extract_json_usize(body: &str, key: &str, default: usize) -> usize {
    extract_json_f32(body, key, default as f32).round().max(0.0) as usize
}

fn extract_json_opt_usize(body: &str, key: &str) -> Option<usize> {
    let pat = format!("\"{}\"", key);
    let pos = body.find(&pat)?;
    let rest = &body[pos + pat.len()..];
    let colon = rest.find(':')?;
    let trimmed = rest[colon + 1..].trim_start();
    if trimmed.starts_with("null") {
        return None;
    }
    let num_str: String = trimmed.chars().take_while(|c| c.is_ascii_digit()).collect();
    num_str.parse::<usize>().ok()
}

fn extract_json_f32_array(body: &str, key: &str) -> Vec<f32> {
    let pat = format!("\"{}\"", key);
    let Some(pos) = body.find(&pat) else { return Vec::new(); };
    let rest = &body[pos + pat.len()..];
    let Some(open) = rest.find('[') else { return Vec::new(); };
    let mut depth = 0usize;
    let mut end_idx = None;
    for (i, ch) in rest[open..].char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    end_idx = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(end) = end_idx else { return Vec::new(); };
    rest[open + 1..open + end]
        .split(|c: char| c == ',' || c == '[' || c == ']')
        .filter_map(|tok| {
            let t = tok.trim();
            if t.is_empty() { None } else { t.parse::<f32>().ok() }
        })
        .filter(|v| v.is_finite())
        .collect()
}

fn extract_json_path_pairs(body: &str, key: &str) -> Vec<[f32; 2]> {
    let flat = extract_json_f32_array(body, key);
    flat.chunks_exact(2).map(|c| [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0)]).collect()
}

fn build_state_json(st: &ServerState) -> String {
    let audio_json: Vec<String> = ALLOWED_AUDIO_FILES.iter().map(|f| format!("\"{}\"", f)).collect();
    format!(
        "{{\"mse\":{:.6e},\"cos2\":{:.4},\"f_gate\":{:.4},\"slices\":{},\"tile_dim\":{},\"sample_rate\":{},\"wave_grid\":[{},{}],\"peaks\":{},\"wave_previews\":{},\"h_vecs\":{},\"routes\":{{\"fb25\":{},\"nofb\":{},\"fb70\":{},\"custom\":{}}},\"custom\":{{\"feedback_mix\":{:.3},\"rank\":{}}},\"audio\":[{}]}}",
        st.mse, st.cos2, st.f_gate, st.net_slices.len(), TILE_DIM, EXPORT_SAMPLE_RATE, WAVE_GRID_W, WAVE_GRID_H,
        json_f32_array(&st.peaks), st.wave_previews_json, st.h_vecs_json,
        json_usize_array(&st.route_fb25), json_usize_array(&st.route_nofb),
        json_usize_array(&st.route_fb70), json_usize_array(&st.route_custom),
        st.custom_mix, st.custom_rank, audio_json.join(","),
    )
}

fn write_http_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let header = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        status, content_type, body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn parse_slice_index(raw: &str) -> Option<usize> {
    let trimmed = raw.strip_suffix(".wav").unwrap_or(raw);
    if trimmed.is_empty() || !trimmed.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    trimmed.parse::<usize>().ok()
}

fn handle_client(mut stream: TcpStream, state_arc: Arc<Mutex<ServerState>>) {
    let mut reader = BufReader::new(&stream);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).is_err() || request_line.is_empty() {
        return;
    }

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() || line == "\r\n" || line.is_empty() {
            break;
        }
        if let Some(rest) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            content_length = rest.trim().parse::<usize>().unwrap_or(0);
        }
    }

    let mut body = vec![0u8; content_length.min(1_048_576)];
    if !body.is_empty() {
        let _ = reader.read_exact(&mut body);
    }

    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("GET");
    let path = parts.next().unwrap_or("/").split('?').next().unwrap_or("/");

    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") | ("GET", "/neuroloop.html") => {
            match fs::read(find_html_path()) {
                Ok(html) => write_http_response(&mut stream, "200 OK", "text/html; charset=utf-8", &html),
                Err(_) => write_http_response(&mut stream, "404 Not Found", "text/plain; charset=utf-8", b"neuroloop.html nicht gefunden."),
            }
        }
        ("GET", "/api/state") => {
            let json = build_state_json(&state_arc.lock().unwrap());
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", json.as_bytes());
        }
        ("GET", "/api/slices") => {
            let (count, tile_dim) = {
                let st = state_arc.lock().unwrap();
                (st.net_slices.len(), TILE_DIM)
            };
            let json = format!(
                "{{\"count\":{},\"sample_rate\":{},\"tile_dim\":{}}}",
                count, EXPORT_SAMPLE_RATE, tile_dim
            );
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", json.as_bytes());
        }
        ("GET", p) if p.starts_with("/audio/slice/") => {
            let raw_idx = p.trim_start_matches("/audio/slice/");
            let Some(idx) = parse_slice_index(raw_idx) else {
                write_http_response(&mut stream, "400 Bad Request", "text/plain", b"Invalid slice index");
                return;
            };
            let slice_opt = {
                let st = state_arc.lock().unwrap();
                st.net_slices.get(idx).cloned()
            };
            let Some(samples) = slice_opt else {
                write_http_response(&mut stream, "404 Not Found", "text/plain", b"Slice not found");
                return;
            };
            match encode_wav_mono_pcm16_bytes(TARGET_SAMPLE_RATE, &samples) {
                Ok(bytes) => write_http_response(&mut stream, "200 OK", "audio/wav", &bytes),
                Err(_) => write_http_response(&mut stream, "500 Internal Server Error", "text/plain", b"WAV encode failed"),
            }
        }
        ("POST", "/api/slice/generate") => {
            let body_str = String::from_utf8_lossy(&body);
            let latent_coords = extract_json_f32_array(&body_str, "latent_coords");
            let path_pairs = extract_json_path_pairs(&body_str, "path");
            let template_slice = extract_json_opt_usize(&body_str, "template_slice");
            let drawn_wave = extract_json_f32_array(&body_str, "drawn_wave");

            if latent_coords.is_empty() {
                write_http_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json; charset=utf-8",
                    b"{\"error\":\"latent_coords darf nicht leer sein\"}",
                );
                return;
            }

            let (json, status) = {
                let mut st = state_arc.lock().unwrap();
                let mut h_vec = vec![0.0_f32; BOTTLENECK_DIM];
                for (i, slot) in h_vec.iter_mut().enumerate() {
                    let v = latent_coords.get(i).copied().unwrap_or(0.0);
                    *slot = v.clamp(-2.5, 2.5);
                }

                if let Some(tpl_idx) = template_slice {
                    if let Some(tpl_h) = st.h_vecs.get(tpl_idx) {
                        for i in 0..BOTTLENECK_DIM {
                            let tv = tpl_h.get(i).copied().unwrap_or(0.0);
                            h_vec[i] = (h_vec[i] * 0.65 + tv * 0.35).clamp(-2.5, 2.5);
                        }
                    }
                }

                let mut decoded = st.net.decode_from_latent(&h_vec);
                if !drawn_wave.is_empty() {
                    let n_sketch = drawn_wave.len();
                    for (i, slot) in decoded.iter_mut().enumerate() {
                        let pos = (i as f32 / TILE_DIM.max(1) as f32) * (n_sketch - 1) as f32;
                        let i0 = pos.floor() as usize;
                        let i1 = (i0 + 1).min(n_sketch - 1);
                        let frac = pos - i0 as f32;
                        let sketch_val = drawn_wave[i0] * (1.0 - frac) + drawn_wave[i1] * frac;
                        *slot = (*slot * 0.75 + sketch_val.clamp(-1.0, 1.0) * 0.25).clamp(-1.0, 1.0);
                    }
                }

                let preview = build_single_wave_preview(&decoded, WAVE_PREVIEW_SAMPLES);
                let peak = h_vec.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
                let new_idx = st.net_slices.len();

                st.h_vecs.push(h_vec.clone());
                st.net_slices.push(decoded.clone());
                st.seq.push(decoded);
                st.peaks.push(peak);
                st.route_custom.push(new_idx);
                st.h_vecs_json = json_f32_matrix(&st.h_vecs);

                let mut previews_json = st.wave_previews_json.trim().to_string();
                let preview_json = json_f32_array(&preview);
                if previews_json.ends_with(']') && previews_json.len() >= 2 {
                    previews_json.pop();
                    if previews_json.trim_end().ends_with('[') {
                        previews_json.push_str(&preview_json);
                    } else {
                        previews_json.push(',');
                        previews_json.push_str(&preview_json);
                    }
                    previews_json.push(']');
                    st.wave_previews_json = previews_json;
                }

                println!(
                    "Neues Slice #{} generiert (path_pts={}, template={:?})",
                    new_idx,
                    path_pairs.len(),
                    template_slice
                );

                let resp = format!(
                    "{{\"slice_index\":{},\"h_vec\":{},\"wave_preview\":{}}}",
                    new_idx,
                    json_f32_array(&h_vec),
                    preview_json
                );
                (resp, "200 OK")
            };
            write_http_response(&mut stream, status, "application/json; charset=utf-8", json.as_bytes());
        }
        ("POST", "/api/walk") => {
            let default_steps = neighbor_walk_steps_for_clip_seconds(CLIP_SECONDS);
            let max_steps = default_steps.max(96);
            let body_str = String::from_utf8_lossy(&body);
            let mix = extract_json_f32(&body_str, "feedback_mix", 0.0).clamp(0.0, 1.0);
            let rank = extract_json_usize(&body_str, "rank", 1).clamp(1, 8);
            let penalty = extract_json_f32(&body_str, "cooldown_penalty", NEIGHBOR_COOLDOWN_PENALTY).clamp(0.0, 2.0);
            let decay = extract_json_f32(&body_str, "cooldown_decay", NEIGHBOR_COOLDOWN_DECAY).clamp(0.0, 0.99);
            let steps = extract_json_usize(&body_str, "steps", default_steps).clamp(4, max_steps);

            let (json, status) = {
                let mut st = state_arc.lock().unwrap();
                let (wav_samples, route) = st.net.rollout_latent_neighbor_walk(
                    &st.seq, &st.h_vecs, steps, rank, NEIGHBOR_SKIP_NATURAL_NEXT, mix, penalty, decay, "custom",
                );
                let out_path = st.work_dir.join(WALK_CUSTOM_PATH);
                if save_wav_mono_pcm16(&out_path, TARGET_SAMPLE_RATE, &wav_samples).is_ok() {
                    st.route_custom = route;
                    st.custom_mix = mix;
                    st.custom_rank = rank;
                    (build_state_json(&st), "200 OK")
                } else {
                    ("{\"error\":\"WAV export failed\"}".to_string(), "500 Internal Server Error")
                }
            };
            write_http_response(&mut stream, status, "application/json; charset=utf-8", json.as_bytes());
        }
        ("GET", p) if p.starts_with("/audio/") => {
            let name = p.trim_start_matches("/audio/");
            if !ALLOWED_AUDIO_FILES.contains(&name) {
                write_http_response(&mut stream, "403 Forbidden", "text/plain", b"Forbidden");
                return;
            }
            let file_path = state_arc.lock().unwrap().work_dir.join(name);
            match fs::read(&file_path) {
                Ok(bytes) => write_http_response(&mut stream, "200 OK", "audio/wav", &bytes),
                Err(_) => write_http_response(&mut stream, "404 Not Found", "text/plain", b"Audio not found"),
            }
        }
        _ => write_http_response(&mut stream, "404 Not Found", "text/plain", b"Not Found"),
    }
}

fn run_http_server(addr: &str, state: ServerState) {
    let listener = TcpListener::bind(addr).expect("HTTP-Server Bind fehlgeschlagen");
    println!("NeuroLoop UI läuft auf http://{}", addr);
    let shared = Arc::new(Mutex::new(state));
    for stream in listener.incoming().flatten() {
        let st = Arc::clone(&shared);
        thread::spawn(move || handle_client(stream, st));
    }
}

fn write_rollout_wav(work_dir: &Path, file_name: &str, samples: &[f32]) {
    save_wav_mono_pcm16(&work_dir.join(file_name), TARGET_SAMPLE_RATE, samples)
        .unwrap_or_else(|e| panic!("WAV-Export {} fehlgeschlagen: {}", file_name, e));
}

fn main() {
    let mut skip_train = false;
    let mut positional: Vec<String> = Vec::new();
    for arg in env::args().skip(1) {
        if arg == "--skip-train" {
            skip_train = true;
        } else {
            positional.push(arg);
        }
    }

    let mut args = positional.into_iter();
    let wav_path = args.next().unwrap_or_else(|| {
        eprintln!(
            "Usage: <prog> <data.wav> [start_sec=29.0] [horizon_k=1] [epochs=50000] [lr_start=0.001] [lr_end=0.00001] [--skip-train]"
        );
        std::process::exit(2);
    });
    let start_sec: f32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_START_SECOND);
    let horizon: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_HORIZON).max(1);
    let epochs: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_EPOCHS);
    let lr_start: f32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_LR_START);
    let lr_end: f32 = args
        .next()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_LR_END)
        .clamp(0.0, lr_start);

    let work_dir = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let wav = load_wav_mono(Path::new(&wav_path)).expect("WAV laden fehlgeschlagen");
    let song = resample_linear(&wav.samples, wav.sample_rate, TARGET_SAMPLE_RATE);
    let raw = extract_segment(&song, TARGET_SAMPLE_RATE, start_sec);
    let seq = make_tensor_sequence(&raw);
    let wave_previews = build_wave_previews(&seq, WAVE_PREVIEW_SAMPLES);
    let wave_previews_json = json_f32_matrix(&wave_previews);

    let mut net = Net::new(0x2026_1221);
    let weights_file = work_dir.join(WEIGHTS_PATH);
    if weights_file.exists() {
        load_weights_bin(&weights_file, &mut net).expect("weights.bin laden fehlgeschlagen");
        println!("Gewichte geladen aus {}", weights_file.display());
    }
    let mut adam = AdamState::new(&net);

    net.print_summary(horizon);
    println!("Sequenz: T={} x ({}, {}) | k={} | lr={:.2e}->{:.2e}", seq.len(), GRID_H, GRID_W, horizon, lr_start, lr_end);

    let effective_epochs = if skip_train { 0 } else { epochs };
    if skip_train && !weights_file.exists() {
        eprintln!(
            "Warnung: --skip-train gesetzt, aber {} existiert nicht; nutze uninitialisierte Gewichte.",
            weights_file.display()
        );
    }

    let mut last_caches = Vec::new();
    let mut last_mse = 0.0_f32;
    let mut last_cos2 = 0.0_f32;

    if effective_epochs == 0 {
        let caches = net.forward_sequence(&seq);
        let (mse, mean_cos_sq, _) = net.train_mse(&seq, &caches, horizon);
        println!("Training uebersprungen (--skip-train) | mse {:.2e} | cos2={:.3}", mse, mean_cos_sq);
        last_caches = caches;
        last_mse = mse;
        last_cos2 = mean_cos_sq;
    } else {
        for ep in 0..effective_epochs {
            let lr = lr_cosine_decay(ep, effective_epochs, lr_start, lr_end);
            let caches = net.forward_sequence(&seq);
            let (mse, mean_cos_sq, grads) = net.train_mse(&seq, &caches, horizon);
            net.apply_adam(&grads, &mut adam, lr);
            if ep == 0 || (ep + 1) % 25 == 0 || ep + 1 == effective_epochs {
                print_epoch_stats(ep, mse, lr, mean_cos_sq, &caches, &net);
            }
            if SAVE_WEIGHTS_EVERY_N_STEPS > 0 && ((ep + 1) % SAVE_WEIGHTS_EVERY_N_STEPS == 0 || ep + 1 == effective_epochs) {
                save_weights_bin(&weights_file, &net).expect("weights.bin speichern fehlgeschlagen");
            }
            last_caches = caches;
            last_mse = mse;
            last_cos2 = mean_cos_sq;
        }
    }

    save_latent_wave_bmp_tiles(&work_dir.join(LATENT_BMP_PATH), &last_caches).expect("Latent-BMP fehlgeschlagen");

    let net_slices: Vec<Vec<f32>> = last_caches
        .iter()
        .map(|c| c.pred.iter().map(|&v| if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 }).collect())
        .collect();
    let h_vecs: Vec<Vec<f32>> = last_caches.iter().map(|c| c.h_vec.clone()).collect();
    let h_vecs_json = json_f32_matrix(&h_vecs);

    let walk_steps = neighbor_walk_steps_for_clip_seconds(CLIP_SECONDS);
    let (walk_fb25_raw, route_fb25) = net.rollout_latent_neighbor_walk(
        &seq, &h_vecs, walk_steps, NEIGHBOR_RANK, NEIGHBOR_SKIP_NATURAL_NEXT,
        0.25, NEIGHBOR_COOLDOWN_PENALTY, NEIGHBOR_COOLDOWN_DECAY, "fb25",
    );
    let (walk_nofb_raw, route_nofb) = net.rollout_latent_neighbor_walk(
        &seq, &h_vecs, walk_steps, NEIGHBOR_RANK, NEIGHBOR_SKIP_NATURAL_NEXT,
        0.0, NEIGHBOR_COOLDOWN_PENALTY, NEIGHBOR_COOLDOWN_DECAY, "nofb",
    );
    let (walk_fb70_raw, route_fb70) = net.rollout_latent_neighbor_walk(
        &seq, &h_vecs, walk_steps, NEIGHBOR_RANK, NEIGHBOR_SKIP_NATURAL_NEXT,
        NEIGHBOR_FEEDBACK_MIX, NEIGHBOR_COOLDOWN_PENALTY, NEIGHBOR_COOLDOWN_DECAY, "fb70",
    );

    let rollout_raw = net.rollout_autoregressive(&seq[0], seq.len());
    let multi_raw = net.rollout_all_starts_concat(&seq, CLIP_SAMPLES / TILE_DIM);
    let morph_raw = net.rollout_latent_morph_sharp(&last_caches, &MORPH_ORDER, MORPH_SUBSTEPS);

    thread::scope(|s| {
        let wd = &work_dir;
        s.spawn(|| write_rollout_wav(wd, ROLLOUT_PATH, &rollout_raw));
        s.spawn(|| write_rollout_wav(wd, MULTI_ROLLOUT_PATH, &multi_raw));
        s.spawn(|| write_rollout_wav(wd, MORPH_ROLLOUT_PATH, &morph_raw));
        s.spawn(|| write_rollout_wav(wd, WALK_FB25_PATH, &walk_fb25_raw));
        s.spawn(|| write_rollout_wav(wd, WALK_NOFB_PATH, &walk_nofb_raw));
        s.spawn(|| write_rollout_wav(wd, WALK_FB70_PATH, &walk_fb70_raw));
        s.spawn(|| write_rollout_wav(wd, WALK_CUSTOM_PATH, &walk_fb70_raw));
    });

    let peaks: Vec<f32> = h_vecs.iter().map(|h| h.iter().map(|v| v.abs()).fold(0.0_f32, f32::max)).collect();
    let f_gate_avg = last_caches.iter().map(|c| c.f_gate.iter().sum::<f32>() / BOTTLENECK_DIM as f32).sum::<f32>()
        / last_caches.len().max(1) as f32;

    let addr = env::var("NEUROLOOP_ADDR").unwrap_or_else(|_| DEFAULT_SERVER_ADDR.to_string());
    let state = ServerState {
        mse: last_mse,
        cos2: last_cos2,
        f_gate: f_gate_avg,
        seq,
        net_slices,
        wave_previews_json,
        h_vecs,
        h_vecs_json,
        peaks,
        route_fb25,
        route_nofb,
        route_custom: route_fb70.clone(),
        route_fb70,
        custom_mix: NEIGHBOR_FEEDBACK_MIX,
        custom_rank: NEIGHBOR_RANK,
        net: Arc::new(net),
        work_dir,
    };
    run_http_server(&addr, state);
}

