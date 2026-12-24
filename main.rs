use std::env;
use std::f32::consts::PI;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;

const TARGET_SAMPLE_RATE: usize = 16_384;
const EXPORT_SAMPLE_RATE: u32 = 16_384;

const BOTTLENECK_H: usize = 8;
const BOTTLENECK_W: usize = 8;
const BOTTLENECK_DIM: usize = BOTTLENECK_H * BOTTLENECK_W;

const WAVE_GRID_W: usize = 16;
const WAVE_GRID_H: usize = 16;
const WAVE_PREVIEW_SAMPLES: usize = WAVE_GRID_W * WAVE_GRID_H;

const ENERGY_BALANCE_WEIGHT: f32 = 1.0e-8;
const LATENT_NORM_WEIGHT: f32 = 1.0e-8;
const TARGET_LATENT_NORM: f32 = 1.5;

const LATENT_JITTER_STD: f32 = 0.04;
const MIXUP_WEIGHT: f32 = 0.25;

const MORPH_SUBSTEPS: usize = 8;

const NEIGHBOR_RANK: usize = 1;
const NEIGHBOR_SKIP_NATURAL_NEXT: bool = true;
const NEIGHBOR_FEEDBACK_MIX: f32 = 0.70;
const NEIGHBOR_COOLDOWN_PENALTY: f32 = 0.35;
const NEIGHBOR_COOLDOWN_DECAY: f32 = 0.70;

const DEFAULT_HORIZON: usize = 1;
const DEFAULT_EPOCHS: usize = 1000000;
const DEFAULT_LR_START: f32 = 0.001;
const DEFAULT_LR_END: f32 = 0.0001;

const WEIGHTS_PATH: &str = "weights.bin";
const SAVE_WEIGHTS_EVERY_N_STEPS: usize = 250;
const WEIGHTS_MAGIC: &[u8; 8] = b"NLPTANH2";

const GEMM_TILE_M: usize = 8;
const GEMM_TILE_N: usize = 64;
const GEMM_TILE_K: usize = 64;

const ROLLOUT_PATH: &str = "rollout.wav";
const MULTI_ROLLOUT_PATH: &str = "rollout_all5.wav";
const MORPH_ROLLOUT_PATH: &str = "rollout_latent_morph.wav";
const WALK_FB25_PATH: &str = "rollout_latent_walk.wav";
const WALK_NOFB_PATH: &str = "rollout_latent_walk_nofb.wav";
const WALK_FB70_PATH: &str = "rollout_latent_walk_fb70.wav";
const WALK_CUSTOM_PATH: &str = "rollout_latent_walk_custom.wav";
const LATENT_BMP_PATH: &str = "latent.bmp";
const LATENT_CLOUD_3D_BMP_PATH: &str = "latent_cloud_3d.bmp";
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

#[derive(Clone, Debug)]
struct SliceSpec {
    name: String,
    start_sec: f32,
    end_sec: f32,
}

impl SliceSpec {
    fn duration_sec(&self) -> f32 {
        (self.end_sec - self.start_sec).max(0.0)
    }

    fn len_samples(&self) -> usize {
        ((self.duration_sec() * TARGET_SAMPLE_RATE as f32).round() as usize).max(1)
    }
}

fn parse_slices_json(path: &Path) -> io::Result<Vec<SliceSpec>> {
    let raw = fs::read_to_string(path)?;
    let bytes = raw.as_bytes();
    let mut i = 0usize;

    let skip_ws = |idx: &mut usize, b: &[u8]| {
        while *idx < b.len() && b[*idx].is_ascii_whitespace() {
            *idx += 1;
        }
    };

    let parse_string = |idx: &mut usize, b: &[u8]| -> Result<String, String> {
        skip_ws(idx, b);
        if *idx >= b.len() || b[*idx] != b'"' {
            return Err("Erwarte '\"' fuer Slice-Key".to_string());
        }
        *idx += 1;
        let start = *idx;
        while *idx < b.len() && b[*idx] != b'"' {
            if b[*idx] == b'\\' {
                *idx += 1;
            }
            *idx += 1;
        }
        if *idx >= b.len() {
            return Err("Unabgeschlossener String in slices.json".to_string());
        }
        let s = String::from_utf8_lossy(&b[start..*idx]).to_string();
        *idx += 1;
        Ok(s)
    };

    let parse_number = |idx: &mut usize, b: &[u8]| -> Result<f32, String> {
        skip_ws(idx, b);
        let start = *idx;
        while *idx < b.len()
            && (b[*idx].is_ascii_digit()
                || b[*idx] == b'-'
                || b[*idx] == b'+'
                || b[*idx] == b'.'
                || b[*idx] == b'e'
                || b[*idx] == b'E')
        {
            *idx += 1;
        }
        let txt = std::str::from_utf8(&b[start..*idx]).map_err(|e| e.to_string())?;
        let val = txt
            .trim()
            .parse::<f32>()
            .map_err(|_| format!("Ungueltige Zahl in slices.json: '{}'", txt))?;
        if !val.is_finite() {
            return Err("Nicht-endliche Zahl in slices.json".to_string());
        }
        Ok(val)
    };

    skip_ws(&mut i, bytes);
    if i >= bytes.len() || bytes[i] != b'{' {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "slices.json muss ein JSON-Objekt {...} sein",
        ));
    }
    i += 1;

    let mut entries: Vec<(Option<usize>, SliceSpec)> = Vec::new();
    loop {
        skip_ws(&mut i, bytes);
        if i < bytes.len() && bytes[i] == b'}' {
            break;
        }
        let key = parse_string(&mut i, bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        skip_ws(&mut i, bytes);
        if i >= bytes.len() || bytes[i] != b':' {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Erwarte ':' nach Key '{}'", key),
            ));
        }
        i += 1;
        skip_ws(&mut i, bytes);
        if i >= bytes.len() || bytes[i] != b'[' {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Erwarte '[start, end]' fuer '{}'", key),
            ));
        }
        i += 1;
        let start_sec = parse_number(&mut i, bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        skip_ws(&mut i, bytes);
        if i >= bytes.len() || bytes[i] != b',' {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Erwarte ',' in Slice '{}'", key),
            ));
        }
        i += 1;
        let end_sec = parse_number(&mut i, bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        skip_ws(&mut i, bytes);
        if i >= bytes.len() || bytes[i] != b']' {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Erwarte ']' in Slice '{}'", key),
            ));
        }
        i += 1;

        if start_sec < 0.0 || end_sec <= start_sec {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Ungueltiger Zeitbereich fuer '{}': [{}, {}]",
                    key, start_sec, end_sec
                ),
            ));
        }

        let slice_num = key
            .strip_prefix("slice_")
            .and_then(|rest| rest.parse::<usize>().ok());

        entries.push((
            slice_num,
            SliceSpec {
                name: key,
                start_sec,
                end_sec,
            },
        ));

        skip_ws(&mut i, bytes);
        if i < bytes.len() && bytes[i] == b',' {
            i += 1;
            continue;
        } else if i < bytes.len() && bytes[i] == b'}' {
            break;
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Unerwartetes Zeichen in slices.json",
            ));
        }
    }

    if entries.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "slices.json enthaelt keine Slices",
        ));
    }

    entries.sort_by(|a, b| match (a.0, b.0) {
        (Some(na), Some(nb)) => na.cmp(&nb),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.1.name.cmp(&b.1.name),
    });

    Ok(entries.into_iter().map(|(_, s)| s).collect())
}

fn len_feature_from_samples(len_samples: usize) -> f32 {
    let ref_len = TARGET_SAMPLE_RATE.max(1) as f32;
    ((len_samples.max(1) as f32) / ref_len).ln().clamp(-2.0, 2.0)
}

fn pack_dense_window(samples: &[f32], len_samples: usize, max_slice_samples: usize) -> Vec<f32> {
    let enc_in_dim = max_slice_samples + 1;
    let mut x = vec![0.0_f32; enc_in_dim];
    let n = len_samples.min(samples.len()).min(max_slice_samples);
    for i in 0..n {
        x[i] = if samples[i].is_finite() {
            samples[i].clamp(-1.0, 1.0)
        } else {
            0.0
        };
    }
    x[max_slice_samples] = len_feature_from_samples(n.max(1));
    x
}

fn gemm_nn_acc(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for i0 in (0..m).step_by(GEMM_TILE_M) {
        let i_max = (i0 + GEMM_TILE_M).min(m);
        for p0 in (0..k).step_by(GEMM_TILE_K) {
            let p_max = (p0 + GEMM_TILE_K).min(k);
            for j0 in (0..n).step_by(GEMM_TILE_N) {
                let j_max = (j0 + GEMM_TILE_N).min(n);
                for i in i0..i_max {
                    let a_row = &a[i * k..i * k + k];
                    let c_row = &mut c[i * n..i * n + n];
                    for p in p0..p_max {
                        let a_ip = a_row[p];
                        let b_row = &b[p * n..p * n + n];
                        for j in j0..j_max {
                            c_row[j] += a_ip * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

fn gemm_nt_acc(m: usize, n: usize, k: usize, a: &[f32], b_nk: &[f32], c: &mut [f32]) {
    for i0 in (0..m).step_by(GEMM_TILE_M) {
        let i_max = (i0 + GEMM_TILE_M).min(m);
        for j0 in (0..n).step_by(GEMM_TILE_N) {
            let j_max = (j0 + GEMM_TILE_N).min(n);
            for i in i0..i_max {
                let a_row = &a[i * k..i * k + k];
                let c_row = &mut c[i * n..i * n + n];
                for j in j0..j_max {
                    let b_row = &b_nk[j * k..j * k + k];
                    let mut sum = c_row[j];
                    for p in 0..k {
                        sum += a_row[p] * b_row[p];
                    }
                    c_row[j] = sum;
                }
            }
        }
    }
}

fn gemm_tn_acc(m: usize, n: usize, k: usize, a_mk: &[f32], b_kn: &[f32], c: &mut [f32]) {
    for i0 in (0..m).step_by(GEMM_TILE_M) {
        let i_max = (i0 + GEMM_TILE_M).min(m);
        for p0 in (0..k).step_by(GEMM_TILE_K) {
            let p_max = (p0 + GEMM_TILE_K).min(k);
            for j0 in (0..n).step_by(GEMM_TILE_N) {
                let j_max = (j0 + GEMM_TILE_N).min(n);
                for p in p0..p_max {
                    let b_row = &b_kn[p * n..p * n + n];
                    for i in i0..i_max {
                        let a_ip = a_mk[i * k + p];
                        let c_row = &mut c[i * n..i * n + n];
                        for j in j0..j_max {
                            c_row[j] += a_ip * b_row[j];
                        }
                    }
                }
            }
        }
    }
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
        w.write_all(&(net.enc.in_dim as u32).to_le_bytes())?;
        w.write_all(&(BOTTLENECK_DIM as u32).to_le_bytes())?;
        w.write_all(&(net.dec.out_dim as u32).to_le_bytes())?;
        for l in [&net.enc, &net.dec] {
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
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Ungueltiger weights.bin-Header (NLPTANH2 erwartet)",
        ));
    }
    let mut dim_buf = [0u8; 4];
    r.read_exact(&mut dim_buf)?;
    let enc_in = u32::from_le_bytes(dim_buf) as usize;
    r.read_exact(&mut dim_buf)?;
    let bn_dim = u32::from_le_bytes(dim_buf) as usize;
    r.read_exact(&mut dim_buf)?;
    let dec_out = u32::from_le_bytes(dim_buf) as usize;
    if enc_in != net.enc.in_dim || bn_dim != BOTTLENECK_DIM || dec_out != net.dec.out_dim {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Dimensionen passen nicht: Datei {}x{}x{}, Netz {}x{}x{}",
                enc_in, bn_dim, dec_out, net.enc.in_dim, BOTTLENECK_DIM, net.dec.out_dim
            ),
        ));
    }
    for l in [&mut net.enc, &mut net.dec] {
        l.w = read_f32_vec(&mut r, l.w.len())?;
        l.b = read_f32_vec(&mut r, l.b.len())?;
    }
    Ok(())
}

#[derive(Clone)]
struct ServerState {
    mse: f32,
    cos2: f32,
    latent_norm: f32,
    song: Vec<f32>,
    seq: Vec<Vec<f32>>,
    lengths: Vec<usize>,
    slice_starts_sec: Vec<f32>,
    slice_starts_samples: Vec<usize>,
    max_slice_samples: usize,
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

fn draw_line_rgb(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    x0: isize,
    y0: isize,
    x1: isize,
    y1: isize,
    col: [u8; 3],
) {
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

fn draw_filled_circle_rgb(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    cx: isize,
    cy: isize,
    radius: isize,
    col: [u8; 3],
) {
    let r2 = radius * radius;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if dx * dx + dy * dy <= r2 {
                put_pixel_rgb(rgb, width, height, cx + dx, cy + dy, col);
            }
        }
    }
}

fn project_latent_3d_cloud_for_slice(h_vec: &[f32], slice_idx: usize) -> Vec<[f32; 3]> {
    if h_vec.is_empty() {
        return vec![[0.0, 0.0, 0.0]];
    }

    let h: Vec<f32> = h_vec
        .iter()
        .map(|v| if v.is_finite() { v.clamp(-4.0, 4.0) } else { 0.0 })
        .collect();

    let mut pts = Vec::new();
    let patch_count = 8usize;
    let step = (h.len() / patch_count).max(1);
    for p in 0..patch_count {
        let start = (p * step).min(h.len().saturating_sub(1));
        let end = (start + step).min(h.len());
        let win = &h[start..end];
        let third = (win.len() / 3).max(1);

        let avg = |s: &[f32]| -> f32 {
            if s.is_empty() { 0.0 } else { s.iter().sum::<f32>() / s.len() as f32 }
        };

        let x = avg(&win[..third.min(win.len())]);
        let y = avg(&win[third.min(win.len())..(2 * third).min(win.len())]);
        let z = avg(&win[(2 * third).min(win.len())..]);
        pts.push([x, y, z]);
    }

    let center = pts.iter().fold([0.0_f32; 3], |acc, p| [acc[0] + p[0], acc[1] + p[1], acc[2] + p[2]]);
    let inv = 1.0 / pts.len().max(1) as f32;
    let c = [center[0] * inv, center[1] * inv, center[2] * inv];

    let mut rng: u32 = 0x9E37_79B9_u32.wrapping_add((slice_idx as u32 + 1) * 0x85EB_CA6B);
    for _ in 0..10 {
        let dx = sym_uniform(&mut rng, 0.14);
        let dy = sym_uniform(&mut rng, 0.14);
        let dz = sym_uniform(&mut rng, 0.14);
        pts.push([c[0] + dx, c[1] + dy, c[2] + dz]);
    }

    pts
}

fn save_latent_cloud_3d_bmp(path: &Path, h_vecs: &[Vec<f32>], lengths: &[usize], max_slice_samples: usize) -> io::Result<()> {
    let width = 768usize;
    let height = 576usize;
    let mut rgb = vec![14u8; width * height * 3];

    if h_vecs.is_empty() {
        return save_bmp_rgb(path, width, height, &rgb);
    }

    let clouds: Vec<Vec<[f32; 3]>> = h_vecs
        .iter()
        .enumerate()
        .map(|(i, h)| project_latent_3d_cloud_for_slice(h, i))
        .collect();

    let max_abs = clouds
        .iter()
        .flat_map(|cloud| cloud.iter().flat_map(|p| p.iter()))
        .map(|v| v.abs())
        .fold(0.0_f32, f32::max)
        .max(1e-4);

    let yaw = 0.62_f32;
    let pitch = 0.42_f32;
    let (cy, sy) = (yaw.cos(), yaw.sin());
    let (cp, sp) = (pitch.cos(), pitch.sin());
    let scale = 190.0_f32 / max_abs;
    let cx = (width / 2) as f32;
    let cy_screen = (height / 2) as f32;

    let project_screen = |p: [f32; 3]| -> (isize, isize, f32) {
        let x0 = p[0] * cy - p[2] * sy;
        let z0 = p[0] * sy + p[2] * cy;
        let y1 = p[1] * cp - z0 * sp;
        let z1 = p[1] * sp + z0 * cp;
        let sx = (cx + x0 * scale).round() as isize;
        let sy_px = (cy_screen - y1 * scale).round() as isize;
        (sx, sy_px, z1)
    };

    let axis_len = max_abs * 1.15;
    let origin = project_screen([0.0, 0.0, 0.0]);
    for (vec_end, col) in [
        ([axis_len, 0.0, 0.0], [180u8, 65u8, 65u8]),
        ([0.0, axis_len, 0.0], [65u8, 180u8, 95u8]),
        ([0.0, 0.0, axis_len], [75u8, 130u8, 220u8]),
    ] {
        let end = project_screen(vec_end);
        draw_line_rgb(&mut rgb, width, height, origin.0, origin.1, end.0, end.1, col);
    }

    let palette: [[u8; 3]; 5] = [
        [255, 165, 80],
        [110, 195, 255],
        [140, 235, 150],
        [235, 135, 175],
        [220, 210, 110],
    ];

    struct DrawPt {
        depth: f32,
        sx: isize,
        sy: isize,
        radius: isize,
        col: [u8; 3],
        outline: bool,
    }
    let mut draw_pts: Vec<DrawPt> = Vec::new();
    let denom = max_slice_samples.max(1) as f32;

    for (s_idx, cloud) in clouds.iter().enumerate() {
        let base_col = palette[s_idx % palette.len()];
        let len_samples = lengths.get(s_idx).copied().unwrap_or(TARGET_SAMPLE_RATE) as f32;
        let base_r = (3.0 + (len_samples / denom) * 3.0).round() as isize;

        let mut prev_proj: Option<(isize, isize)> = None;
        for (p_idx, &pt) in cloud.iter().enumerate() {
            let (sx, sy_px, depth) = project_screen(pt);
            let is_patch = p_idx < 8;

            if is_patch {
                if let Some((px, py)) = prev_proj {
                    let edge_col = [base_col[0] / 3, base_col[1] / 3, base_col[2] / 3];
                    draw_line_rgb(&mut rgb, width, height, px, py, sx, sy_px, edge_col);
                }
                prev_proj = Some((sx, sy_px));
            }

            let depth_t = ((depth / (max_abs * 1.4).max(1e-4)) * 0.5 + 0.5).clamp(0.0, 1.0);
            let shade = 0.55 + 0.45 * depth_t;
            let col = [
                (base_col[0] as f32 * shade).clamp(0.0, 255.0) as u8,
                (base_col[1] as f32 * shade).clamp(0.0, 255.0) as u8,
                (base_col[2] as f32 * shade).clamp(0.0, 255.0) as u8,
            ];

            draw_pts.push(DrawPt {
                depth,
                sx,
                sy: sy_px,
                radius: if is_patch { base_r } else { (base_r - 1).max(2) },
                col,
                outline: p_idx == 0,
            });
        }
    }

    let centers: Vec<(isize, isize)> = clouds
        .iter()
        .map(|cloud| {
            let n = cloud.len().max(1) as f32;
            let sum = cloud.iter().fold([0.0_f32; 3], |a, p| [a[0] + p[0], a[1] + p[1], a[2] + p[2]]);
            let (sx, sy_px, _) = project_screen([sum[0] / n, sum[1] / n, sum[2] / n]);
            (sx, sy_px)
        })
        .collect();
    for i in 1..centers.len() {
        draw_line_rgb(&mut rgb, width, height, centers[i - 1].0, centers[i - 1].1, centers[i].0, centers[i].1, [110, 120, 140]);
    }

    draw_pts.sort_by(|a, b| a.depth.partial_cmp(&b.depth).unwrap_or(std::cmp::Ordering::Equal));
    for pt in draw_pts {
        if pt.outline {
            draw_filled_circle_rgb(&mut rgb, width, height, pt.sx, pt.sy, pt.radius + 2, [245, 248, 255]);
        }
        draw_filled_circle_rgb(&mut rgb, width, height, pt.sx, pt.sy, pt.radius, pt.col);
    }

    save_bmp_rgb(path, width, height, &rgb)
}

fn save_latent_wave_bmp_tiles(path: &Path, h_vecs: &[Vec<f32>]) -> io::Result<()> {
    let slices = h_vecs.len().min(12).max(1);
    let (cols, rows, tile_w, tile_h, gap, pad_in) = (4usize, 3usize, 128usize, 64usize, 6usize, 4usize);
    let width = cols * (tile_w + gap) + gap;
    let height = rows * (tile_h + gap) + gap;

    let mut max_abs = 0.0_f32;
    let mut per_frame_max = Vec::with_capacity(slices);
    for h in h_vecs.iter().take(slices) {
        let fmax = h.iter().filter(|v| v.is_finite()).map(|v| v.abs()).fold(0.0_f32, f32::max);
        max_abs = max_abs.max(fmax);
        per_frame_max.push(fmax);
    }
    if max_abs < 1e-6 {
        max_abs = 1.0;
    }

    println!("Latent-Peak-Max (global={:.3}): {:?}", max_abs, per_frame_max);

    let mut rgb = vec![18u8; width * height * 3];
    let (bg_tile, border_col, zero_col, wave_col, peak_col) = (
        [28u8, 30u8, 36u8],
        [65u8, 72u8, 84u8],
        [52u8, 58u8, 68u8],
        [90u8, 215u8, 255u8],
        [255u8, 185u8, 80u8],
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

        let h_vec = &h_vecs[s];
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

fn build_slices_from_song(song: &[f32], sr: usize, specs: &[SliceSpec]) -> (Vec<Vec<f32>>, Vec<usize>, usize) {
    let lengths: Vec<usize> = specs.iter().map(|s| s.len_samples()).collect();
    let max_slice_samples = lengths.iter().copied().max().unwrap_or(1).max(1);
    let mut seq = Vec::with_capacity(specs.len());

    for (spec, &len) in specs.iter().zip(lengths.iter()) {
        if song.is_empty() {
            seq.push(pack_dense_window(&[], len, max_slice_samples));
            continue;
        }
        let start = (spec.start_sec * sr as f32).round().max(0.0) as usize;
        let slice_samples: Vec<f32> = (0..len)
            .map(|i| song[(start + i) % song.len()].clamp(-1.0, 1.0))
            .collect();
        seq.push(pack_dense_window(&slice_samples, len, max_slice_samples));
    }

    (seq, lengths, max_slice_samples)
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

fn build_wave_previews(seq: &[Vec<f32>], lengths: &[usize], max_slice_samples: usize, out_len: usize) -> Vec<Vec<f32>> {
    seq.iter()
        .enumerate()
        .map(|(i, x)| {
            let len = lengths.get(i).copied().unwrap_or(max_slice_samples).min(x.len());
            build_single_wave_preview(&x[..len], out_len)
        })
        .collect()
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
fn tanh_act(x: f32) -> f32 {
    x.tanh()
}

#[inline]
fn tanh_deriv(h: f32) -> f32 {
    (1.0 - h * h).max(0.0)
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
        let lim = (1.0_f32 / in_dim.max(1) as f32).sqrt();
        let w = (0..out_dim * in_dim).map(|_| sym_uniform(rng, lim)).collect();
        Self { w, b: vec![init_bias; out_dim], in_dim, out_dim }
    }

    fn forward_batch(&self, x_batch: &[f32], batch_t: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; batch_t * self.out_dim];
        for t in 0..batch_t {
            out[t * self.out_dim..(t + 1) * self.out_dim].copy_from_slice(&self.b);
        }
        gemm_nt_acc(batch_t, self.out_dim, self.in_dim, x_batch, &self.w, &mut out);
        out
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
        self.forward_batch(x, 1)
    }

    fn positive_weight_count(&self) -> usize {
        self.w.iter().filter(|&&v| v > 0.0).count()
    }
}

struct Net {
    enc: Linear,
    dec: Linear,
    max_slice_samples: usize,
    enc_in_dim: usize,
}

struct GemmBatchCache {
    t_len: usize,
    max_len: usize,
    lengths: Vec<usize>,
    z_mat: Vec<f32>,
    target_mat: Vec<f32>,
    h_pre: Vec<f32>,
    h_vec: Vec<f32>,
    h_dec: Vec<f32>,
    pred: Vec<f32>,
}

struct Grads {
    d_enc_w: Vec<f32>,
    d_enc_b: Vec<f32>,
    d_dec_w: Vec<f32>,
    d_dec_b: Vec<f32>,
}

impl Grads {
    fn new(m: &Net) -> Self {
        Self {
            d_enc_w: vec![0.0; m.enc.w.len()],
            d_enc_b: vec![0.0; m.enc.b.len()],
            d_dec_w: vec![0.0; m.dec.w.len()],
            d_dec_b: vec![0.0; m.dec.b.len()],
        }
    }

    fn scale(&mut self, scale: f32) {
        for s in [&mut self.d_enc_w, &mut self.d_enc_b, &mut self.d_dec_w, &mut self.d_dec_b] {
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
    dec_w: AdamSlot,
    dec_b: AdamSlot,
}

impl AdamState {
    fn new(m: &Net) -> Self {
        Self {
            enc_w: AdamSlot::new(m.enc.w.len()),
            enc_b: AdamSlot::new(m.enc.b.len()),
            dec_w: AdamSlot::new(m.dec.w.len()),
            dec_b: AdamSlot::new(m.dec.b.len()),
        }
    }
}

impl Net {
    fn new(seed: u32, max_slice_samples: usize) -> Self {
        let max_len = max_slice_samples.max(1);
        let enc_in_dim = max_len + 1;
        let mut rng = seed;
        Self {
            enc: Linear::new(enc_in_dim, BOTTLENECK_DIM, &mut rng, 0.0),
            dec: Linear::new(BOTTLENECK_DIM, max_len, &mut rng, 0.0),
            max_slice_samples: max_len,
            enc_in_dim,
        }
    }

    fn total_params(&self) -> usize {
        self.enc.w.len() + self.enc.b.len() + self.dec.w.len() + self.dec.b.len()
    }

    fn positive_weight_counts(&self) -> (usize, usize) {
        let pos = self.enc.positive_weight_count() + self.dec.positive_weight_count();
        let total = self.enc.w.len() + self.dec.w.len();
        (pos, total)
    }

    fn print_summary(&self, horizon: usize, slices: &[SliceSpec]) {
        let secs: Vec<String> = slices.iter().map(|s| format!("{:.2}", s.duration_sec())).collect();
        println!(
            "Architektur: GEMM-FF slices.json([{}]) -> dense_in({}) -> ({},{},Z_n) -> tanh -> linear-out -> mixup+jitter+norm (k={})",
            secs.join(", "),
            self.enc_in_dim,
            BOTTLENECK_H,
            BOTTLENECK_W,
            horizon
        );
        println!("Parameter gesamt: {}", self.total_params());
    }

    fn decode_from_latent(&self, h_vec: &[f32], target_len: usize) -> Vec<f32> {
        let mut h = vec![0.0_f32; BOTTLENECK_DIM];
        for i in 0..BOTTLENECK_DIM {
            let v = h_vec.get(i).copied().unwrap_or(0.0);
            h[i] = if v.is_finite() { v.clamp(-4.0, 4.0) } else { 0.0 };
        }
        let n = target_len.min(self.max_slice_samples);
        self.dec
            .forward(&h)
            .into_iter()
            .take(n)
            .map(|v| if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 })
            .collect()
    }

    fn build_padded_batch(&self, seq: &[Vec<f32>], lengths: &[usize]) -> (Vec<f32>, Vec<f32>, Vec<usize>, usize) {
        let t_len = seq.len();
        let max_len = lengths
            .iter()
            .copied()
            .max()
            .unwrap_or(self.max_slice_samples)
            .min(self.max_slice_samples)
            .max(1);

        let mut z_mat = vec![0.0_f32; t_len * self.enc_in_dim];
        let mut target_mat = vec![0.0_f32; t_len * max_len];
        let mut norm_lengths = Vec::with_capacity(t_len);

        for t in 0..t_len {
            let raw_len = lengths.get(t).copied().unwrap_or(self.max_slice_samples).min(max_len);
            norm_lengths.push(raw_len);
            let z_src = &seq[t];
            let copy_z = z_src.len().min(self.enc_in_dim);
            z_mat[t * self.enc_in_dim..t * self.enc_in_dim + copy_z].copy_from_slice(&z_src[..copy_z]);
            let copy_t = raw_len.min(z_src.len());
            target_mat[t * max_len..t * max_len + copy_t].copy_from_slice(&z_src[..copy_t]);
        }

        (z_mat, target_mat, norm_lengths, max_len)
    }

    fn forward_gemm_batch(
        &self,
        seq: &[Vec<f32>],
        lengths: &[usize],
        jitter_std: f32,
        seed: u32,
    ) -> GemmBatchCache {
        let t_len = seq.len();
        let (z_mat, target_mat, norm_lengths, max_len) = self.build_padded_batch(seq, lengths);
        if t_len == 0 {
            return GemmBatchCache {
                t_len: 0,
                max_len: 0,
                lengths: Vec::new(),
                z_mat,
                target_mat,
                h_pre: Vec::new(),
                h_vec: Vec::new(),
                h_dec: Vec::new(),
                pred: Vec::new(),
            };
        }

        let h_pre = self.enc.forward_batch(&z_mat, t_len);
        let h_vec: Vec<f32> = h_pre.iter().map(|&v| tanh_act(v)).collect();
        let mut h_dec = h_vec.clone();
        if jitter_std > 0.0 {
            let mut rng = seed;
            for v in &mut h_dec {
                let u1 = xorshift32(&mut rng).max(1e-6);
                let u2 = xorshift32(&mut rng);
                let n01 = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
                *v += n01 * jitter_std;
            }
        }

        let mut pred = vec![0.0_f32; t_len * max_len];
        for t in 0..t_len {
            pred[t * max_len..(t + 1) * max_len].copy_from_slice(&self.dec.b[..max_len]);
        }
        let dec_w_sub: Vec<f32> = (0..max_len)
            .flat_map(|o| self.dec.w[o * BOTTLENECK_DIM..(o + 1) * BOTTLENECK_DIM].iter().copied())
            .collect();
        gemm_nt_acc(t_len, max_len, BOTTLENECK_DIM, &h_dec, &dec_w_sub, &mut pred);

        GemmBatchCache {
            t_len,
            max_len,
            lengths: norm_lengths,
            z_mat,
            target_mat,
            h_pre,
            h_vec,
            h_dec,
            pred,
        }
    }

    fn h_vecs_from_cache(cache: &GemmBatchCache) -> Vec<Vec<f32>> {
        (0..cache.t_len)
            .map(|t| cache.h_vec[t * BOTTLENECK_DIM..(t + 1) * BOTTLENECK_DIM].to_vec())
            .collect()
    }

    fn slices_from_cache(cache: &GemmBatchCache) -> Vec<Vec<f32>> {
        (0..cache.t_len)
            .map(|t| {
                let len = cache.lengths[t];
                let row = &cache.pred[t * cache.max_len..t * cache.max_len + len];
                row.iter()
                    .map(|&v| if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 })
                    .collect()
            })
            .collect()
    }

    fn rollout_autoregressive(&self, z0: &[f32], lengths: &[usize]) -> Vec<f32> {
        let mut cur_z = z0.to_vec();
        let mut out_m11 = Vec::new();
        for &len in lengths {
            let c = self.forward_gemm_batch(&[cur_z], &[len], 0.0, 0);
            let n = len.min(self.max_slice_samples);
            let mut next_z = vec![0.0_f32; self.enc_in_dim];
            for i in 0..n {
                let raw = c.pred.get(i).copied().unwrap_or(0.0);
                let v = if raw.is_finite() { raw.clamp(-1.0, 1.0) } else { 0.0 };
                out_m11.push(v);
                next_z[i] = v;
            }
            next_z[self.max_slice_samples] = len_feature_from_samples(n.max(1));
            cur_z = next_z;
        }
        out_m11
    }

    fn rollout_latent_morph_sharp(
        &self,
        h_vecs: &[Vec<f32>],
        lengths: &[usize],
        order: &[usize],
        substeps: usize,
    ) -> Vec<f32> {
        if h_vecs.is_empty() || order.is_empty() {
            return Vec::new();
        }
        let n_frames = h_vecs.len();
        let sub = substeps.max(1);
        let mut out_m11 = Vec::new();
        let mut h_morph = vec![0.0_f32; BOTTLENECK_DIM];
        for k in 0..order.len() {
            let ia = order[k] % n_frames;
            let ib = order[(k + 1) % order.len()] % n_frames;
            let ha = &h_vecs[ia];
            let hb = &h_vecs[ib];
            let target_len = lengths.get(ib).copied().unwrap_or(TARGET_SAMPLE_RATE).min(self.max_slice_samples);
            for s in 0..sub {
                let alpha = smoothstep(s as f32 / sub as f32);
                for j in 0..BOTTLENECK_DIM {
                    h_morph[j] = (1.0 - alpha) * ha[j] + alpha * hb[j];
                }
                let pred = self.decode_from_latent(&h_morph, target_len);
                out_m11.extend_from_slice(&pred);
            }
        }
        out_m11
    }

    fn rollout_latent_neighbor_walk(
        &self,
        seq: &[Vec<f32>],
        lengths: &[usize],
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
        let mut cooldown = vec![0.0_f32; n];
        cooldown[0] = 1.0;

        let mut out_m11 = Vec::new();
        let mut route = Vec::with_capacity(steps + 1);
        route.push(cur_idx);

        for _ in 0..steps {
            let c = self.forward_gemm_batch(&[cur_z], &[lengths.get(cur_idx).copied().unwrap_or(TARGET_SAMPLE_RATE)], 0.0, 0);
            let query_h = &c.h_vec[..BOTTLENECK_DIM];
            let next_idx = find_alt_neighbor_idx(
                h_slice,
                cur_idx,
                query_h,
                rank,
                skip_natural_next,
                &cooldown,
                cooldown_penalty,
            );
            let chosen_h = &h_slice[next_idx];
            let target_len = lengths.get(next_idx).copied().unwrap_or(TARGET_SAMPLE_RATE).min(self.max_slice_samples);
            let pred = self.decode_from_latent(chosen_h, target_len);
            let target_z = &seq[next_idx];

            let mut next_z = vec![0.0_f32; self.enc_in_dim];
            for i in 0..target_len {
                let clamped = pred[i];
                out_m11.push(clamped);
                next_z[i] = ((1.0 - mix) * target_z[i] + mix * clamped).clamp(-1.0, 1.0);
            }
            next_z[self.max_slice_samples] = len_feature_from_samples(target_len.max(1));
            cur_z = next_z;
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

    fn rollout_all_starts_concat(&self, seq: &[Vec<f32>], lengths: &[usize]) -> Vec<f32> {
        let mut out = Vec::new();
        for z0 in seq {
            out.extend_from_slice(&self.rollout_autoregressive(z0, lengths));
        }
        out
    }

    fn compute_anti_collapse_dh(&self, cache: &GemmBatchCache) -> (Vec<f32>, f32) {
        let t_len = cache.t_len;
        let mut dh_extra = vec![0.0_f32; t_len * BOTTLENECK_DIM];
        if t_len <= 1 {
            return (dh_extra, 0.0);
        }

        let t_f = t_len as f32;
        let energy_j: Vec<f32> = (0..BOTTLENECK_DIM)
            .map(|j| {
                (0..t_len)
                    .map(|t| {
                        let v = cache.h_vec[t * BOTTLENECK_DIM + j];
                        v * v
                    })
                    .sum::<f32>()
                    / t_f
            })
            .collect();
        let mean_energy = energy_j.iter().sum::<f32>() / BOTTLENECK_DIM as f32;
        let bal_scale = 2.0 * ENERGY_BALANCE_WEIGHT / (t_f * BOTTLENECK_DIM as f32);
        for j in 0..BOTTLENECK_DIM {
            let diff_e = energy_j[j] - mean_energy;
            for t in 0..t_len {
                dh_extra[t * BOTTLENECK_DIM + j] += bal_scale * diff_e * cache.h_vec[t * BOTTLENECK_DIM + j];
            }
        }

        let target_sq = TARGET_LATENT_NORM * TARGET_LATENT_NORM;
        let norm_scale = 2.0 * LATENT_NORM_WEIGHT / (t_f * BOTTLENECK_DIM as f32);
        for t in 0..t_len {
            let row = &cache.h_vec[t * BOTTLENECK_DIM..(t + 1) * BOTTLENECK_DIM];
            let n_sq: f32 = row.iter().map(|v| v * v).sum();
            let diff_n = n_sq - target_sq;
            let out_row = &mut dh_extra[t * BOTTLENECK_DIM..(t + 1) * BOTTLENECK_DIM];
            for j in 0..BOTTLENECK_DIM {
                out_row[j] += norm_scale * diff_n * row[j];
            }
        }

        let mut cos_sq_sum = 0.0_f32;
        let mut pairs = 0usize;
        for i in 0..t_len {
            let hi = &cache.h_vec[i * BOTTLENECK_DIM..(i + 1) * BOTTLENECK_DIM];
            for j in (i + 1)..t_len {
                let hj = &cache.h_vec[j * BOTTLENECK_DIM..(j + 1) * BOTTLENECK_DIM];
                let cs = cosine_similarity(hi, hj);
                cos_sq_sum += cs * cs;
                pairs += 1;
            }
        }
        let mean_cos_sq = if pairs > 0 { cos_sq_sum / pairs as f32 } else { 0.0 };
        (dh_extra, mean_cos_sq)
    }

    fn train_mixup_decoder(
        &self,
        cache: &GemmBatchCache,
        grads: &mut Grads,
        rng: &mut u32,
        mixup_weight: f32,
    ) {
        let t_len = cache.t_len;
        if t_len < 2 || mixup_weight <= 0.0 {
            return;
        }
        let a = (xorshift32(rng) * t_len as f32) as usize % t_len;
        let mut b = (xorshift32(rng) * (t_len - 1) as f32) as usize % (t_len - 1);
        if b >= a {
            b += 1;
        }
        let lam = xorshift32(rng).clamp(0.15, 0.85);

        let ha = &cache.h_vec[a * BOTTLENECK_DIM..(a + 1) * BOTTLENECK_DIM];
        let hb = &cache.h_vec[b * BOTTLENECK_DIM..(b + 1) * BOTTLENECK_DIM];
        let mut h_mix = vec![0.0_f32; BOTTLENECK_DIM];
        for j in 0..BOTTLENECK_DIM {
            h_mix[j] = (1.0 - lam) * ha[j] + lam * hb[j];
        }

        let win_len = cache.lengths[a].min(cache.lengths[b]).max(1);
        let dec_out = self.dec.forward(&h_mix);
        let scale = (2.0_f32 / win_len as f32) * mixup_weight;

        let ta = &cache.target_mat[a * cache.max_len..a * cache.max_len + win_len];
        let tb = &cache.target_mat[b * cache.max_len..b * cache.max_len + win_len];

        for o in 0..win_len {
            let target_mix = (1.0 - lam) * ta[o] + lam * tb[o];
            let diff = dec_out[o] - target_mix;
            let d_out = diff * scale;
            grads.d_dec_b[o] += d_out;
            let grow = &mut grads.d_dec_w[o * BOTTLENECK_DIM..(o + 1) * BOTTLENECK_DIM];
            for j in 0..BOTTLENECK_DIM {
                grow[j] += d_out * h_mix[j];
            }
        }
    }

    fn backward_gemm_parallel(&self, cache: &GemmBatchCache) -> (f32, f32, Grads) {
        let t_len = cache.t_len;
        let max_len = cache.max_len;
        let mut total_grads = Grads::new(self);
        if t_len == 0 || max_len == 0 {
            return (0.0, 0.0, total_grads);
        }

        let (dh_extra, mean_cos_sq) = self.compute_anti_collapse_dh(cache);

        let mut d_dec_out = vec![0.0_f32; t_len * max_len];
        let mut mse_sum = 0.0_f64;
        let mut sample_count = 0usize;
        for t in 0..t_len {
            let win_len = cache.lengths[t].max(1);
            let scale = 2.0_f32 / win_len as f32;
            let row_off = t * max_len;
            for o in 0..win_len {
                let pred_o = cache.pred[row_off + o];
                let tgt_o = cache.target_mat[row_off + o];
                let diff = pred_o - tgt_o;
                mse_sum += (diff * diff) as f64;
                d_dec_out[row_off + o] = diff * scale;
            }
            sample_count += win_len;
        }

        let dec_w_sub: Vec<f32> = (0..max_len)
            .flat_map(|o| self.dec.w[o * BOTTLENECK_DIM..(o + 1) * BOTTLENECK_DIM].iter().copied())
            .collect();
        let mut d_h = dh_extra;
        gemm_nn_acc(t_len, BOTTLENECK_DIM, max_len, &d_dec_out, &dec_w_sub, &mut d_h);

        let mut d_h_pre = vec![0.0_f32; t_len * BOTTLENECK_DIM];
        for i in 0..d_h.len() {
            let g = d_h[i] * tanh_deriv(cache.h_vec[i]);
            d_h_pre[i] = g;
            total_grads.d_enc_b[i % BOTTLENECK_DIM] += g;
        }
        for t in 0..t_len {
            let row = &d_dec_out[t * max_len..t * max_len + max_len];
            for o in 0..max_len {
                total_grads.d_dec_b[o] += row[o];
            }
        }

        let workers = thread::available_parallelism().map(|n| n.get()).unwrap_or(1).max(1);
        let out_chunk = (max_len + workers - 1) / workers;
        let enc_in_dim = self.enc_in_dim;

        thread::scope(|s| {
            let mut dec_handles = Vec::new();
            for (o0, d_dec_chunk) in total_grads.d_dec_w[..max_len * BOTTLENECK_DIM]
                .chunks_mut(out_chunk * BOTTLENECK_DIM)
                .enumerate()
                .map(|(ci, sl)| (ci * out_chunk, sl))
            {
                let rows = d_dec_chunk.len() / BOTTLENECK_DIM;
                let d_dec_sub = &d_dec_out;
                let h_dec_ref = &cache.h_dec;
                dec_handles.push(s.spawn(move || {
                    let mut sub_d_dec_t = vec![0.0_f32; rows * t_len];
                    for t in 0..t_len {
                        for r in 0..rows {
                            sub_d_dec_t[r * t_len + t] = d_dec_sub[t * max_len + (o0 + r)];
                        }
                    }
                    gemm_nn_acc(rows, BOTTLENECK_DIM, t_len, &sub_d_dec_t, h_dec_ref, d_dec_chunk);
                }));
            }

            let mut enc_handles = Vec::new();
            let enc_chunk = (BOTTLENECK_DIM + workers - 1) / workers;
            for (b0, d_enc_chunk) in total_grads.d_enc_w
                .chunks_mut(enc_chunk * enc_in_dim)
                .enumerate()
                .map(|(ci, sl)| (ci * enc_chunk, sl))
            {
                let rows = d_enc_chunk.len() / enc_in_dim;
                let d_hp_ref = &d_h_pre;
                let z_ref = &cache.z_mat;
                enc_handles.push(s.spawn(move || {
                    let mut sub_dh_t = vec![0.0_f32; rows * t_len];
                    for t in 0..t_len {
                        for r in 0..rows {
                            sub_dh_t[r * t_len + t] = d_hp_ref[t * BOTTLENECK_DIM + (b0 + r)];
                        }
                    }
                    gemm_nn_acc(rows, enc_in_dim, t_len, &sub_dh_t, z_ref, d_enc_chunk);
                }));
            }

            for h in dec_handles {
                h.join().expect("GEMM d_dec_w Thread Panik");
            }
            for h in enc_handles {
                h.join().expect("GEMM d_enc_w Thread Panik");
            }
        });

        let _ = (gemm_tn_acc, &cache.h_pre);
        total_grads.scale(1.0 / t_len as f32);
        let mse = if sample_count > 0 { (mse_sum / sample_count as f64) as f32 } else { 0.0 };
        (mse, mean_cos_sq, total_grads)
    }

    fn apply_adam(&mut self, g: &Grads, adam: &mut AdamState, lr: f32) {
        adam.enc_w.step(&mut self.enc.w, &g.d_enc_w, lr);
        adam.enc_b.step(&mut self.enc.b, &g.d_enc_b, lr);
        adam.dec_w.step(&mut self.dec.w, &g.d_dec_w, lr);
        adam.dec_b.step(&mut self.dec.b, &g.d_dec_b, lr);
    }
}

fn mean_latent_norm(h_vecs: &[Vec<f32>]) -> f32 {
    if h_vecs.is_empty() {
        return 0.0;
    }
    let sum: f64 = h_vecs
        .iter()
        .map(|h| h.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt())
        .sum();
    (sum / h_vecs.len() as f64) as f32
}

fn print_epoch_stats(ep: usize, mse: f32, lr: f32, mean_cos_sq: f32, h_vecs: &[Vec<f32>], net: &Net) {
    let t_len = h_vecs.len().max(1) as f64;
    let h_avg = h_vecs
        .iter()
        .map(|h| h.iter().map(|&v| v as f64).sum::<f64>() / BOTTLENECK_DIM as f64)
        .sum::<f64>()
        / t_len;
    let h_norm = mean_latent_norm(h_vecs);
    let (pos_w, total_w) = net.positive_weight_counts();
    println!(
        "epoch {:>4} | mse {:.2e} | lr {:.2e} | cos2={:.3} | h={:.3} | h_norm={:.3} | pos_w={}/{}",
        ep + 1,
        mse,
        lr,
        mean_cos_sq,
        h_avg as f32,
        h_norm,
        pos_w,
        total_w
    );
}

fn find_html_path() -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for name in ["neuroflow.html", "neuroloop.html"] {
        let p = manifest_dir.join(name);
        if p.exists() {
            return p;
        }
        let local = PathBuf::from(name);
        if local.exists() {
            return local;
        }
    }
    PathBuf::from("neuroflow.html")
}

fn json_usize_array(vals: &[usize]) -> String {
    let inner: Vec<String> = vals.iter().map(|v| v.to_string()).collect();
    format!("[{}]", inner.join(","))
}

fn json_f32_array(vals: &[f32]) -> String {
    let inner: Vec<String> = vals
        .iter()
        .map(|v| if v.is_finite() { format!("{:.6}", v) } else { "0.0".to_string() })
        .collect();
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
    let normalized = rest[colon + 1..].trim_start().replace(',', ".");
    let num_str: String = normalized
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
        "{{\"mode\":\"gemm-feedforward-tanh-linear-out\",\"mse\":{:.6e},\"cos2\":{:.4},\"f_gate\":0.0,\"latent_norm\":{:.4},\"slices\":{},\"slice_lengths\":{},\"slice_starts_sec\":{},\"slice_starts\":{},\"tile_dim\":{},\"sample_rate\":{},\"wave_grid\":[{},{}],\"peaks\":{},\"wave_previews\":{},\"h_vecs\":{},\"routes\":{{\"fb25\":{},\"nofb\":{},\"fb70\":{},\"custom\":{}}},\"custom\":{{\"feedback_mix\":{:.3},\"rank\":{}}},\"audio\":[{}]}}",
        st.mse,
        st.cos2,
        st.latent_norm,
        st.net_slices.len(),
        json_usize_array(&st.lengths),
        json_f32_array(&st.slice_starts_sec),
        json_usize_array(&st.slice_starts_samples),
        st.max_slice_samples,
        EXPORT_SAMPLE_RATE,
        WAVE_GRID_W,
        WAVE_GRID_H,
        json_f32_array(&st.peaks),
        st.wave_previews_json,
        st.h_vecs_json,
        json_usize_array(&st.route_fb25),
        json_usize_array(&st.route_nofb),
        json_usize_array(&st.route_fb70),
        json_usize_array(&st.route_custom),
        st.custom_mix,
        st.custom_rank,
        audio_json.join(","),
    )
}

fn write_http_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let header = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        status,
        content_type,
        body.len()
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
        ("GET", "/") | ("GET", "/index.html") | ("GET", "/neuroflow.html") | ("GET", "/neuroloop.html") => {
            match fs::read(find_html_path()) {
                Ok(html) => write_http_response(&mut stream, "200 OK", "text/html; charset=utf-8", &html),
                Err(_) => write_http_response(
                    &mut stream,
                    "404 Not Found",
                    "text/plain; charset=utf-8",
                    b"neuroflow.html nicht gefunden.",
                ),
            }
        }
        ("GET", "/api/song") => {
            let song = { state_arc.lock().unwrap().song.clone() };
            match encode_wav_mono_pcm16_bytes(TARGET_SAMPLE_RATE, &song) {
                Ok(bytes) => write_http_response(&mut stream, "200 OK", "audio/wav", &bytes),
                Err(_) => write_http_response(&mut stream, "500 Internal Server Error", "text/plain", b"Song WAV encode failed"),
            }
        }
        ("GET", "/api/state") => {
            let json = build_state_json(&state_arc.lock().unwrap());
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", json.as_bytes());
        }
        ("GET", "/api/slices") => {
            let (count, lengths, starts_sec, starts_samples) = {
                let st = state_arc.lock().unwrap();
                (
                    st.net_slices.len(),
                    st.lengths.clone(),
                    st.slice_starts_sec.clone(),
                    st.slice_starts_samples.clone(),
                )
            };
            let json = format!(
                "{{\"count\":{},\"sample_rate\":{},\"lengths\":{},\"starts_sec\":{},\"starts\":{}}}",
                count,
                EXPORT_SAMPLE_RATE,
                json_usize_array(&lengths),
                json_f32_array(&starts_sec),
                json_usize_array(&starts_samples)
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

            let raw_target_samples = extract_json_usize(&body_str, "target_samples", 0);
            let duration_sec = extract_json_f32(&body_str, "duration_sec", 0.0);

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
                let max_cap = st.max_slice_samples.max(1024);
                let target_len = if raw_target_samples > 0 {
                    raw_target_samples.clamp(1024, max_cap)
                } else if duration_sec.is_finite() && duration_sec > 0.0 {
                    (duration_sec * TARGET_SAMPLE_RATE as f32)
                        .round()
                        .clamp(1024.0, max_cap as f32) as usize
                } else {
                    TARGET_SAMPLE_RATE.min(max_cap)
                };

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

                let mut decoded = st.net.decode_from_latent(&h_vec, target_len);
                if !drawn_wave.is_empty() {
                    let n_sketch = drawn_wave.len();
                    let denom = decoded.len().max(1) as f32;
                    for (i, slot) in decoded.iter_mut().enumerate() {
                        let pos = (i as f32 / denom) * (n_sketch - 1) as f32;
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
                let packed = pack_dense_window(&decoded, decoded.len(), st.max_slice_samples);

                st.h_vecs.push(h_vec.clone());
                st.net_slices.push(decoded);
                st.lengths.push(target_len);
                st.slice_starts_sec.push(0.0);
                st.slice_starts_samples.push(0);
                st.seq.push(packed);
                st.peaks.push(peak);
                st.route_custom.push(new_idx);
                st.h_vecs_json = json_f32_matrix(&st.h_vecs);

                let _ = save_latent_cloud_3d_bmp(
                    &st.work_dir.join(LATENT_CLOUD_3D_BMP_PATH),
                    &st.h_vecs,
                    &st.lengths,
                    st.max_slice_samples,
                );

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

                let effective_sec = target_len as f32 / TARGET_SAMPLE_RATE as f32;
                println!(
                    "Neues Slice #{} generiert (len={}, sec={:.2}, path_pts={}, template={:?})",
                    new_idx,
                    target_len,
                    effective_sec,
                    path_pairs.len(),
                    template_slice
                );

                let resp = format!(
                    "{{\"slice_index\":{},\"length\":{},\"duration_sec\":{:.4},\"h_vec\":{},\"wave_preview\":{}}}",
                    new_idx,
                    target_len,
                    effective_sec,
                    json_f32_array(&h_vec),
                    preview_json
                );
                (resp, "200 OK")
            };
            write_http_response(&mut stream, status, "application/json; charset=utf-8", json.as_bytes());
        }
        ("POST", "/api/walk") => {
            let body_str = String::from_utf8_lossy(&body);
            let mix = extract_json_f32(&body_str, "feedback_mix", 0.0).clamp(0.0, 1.0);
            let rank = extract_json_usize(&body_str, "rank", 1).clamp(1, 8);
            let penalty = extract_json_f32(&body_str, "cooldown_penalty", NEIGHBOR_COOLDOWN_PENALTY).clamp(0.0, 2.0);
            let decay = extract_json_f32(&body_str, "cooldown_decay", NEIGHBOR_COOLDOWN_DECAY).clamp(0.0, 0.99);

            let (json, status) = {
                let mut st = state_arc.lock().unwrap();
                let default_steps = st.lengths.len().max(1);
                let steps = extract_json_usize(&body_str, "steps", default_steps).clamp(1, 64);
                let (wav_samples, route) = st.net.rollout_latent_neighbor_walk(
                    &st.seq,
                    &st.lengths,
                    &st.h_vecs,
                    steps,
                    rank,
                    NEIGHBOR_SKIP_NATURAL_NEXT,
                    mix,
                    penalty,
                    decay,
                    "custom",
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
    println!("NeuroFlow UI laeuft auf http://{}", addr);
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

fn print_usage_and_exit() -> ! {
    eprintln!(
        "Fehler: --slices <slices.json> ist erforderlich.\nUsage: <prog> <data.wav> --slices <slices.json> [horizon_k=1] [epochs=50000] [lr_start=0.0001] [lr_end=0.0001] [--skip-train]"
    );
    std::process::exit(2);
}

fn main() {
    let mut skip_train = false;
    let mut slices_path: Option<PathBuf> = None;
    let mut positional: Vec<String> = Vec::new();

    let mut raw_args = env::args().skip(1).peekable();
    while let Some(arg) = raw_args.next() {
        if arg == "--skip-train" {
            skip_train = true;
        } else if arg == "--slices" {
            let Some(val) = raw_args.next() else {
                eprintln!("Fehler: --slices erwartet einen Pfad zu slices.json");
                std::process::exit(2);
            };
            slices_path = Some(PathBuf::from(val));
        } else if let Some(val) = arg.strip_prefix("--slices=") {
            slices_path = Some(PathBuf::from(val));
        } else {
            positional.push(arg);
        }
    }

    let slices_file = match slices_path {
        Some(p) => p,
        None => print_usage_and_exit(),
    };

    let mut args = positional.into_iter();
    let wav_path = args.next().unwrap_or_else(|| print_usage_and_exit());
    let horizon: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_HORIZON).max(1);
    let epochs: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_EPOCHS);
    let lr_start: f32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_LR_START);
    let lr_end: f32 = args
        .next()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_LR_END)
        .clamp(0.0, lr_start);

    let slice_specs = parse_slices_json(&slices_file).unwrap_or_else(|e| {
        eprintln!("Fehler beim Laden von {}: {}", slices_file.display(), e);
        std::process::exit(2);
    });

    let slice_starts_sec: Vec<f32> = slice_specs.iter().map(|s| s.start_sec).collect();
    let slice_starts_samples: Vec<usize> = slice_specs
        .iter()
        .map(|s| (s.start_sec * TARGET_SAMPLE_RATE as f32).round().max(0.0) as usize)
        .collect();

    let work_dir = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let wav = load_wav_mono(Path::new(&wav_path)).expect("WAV laden fehlgeschlagen");
    let song = resample_linear(&wav.samples, wav.sample_rate, TARGET_SAMPLE_RATE);
    let (seq, lengths, max_slice_samples) = build_slices_from_song(&song, TARGET_SAMPLE_RATE, &slice_specs);
    let wave_previews = build_wave_previews(&seq, &lengths, max_slice_samples, WAVE_PREVIEW_SAMPLES);
    let wave_previews_json = json_f32_matrix(&wave_previews);

    let mut net = Net::new(0x2026_1221, max_slice_samples);
    let weights_file = work_dir.join(WEIGHTS_PATH);
    if weights_file.exists() {
        load_weights_bin(&weights_file, &mut net).expect("weights.bin laden fehlgeschlagen");
        println!("Gewichte geladen aus {}", weights_file.display());
    }
    let mut adam = AdamState::new(&net);

    net.print_summary(horizon, &slice_specs);
    println!(
        "Slices ({}): T={} | lengths={:?} | max_len={} | k={} | lr={:.2e}->{:.2e}",
        slices_file.display(),
        seq.len(),
        lengths,
        max_slice_samples,
        horizon,
        lr_start,
        lr_end
    );

    let effective_epochs = if skip_train { 0 } else { epochs };
    if skip_train && !weights_file.exists() {
        eprintln!(
            "Warnung: --skip-train gesetzt, aber {} existiert nicht; nutze uninitialisierte Gewichte.",
            weights_file.display()
        );
    }

    let mut last_mse = 0.0_f32;
    let mut last_cos2 = 0.0_f32;
    let mut train_rng: u32 = 0x5EED_1234;

    if effective_epochs == 0 {
        let cache = net.forward_gemm_batch(&seq, &lengths, 0.0, 0);
        let (mse, mean_cos_sq, _) = net.backward_gemm_parallel(&cache);
        println!("Training uebersprungen (--skip-train) | mse {:.2e} | cos2={:.3}", mse, mean_cos_sq);
        last_mse = mse;
        last_cos2 = mean_cos_sq;
    } else {
        for ep in 0..effective_epochs {
            let progress = if effective_epochs <= 1 { 1.0 } else { ep as f32 / (effective_epochs - 1) as f32 };
            let lr = lr_cosine_decay(ep, effective_epochs, lr_start, lr_end);
            let jitter_std = LATENT_JITTER_STD * (1.0 - 0.7 * progress);
            let step_seed = train_rng.wrapping_add((ep as u32).wrapping_mul(0x85EB_CA6B));
            let cache = net.forward_gemm_batch(&seq, &lengths, jitter_std, step_seed);
            let (mse, mean_cos_sq, mut grads) = net.backward_gemm_parallel(&cache);
            net.train_mixup_decoder(&cache, &mut grads, &mut train_rng, MIXUP_WEIGHT);
            net.apply_adam(&grads, &mut adam, lr);
            if ep == 0 || (ep + 1) % 25 == 0 || ep + 1 == effective_epochs {
                let h_vecs = Net::h_vecs_from_cache(&cache);
                print_epoch_stats(ep, mse, lr, mean_cos_sq, &h_vecs, &net);
            }
            if SAVE_WEIGHTS_EVERY_N_STEPS > 0 && ((ep + 1) % SAVE_WEIGHTS_EVERY_N_STEPS == 0 || ep + 1 == effective_epochs) {
                save_weights_bin(&weights_file, &net).expect("weights.bin speichern fehlgeschlagen");
            }
            last_mse = mse;
            last_cos2 = mean_cos_sq;
        }
    }

    let eval_cache = net.forward_gemm_batch(&seq, &lengths, 0.0, 0);
    let h_vecs = Net::h_vecs_from_cache(&eval_cache);
    save_latent_wave_bmp_tiles(&work_dir.join(LATENT_BMP_PATH), &h_vecs).expect("Latent-BMP fehlgeschlagen");

    let net_slices = Net::slices_from_cache(&eval_cache);
    let h_vecs_json = json_f32_matrix(&h_vecs);

    save_latent_cloud_3d_bmp(&work_dir.join(LATENT_CLOUD_3D_BMP_PATH), &h_vecs, &lengths, max_slice_samples)
        .expect("3D-Latent-Punktwolke BMP fehlgeschlagen");
    println!("3D-Latent-Punktwolke gespeichert: {}", work_dir.join(LATENT_CLOUD_3D_BMP_PATH).display());

    let walk_steps = seq.len() * 2;
    let (walk_fb25_raw, route_fb25) = net.rollout_latent_neighbor_walk(
        &seq,
        &lengths,
        &h_vecs,
        walk_steps,
        NEIGHBOR_RANK,
        NEIGHBOR_SKIP_NATURAL_NEXT,
        0.25,
        NEIGHBOR_COOLDOWN_PENALTY,
        NEIGHBOR_COOLDOWN_DECAY,
        "fb25",
    );
    let (walk_nofb_raw, route_nofb) = net.rollout_latent_neighbor_walk(
        &seq,
        &lengths,
        &h_vecs,
        walk_steps,
        NEIGHBOR_RANK,
        NEIGHBOR_SKIP_NATURAL_NEXT,
        0.0,
        NEIGHBOR_COOLDOWN_PENALTY,
        NEIGHBOR_COOLDOWN_DECAY,
        "nofb",
    );
    let (walk_fb70_raw, route_fb70) = net.rollout_latent_neighbor_walk(
        &seq,
        &lengths,
        &h_vecs,
        walk_steps,
        NEIGHBOR_RANK,
        NEIGHBOR_SKIP_NATURAL_NEXT,
        NEIGHBOR_FEEDBACK_MIX,
        NEIGHBOR_COOLDOWN_PENALTY,
        NEIGHBOR_COOLDOWN_DECAY,
        "fb70",
    );

    let morph_order: Vec<usize> = (0..seq.len()).collect();
    let rollout_raw = net.rollout_autoregressive(&seq[0], &lengths);
    let multi_raw = net.rollout_all_starts_concat(&seq, &lengths);
    let morph_raw = net.rollout_latent_morph_sharp(&h_vecs, &lengths, &morph_order, MORPH_SUBSTEPS);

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
    let latent_norm = mean_latent_norm(&h_vecs);

    let addr = env::var("NEUROLOOP_ADDR").unwrap_or_else(|_| DEFAULT_SERVER_ADDR.to_string());
    let state = ServerState {
        mse: last_mse,
        cos2: last_cos2,
        latent_norm,
        song,
        seq,
        lengths,
        slice_starts_sec,
        slice_starts_samples,
        max_slice_samples,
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
