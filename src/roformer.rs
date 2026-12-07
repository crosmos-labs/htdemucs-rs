//! RoFormer source separators, eval mode, for one chunk; `separate` is the chunked overlap-add
//! around it. Two checkpoints, one code path:
//!
//! * Kim's Mel-Band RoFormer vocal model (github.com/KimberleyJensen/Mel-Band-Roformer-Vocal-Model,
//!   lucidrains' `MelBandRoformer`), with upstream's `demix_track`. Weights: tools/melroformer.py.
//! * MVSEP's "Mega 53" BS-RoFormer (Music-Source-Separation-Training's `BSRoformer` @1523206), the
//!   shared backbone with one mask head (`-n megaguitar`: guitar) or several (`-n mega`: drums, bass,
//!   guitar, keys, run off one backbone pass), with research/round4/r4_mega.py's chunking (MSST's
//!   generic demix). Weights: tools/bsroformer.py.
//!
//! The two differ only where the config says so (`Config`): which bins form each band (mel bands
//! that overlap, or fixed non-overlapping ranges), whether every transformer ends with its own
//! RMSNorm (Mel) or the whole stack with one (BS), the mask MLP's depth and width, whether the DC
//! bin is zeroed before the iSTFT (BS), and the chunking's two edge rules.
//!
//! Forward, for a stereo chunk of T samples (Kim: T = 352800, hop 441 -> 801 STFT frames; Mega:
//! T = 882000, hop 512 -> 1723 frames):
//! 1. STFT per channel (n_fft 2048, periodic Hann, centred with reflect padding, not
//!    normalised): (frames, 1025 bins, 2 channels, re/im).
//! 2. Band split: each band a contiguous range of bins (Kim: 60 mel bands, neighbours overlap;
//!    Mega: 62 fixed bands); a band's features at one frame are its bins x channels x re/im,
//!    RMSNorm'd and projected (Linear) to dim. Tokens: (band, frame).
//! 3. depth x (time transformer over each band's frames, then frequency transformer over each
//!    frame's bands). Each transformer: one pre-norm block - RMSNorm, attention with rotary
//!    position embeddings (8 heads x 64) and a per-head sigmoid gate, residual; RMSNorm, GELU
//!    feed-forward (x4), residual - then (Mel) a final RMSNorm. BS: one RMSNorm after the stack.
//! 4. Mask estimator per band: Linear -> tanh -> ... -> Linear -> GLU, giving a complex mask per
//!    (bin, channel) of the band; bins in two bands average their two masks.
//! 5. Masked STFT (BS: DC bin zeroed) -> iSTFT (to T samples) -> the target stem.
//!
//! With several mask heads (`num_stems` > 1), steps 1-3 run once and steps 4-5 once per head, on
//! the same transformer output: each head's stem is what a one-head model of that head gives.
//!
//! RMSNorm is `F.normalize(x) * sqrt(dim) * gamma` (L2-normalise, then scale): computed as
//! x / max(||x||, 1e-12) with the norm accumulated in f64, then the two multiplies in float32.
//!
//! Work is split into tasks with a fixed shape (one band for the time transformer and the mask
//! estimator, a fixed group of frames for the frequency transformer), each running its GEMMs
//! single-threaded: the result is bit-identical whatever the thread count.

use std::path::Path;

use rayon::prelude::*;
use realfft::RealFftPlanner;
use realfft::num_complex::Complex;
use serde::Deserialize;

use crate::ops::{add_assign, exp_g, sgemm_par, sigmoid_g, simd_fn, MulAdd, SendPtr};
use crate::tensor::Tensor;
use crate::weights::SafeTensors;
use crate::Tracer;

/// Op-class profiler for this model (off unless `prof::enable(true)`): thread time per (part,
/// op class), summed over every call on every thread, plus GEMM flops. Scopes are leaf-level.
pub mod prof {
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
    use std::time::Instant;

    pub const CLASSES: [&str; 14] = [
        "STFT / iSTFT",
        "RMSNorm",
        "projection GEMMs (qkv+gates, out)",
        "rotary",
        "attn QK^T GEMM",
        "attn softmax",
        "attn AV GEMM",
        "gates",
        "feed-forward GEMMs",
        "GELU / tanh / GLU (+bias)",
        "residual adds, copies",
        "band-split GEMM",
        "mask-estimator GEMMs",
        "mask average + apply",
    ];
    pub const STFT: usize = 0;
    pub const NORM: usize = 1;
    pub const PROJ: usize = 2;
    pub const ROPE: usize = 3;
    pub const QK: usize = 4;
    pub const SOFTMAX: usize = 5;
    pub const AV: usize = 6;
    pub const GATES: usize = 7;
    pub const FF: usize = 8;
    pub const ACT: usize = 9;
    pub const COPY: usize = 10;
    pub const SPLIT: usize = 11;
    pub const MASKMLP: usize = 12;
    pub const APPLY: usize = 13;
    pub const PARTS: [&str; 4] = ["in/out", "time transformer", "freq transformer", "mask estimator"];
    const N: usize = CLASSES.len() * PARTS.len();
    static ON: AtomicBool = AtomicBool::new(false);
    static PART: AtomicUsize = AtomicUsize::new(0);
    static NS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
    static FLOPS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

    pub fn enable(on: bool) {
        ON.store(on, Relaxed);
    }
    /// Which part subsequent scopes are charged to (set from the calling thread between phases).
    pub fn part(p: usize) {
        PART.store(p, Relaxed);
    }
    pub struct Scope(usize, Option<Instant>);
    #[inline]
    pub fn scope(class: usize) -> Scope {
        Scope(class, ON.load(Relaxed).then(Instant::now))
    }
    /// A scope that also counts an (m x k) * (k x n) GEMM's flops.
    #[inline]
    pub fn gemm(class: usize, m: usize, n: usize, k: usize) -> Scope {
        if ON.load(Relaxed) {
            FLOPS[PART.load(Relaxed) * CLASSES.len() + class].fetch_add((2 * m * n * k) as u64, Relaxed);
        }
        scope(class)
    }
    impl Drop for Scope {
        fn drop(&mut self) {
            if let Some(t) = self.1 {
                NS[PART.load(Relaxed) * CLASSES.len() + self.0].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            }
        }
    }
    /// (thread seconds, GEMM flops) per [part][class] since the last call; resets.
    pub fn take() -> Vec<Vec<(f64, f64)>> {
        (0..PARTS.len())
            .map(|p| (0..CLASSES.len()).map(|c| (NS[p * CLASSES.len() + c].swap(0, Relaxed) as f64 * 1e-9, FLOPS[p * CLASSES.len() + c].swap(0, Relaxed) as f64)).collect())
            .collect()
    }
}

/// tools/melroformer.py's or tools/bsroformer.py's JSON: the upstream constructor kwargs plus
/// inference settings and bands. Fields after `num_bands_per_freq` default to Kim's model.
#[derive(Deserialize, Debug, Clone)]
pub struct Config {
    pub name: String,
    pub dim: usize,
    pub depth: usize,
    pub heads: usize,
    pub dim_head: usize,
    pub num_bands: usize,
    pub stereo: bool,
    pub num_stems: usize,
    pub time_transformer_depth: usize,
    pub freq_transformer_depth: usize,
    pub dim_freqs_in: usize,
    pub sample_rate: usize,
    pub stft_n_fft: usize,
    pub stft_hop_length: usize,
    pub stft_win_length: usize,
    pub stft_normalized: bool,
    pub mask_estimator_depth: usize,
    pub mask_estimator_hidden: usize,
    pub ff_mult: usize,
    pub chunk_size: usize,
    pub num_overlap: usize,
    pub target_instrument: String,
    /// The mask heads' stems, in `mask_estimators` order (several-head weights); empty: one head,
    /// `target_instrument`.
    #[serde(default)]
    pub instruments: Vec<String>,
    /// Bins of each band, ascending.
    pub bands: Vec<Vec<usize>>,
    pub num_bands_per_freq: Vec<usize>,
    /// Every time / frequency transformer ends with its own RMSNorm (Mel-RoFormer's
    /// `norm_output=True`); BS-RoFormer builds them with `norm_output=False`.
    #[serde(default = "yes")]
    pub transformer_norm_output: bool,
    /// One RMSNorm (`final_norm`) after the whole transformer stack (BS-RoFormer).
    #[serde(default)]
    pub final_norm: bool,
    /// Linear layers in each band's mask MLP (tanh between them, GLU after the last): Kim's
    /// `MLP` makes depth + 1, MSST's BS-RoFormer `MLP` makes depth.
    #[serde(default = "three")]
    pub mask_estimator_linears: usize,
    /// The masked spectrum's DC bin is zeroed before the iSTFT (BS-RoFormer's `zero_dc`).
    #[serde(default)]
    pub zero_dc: bool,
    /// The chunking's edge rules: "kim" (demix_track) or "msst" (r4_mega.py, MSST's generic demix).
    #[serde(default = "kim")]
    pub demix: String,
    /// Output stems: each head's stem, then the mix minus all of them.
    #[serde(default = "kim_sources")]
    pub sources: Vec<String>,
}

fn yes() -> bool {
    true
}
fn three() -> usize {
    3
}
fn kim() -> String {
    "kim".into()
}
fn kim_sources() -> Vec<String> {
    vec!["vocals".into(), "instrumental".into()]
}

impl Config {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut cfg: Config = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        if cfg.instruments.is_empty() {
            cfg.instruments = vec![cfg.target_instrument.clone()];
        }
        cfg.check()?;
        Ok(cfg)
    }

    /// The mask heads' stems (one per head).
    pub fn heads(&self) -> &[String] {
        &self.instruments
    }

    /// The configurations this port computes; refuse others rather than compute something else.
    fn check(&self) -> Result<(), String> {
        let mut bad = vec![];
        let mut need = |ok: bool, what: &str| {
            if !ok {
                bad.push(what.to_string())
            }
        };
        need(self.stereo && self.num_stems >= 1, "stereo, one stem or more");
        need(self.instruments.len() == self.num_stems && self.sources.len() == self.num_stems + 1, "a name per stem, plus the rest");
        need(self.time_transformer_depth == 1 && self.freq_transformer_depth == 1, "transformer depth 1");
        need(self.mask_estimator_linears >= 2, "mask estimator of 2+ linear layers");
        need(self.stft_win_length == self.stft_n_fft && !self.stft_normalized, "win = n_fft, not normalised");
        need(self.dim_freqs_in == self.stft_n_fft / 2 + 1, "dim_freqs_in = n_fft / 2 + 1");
        need(self.bands.len() == self.num_bands, "num_bands");
        need(self.heads * self.dim_head > 0 && self.dim_head % 2 == 0, "heads, even dim_head");
        need(self.num_overlap >= 1 && self.chunk_size >= self.num_overlap && self.chunk_size > self.stft_n_fft / 2, "chunking");
        need(self.demix == "kim" || self.demix == "msst", "demix kim or msst");
        // Every band a non-empty contiguous range (so a band's features are one slice of a frame).
        need(self.bands.iter().all(|b| !b.is_empty() && b.windows(2).all(|w| w[1] == w[0] + 1)), "contiguous bands");
        let mut count = vec![0usize; self.dim_freqs_in];
        for b in &self.bands {
            for &f in b {
                if f < count.len() {
                    count[f] += 1;
                }
            }
        }
        need(count == self.num_bands_per_freq && count.iter().all(|&c| c > 0), "bands cover every bin");
        if bad.is_empty() { Ok(()) } else { Err(format!("unsupported RoFormer config: {}", bad.join(", "))) }
    }
}

/// The STFT and iSTFT of the model (torch.stft / torch.istft, centred, reflect padding, periodic
/// Hann, onesided, not normalised), FFTs in f64. Spectra are (frames, bins, 2 channels, re/im).
pub struct Spec {
    n_fft: usize,
    hop: usize,
    window: Vec<f64>,
}

impl Spec {
    pub fn new(n_fft: usize, hop: usize) -> Self {
        // torch.hann_window(n_fft) (periodic), float32.
        let window = (0..n_fft).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n_fft as f64).cos()) as f32 as f64).collect();
        Spec { n_fft, hop, window }
    }

    pub fn bins(&self) -> usize {
        self.n_fft / 2 + 1
    }

    pub fn frames(&self, len: usize) -> usize {
        len / self.hop + 1
    }

    /// x: 2 channels x len. Returns (frames, bins, 2, 2).
    pub fn stft(&self, x: &[f32], len: usize) -> Vec<f32> {
        let _sc = prof::scope(prof::STFT);
        let (nfft, hop, bins) = (self.n_fft, self.hop, self.bins());
        let half = nfft / 2;
        assert!(len > half, "chunk shorter than n_fft / 2");
        let frames = self.frames(len);
        let fft = RealFftPlanner::<f64>::new().plan_fft_forward(nfft);
        let mut out = vec![0.0f32; frames * bins * 4];
        out.par_chunks_mut(bins * 4).enumerate().for_each_init(
            || (fft.make_input_vec(), fft.make_output_vec(), fft.make_scratch_vec()),
            |(inp, outp, scratch), (t, row)| {
                for s in 0..2 {
                    let ch = &x[s * len..(s + 1) * len];
                    for (i, v) in inp.iter_mut().enumerate() {
                        // Centred: frame t covers padded samples [t*hop, t*hop + nfft), i.e.
                        // signal positions t*hop - nfft/2 + i, reflected at both ends.
                        let mut j = (t * hop + i) as isize - half as isize;
                        if j < 0 {
                            j = -j;
                        }
                        if j >= len as isize {
                            j = 2 * (len as isize - 1) - j;
                        }
                        *v = ch[j as usize] as f64 * self.window[i];
                    }
                    fft.process_with_scratch(inp, outp, scratch).unwrap();
                    for (f, c) in outp.iter().enumerate() {
                        row[f * 4 + s * 2] = c.re as f32;
                        row[f * 4 + s * 2 + 1] = c.im as f32;
                    }
                }
            },
        );
        out
    }

    /// y: (frames, bins, 2, 2). Returns 2 channels x `len` samples (torch.istft with center=True
    /// and length=len: the overlap-added frames / the summed squared window from sample n_fft/2
    /// on; without a length torch gives (frames - 1) * hop samples, the same values).
    pub fn istft(&self, y: &[f32], frames: usize, len: usize) -> Vec<f32> {
        let _sc = prof::scope(prof::STFT);
        let (nfft, hop, bins) = (self.n_fft, self.hop, self.bins());
        assert!(len + nfft / 2 <= (frames - 1) * hop + nfft, "iSTFT length past the last frame");
        let ifft = RealFftPlanner::<f64>::new().plan_fft_inverse(nfft);
        let scale = 1.0 / nfft as f64;
        // Windowed inverse FFT of every frame, both channels: (frames, 2, nfft).
        let mut blocks = vec![0f64; frames * 2 * nfft];
        blocks.par_chunks_mut(2 * nfft).enumerate().for_each_init(
            || (ifft.make_input_vec(), ifft.make_output_vec(), ifft.make_scratch_vec()),
            |(inp, outp, scratch), (t, blk)| {
                let row = &y[t * bins * 4..(t + 1) * bins * 4];
                for s in 0..2 {
                    for (f, c) in inp.iter_mut().enumerate() {
                        *c = Complex::new(row[f * 4 + s * 2] as f64, row[f * 4 + s * 2 + 1] as f64);
                    }
                    // c2r ignores the imaginary parts of the DC and Nyquist bins.
                    inp[0].im = 0.0;
                    inp[bins - 1].im = 0.0;
                    ifft.process_with_scratch(inp, outp, scratch).unwrap();
                    for ((o, v), w) in blk[s * nfft..(s + 1) * nfft].iter_mut().zip(outp.iter()).zip(&self.window) {
                        *o = v * scale * w;
                    }
                }
            },
        );
        let mut out = vec![0.0f32; 2 * len];
        out.par_chunks_mut(4096).enumerate().for_each(|(ci, chunk)| {
            for (k, o) in chunk.iter_mut().enumerate() {
                let i = ci * 4096 + k;
                let (s, i) = (i / len, i % len);
                let n = i + nfft / 2; // position in the overlap-added signal
                let f_lo = if n + 1 > nfft { (n + 1 - nfft).div_ceil(hop) } else { 0 };
                let f_hi = (n / hop).min(frames - 1);
                let (mut acc, mut env) = (0f64, 0f64);
                for t in f_lo..=f_hi {
                    let j = n - t * hop;
                    acc += blocks[(t * 2 + s) * nfft + j];
                    env += self.window[j] * self.window[j];
                }
                *o = (acc / env) as f32;
            }
        });
        out
    }
}

/// RMSNorm of one row (F.normalize(x) * scale * gamma) into `o`.
#[inline]
pub fn rms_norm_row(x: &[f32], o: &mut [f32], scale: f32, gamma: &[f32]) {
    crate::simd::rms_norm_row(x, o, scale, gamma);
}

/// tanh in f32 (Cephes tanhf: odd polynomial below 0.625, 1 - 2 / (e^2|x| + 1) above), branch-free.
#[inline(always)]
pub fn tanh_g<F: MulAdd>(x: f32) -> f32 {
    let a = x.abs();
    let z = x * x;
    let mut p = F::fma(-5.704_988_7e-3, z, 2.063_908_9e-2);
    p = F::fma(p, z, -5.373_971_6e-2);
    p = F::fma(p, z, 1.333_144_2e-1);
    p = F::fma(p, z, -3.333_328_2e-1);
    let small = F::fma(p * z, x, x);
    let e = exp_g::<F>(2.0 * a);
    let big = (1.0 - 2.0 / (e + 1.0)).copysign(x);
    if a < 0.625 { small } else { big }
}

/// v = tanh(v + b), one row.
#[inline]
fn bias_tanh_row(v: &mut [f32], b: &[f32]) {
    crate::simd::bias_tanh_row(v, b);
}

/// v = GELU(v + b), one row.
#[inline]
fn bias_gelu_row(v: &mut [f32], b: &[f32]) {
    crate::simd::bias_gelu_row(v, b);
}

simd_fn! {
/// x += o + b, one row.
fn residual_bias_row(x: &mut [f32], o: &[f32], b: &[f32]) {
    for i in 0..x.len() {
        x[i] += o[i] + b[i];
    }
}
}

/// GLU of (a + ba, g + bg): o = (a + ba) * sigmoid(g + bg).
#[inline]
fn glu_bias_row(o: &mut [f32], a: &[f32], g: &[f32], ba: &[f32], bg: &[f32]) {
    crate::simd::glu_bias_row(o, a, g, ba, bg);
}

/// exp(scale * row - max) in place (weights below e^-40 set to 0), returning 1 / sum.
#[inline]
fn softmax_unnorm(row: &mut [f32], scale: f32) -> f32 {
    crate::simd::softmax_unnorm(row, scale)
}

simd_fn! {
/// The exp pass of `softmax_unnorm` alone (micro-benchmarks).
fn exp_pass_row(row: &mut [f32], scale: f32, mx: f32) {
    for v in row.iter_mut() {
        let x = *v * scale - mx;
        *v = if x < -40.0 { 0.0 } else { exp_g::<F>(x.max(-40.0)) };
    }
}
}

/// Rotary embedding tables (rotary_embedding_torch 0.3.5, `freqs_for='lang'`, interleaved pairs):
/// angle(p, i) = float32(p) * freqs[i] in float32; cos / sin of it rounded to float32.
struct Rope {
    len: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Rope {
    fn new(len: usize, freqs: &[f32]) -> Self {
        let h = freqs.len();
        let mut cos = vec![0.0f32; len * h];
        let mut sin = vec![0.0f32; len * h];
        for p in 0..len {
            for (i, &f) in freqs.iter().enumerate() {
                let a = (p as f32 * f) as f64;
                cos[p * h + i] = a.cos() as f32;
                sin[p * h + i] = a.sin() as f32;
            }
        }
        Rope { len, cos, sin }
    }
}

/// Linear weight stored either in FP32 (for BLAS / exact parity), per-row symmetric INT8 (`W8A8`),
/// or group-32 symmetric INT4 (`W4A8`).
enum Weight {
    F32(Vec<f32>),
    Q8(crate::quant::QMatrix),
    Q4(crate::quant::Q4Matrix),
}

impl Weight {
    fn from_f32(w: Vec<f32>, rows: usize, cols: usize, q8: bool) -> Self {
        if q8 {
            Weight::Q8(crate::quant::QMatrix::quantize(&w, rows, cols))
        } else {
            Weight::F32(w)
        }
    }

    fn len(&self) -> usize {
        match self {
            Weight::F32(v) => v.len(),
            Weight::Q8(q) => q.rows * q.cols,
            Weight::Q4(q) => q.rows * q.cols,
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn to_f32(&self) -> Option<std::borrow::Cow<'_, [f32]>> {
        match self {
            Weight::F32(v) => Some(std::borrow::Cow::Borrowed(v)),
            Weight::Q8(q) => Some(std::borrow::Cow::Owned(q.dequantize_f32())),
            Weight::Q4(_) => None,
        }
    }

    #[inline]
    fn matmul(&self, m: usize, n: usize, k: usize, a: &[f32], out: &mut [f32], qsc: &mut crate::quant::QScratch) {
        match self {
            Weight::F32(w) => sgemm_par(m, n, k, a, k, 1, w, 1, k, out, n, false, false),
            Weight::Q8(q) => q.matmul_f32(&a[..m * k], m, &mut out[..m * n], qsc),
            Weight::Q4(q) => q.matmul_f32(&a[..m * k], m, &mut out[..m * n], qsc),
        }
    }
}

/// One `Transformer` of depth 1: Attention (RMSNorm, qkv, rotary, attention, gates, to_out),
/// FeedForward (RMSNorm, Linear, GELU, Linear), each residual, then the output RMSNorm if any.
struct Block {
    attn_norm: Vec<f32>,
    /// to_qkv (3 * inner rows: q, k, v, each (head, dim_head)) then to_gates (heads rows).
    w_qkvg: Weight,
    b_gates: Vec<f32>,
    w_out: Weight,
    ff_norm: Vec<f32>,
    w1: Weight,
    b1: Vec<f32>,
    w2: Weight,
    b2: Vec<f32>,
    out_norm: Option<Vec<f32>>,
    freqs: Vec<f32>,
}

/// Per-task buffers.
#[derive(Default)]
struct Scratch {
    h: Vec<f32>,
    big: Vec<f32>,
    ao: Vec<f32>,
    o: Vec<f32>,
    scores: Vec<f32>,
    x: Vec<f32>,
    inv: Vec<f32>,
    qkv_h: Vec<f32>,
    head_o: Vec<f32>,
    qsc: crate::quant::QScratch,
}

fn grow(v: &mut Vec<f32>, n: usize) -> &mut [f32] {
    if v.len() < n {
        v.resize(n, 0.0);
    }
    &mut v[..n]
}

/// A tuning knob read once from the environment (benchmarks), else `default`. Shapes only: the
/// result never depends on the thread count.
fn knob(name: &str, cell: &'static std::sync::OnceLock<usize>, default: usize) -> usize {
    *cell.get_or_init(|| std::env::var(name).ok().and_then(|v| v.parse().ok()).filter(|&v| v > 0).unwrap_or(default))
}

/// Query rows per attention tile (the score tile is rows x seq_len); MR_ATTN_ROWS overrides.
fn attn_rows() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    knob("MR_ATTN_ROWS", &C, 256)
}

/// Optional half-window (in frames) for local/banded time attention; 0 = full attention.
/// Set via `set_attn_window` (CLI `--attn-window`) or `MR_ATTN_WINDOW`.
static ATTN_WINDOW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

pub fn set_attn_window(w: Option<usize>) {
    ATTN_WINDOW.store(w.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
}

fn attn_window() -> Option<usize> {
    let v = ATTN_WINDOW.load(std::sync::atomic::Ordering::Relaxed);
    let w = if v == usize::MAX {
        let env = std::env::var("MR_ATTN_WINDOW").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
        ATTN_WINDOW.store(env, std::sync::atomic::Ordering::Relaxed);
        env
    } else {
        v
    };
    (w > 0).then_some(w)
}

/// Optional W8A8 INT8 quantization for RoFormer linear weights (`--quant int8` or `MR_QUANT=int8`).
static QUANT_INT8: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn set_quant_int8(on: bool) {
    QUANT_INT8.store(if on { 1 } else { 0 }, std::sync::atomic::Ordering::Relaxed);
}

fn quant_int8() -> bool {
    let v = QUANT_INT8.load(std::sync::atomic::Ordering::Relaxed);
    if v == 2 {
        let on = std::env::var("MR_QUANT").ok().map(|s| s.eq_ignore_ascii_case("int8") || s == "q8").unwrap_or(false);
        QUANT_INT8.store(if on { 1 } else { 0 }, std::sync::atomic::Ordering::Relaxed);
        on
    } else {
        v == 1
    }
}

struct RawStore {
    f32: std::collections::HashMap<String, (Vec<usize>, Vec<f32>)>,
    q8: std::collections::HashMap<String, crate::quant::QMatrix>,
    q4: std::collections::HashMap<String, crate::quant::Q4Matrix>,
}

impl RawStore {
    fn from_safetensors(st: &mut SafeTensors) -> Self {
        let f32 = st.tensors.drain().map(|(k, t)| (k, (t.shape, t.data))).collect();
        RawStore {
            f32,
            q8: std::collections::HashMap::new(),
            q4: std::collections::HashMap::new(),
        }
    }

    fn load_stream(path: &Path, cfg: &Config, q8: bool) -> Result<Self, String> {
        use crate::weights::RawTensor;
        let mut store = RawStore {
            f32: std::collections::HashMap::new(),
            q8: std::collections::HashMap::new(),
            q4: std::collections::HashMap::new(),
        };
        let mut raw_i8: std::collections::HashMap<String, (Vec<usize>, Vec<i8>)> = std::collections::HashMap::new();
        let mut raw_u8: std::collections::HashMap<String, (Vec<usize>, Vec<u8>)> = std::collections::HashMap::new();
        let mut scales: std::collections::HashMap<String, Vec<f32>> = std::collections::HashMap::new();
        let last_mask_idx = 2 * (cfg.mask_estimator_linears - 1);
        SafeTensors::visit_raw(path, |name, shape, payload| {
            match payload {
                RawTensor::I8(bytes) => {
                    raw_i8.insert(name, (shape, bytes));
                }
                RawTensor::U8(bytes) => {
                    raw_u8.insert(name, (shape, bytes));
                }
                RawTensor::F32(data) => {
                    if let Some(base) = name.strip_suffix(".scale") {
                        scales.insert(base.to_string(), data);
                        return Ok(());
                    }
                    let should_q8 = q8
                        && shape.len() == 2
                        && (name.ends_with(".to_qkv.weight")
                            || name.ends_with(".to_gates.weight")
                            || name.ends_with(".to_out.0.weight")
                            || name.ends_with(".net.1.weight")
                            || name.ends_with(".net.4.weight")
                            || (name.starts_with("mask_estimators.")
                                && name.ends_with(".weight")
                                && name
                                    .rsplit('.')
                                    .nth(1)
                                    .and_then(|s| s.parse::<usize>().ok())
                                    .is_some_and(|idx| idx < last_mask_idx)));
                    if should_q8 {
                        let qm = crate::quant::QMatrix::quantize(&data, shape[0], shape[1]);
                        store.q8.insert(name, qm);
                    } else {
                        store.f32.insert(name, (shape, data));
                    }
                }
            }
            Ok(())
        })?;
        for (name, (shape, data)) in raw_i8 {
            if shape.len() != 2 {
                return Err(format!("{name}: expected 2D I8 tensor, got {shape:?}"));
            }
            let sc = scales.remove(&name).ok_or_else(|| format!("missing scale tensor {name}.scale"))?;
            store.q8.insert(name, crate::quant::QMatrix::from_i8(data, sc, shape[0], shape[1]));
        }
        for (name, (shape, packed)) in raw_u8 {
            if shape.len() != 2 {
                return Err(format!("{name}: expected 2D U8 Q4 tensor, got {shape:?}"));
            }
            let (rows, cols) = (shape[0], shape[1] * 2);
            let sc = scales.remove(&name).ok_or_else(|| format!("missing scale tensor {name}.scale"))?;
            store.q4.insert(name, crate::quant::Q4Matrix::from_packed(packed, sc, rows, cols));
        }
        if !scales.is_empty() {
            let mut left: Vec<_> = scales.keys().cloned().collect();
            left.sort();
            return Err(format!("orphan scale tensors: {left:?}"));
        }
        Ok(store)
    }

    fn take_f32(&mut self, name: &str, expected: &[usize]) -> Result<Vec<f32>, String> {
        let (shape, data) = self.f32.remove(name).ok_or_else(|| format!("missing weight {name}"))?;
        if shape != expected {
            return Err(format!("{name}: shape {shape:?}, expected {expected:?}"));
        }
        Ok(data)
    }

    fn take_weight(&mut self, name: &str, rows: usize, cols: usize, q8: bool) -> Result<Weight, String> {
        if let Some(q4) = self.q4.remove(name) {
            if q4.rows != rows || q4.cols != cols {
                return Err(format!("{name}: Q4 shape [{}, {}], expected [{rows}, {cols}]", q4.rows, q4.cols));
            }
            return Ok(Weight::Q4(q4));
        }
        if let Some(qm) = self.q8.remove(name) {
            if qm.rows != rows || qm.cols != cols {
                return Err(format!("{name}: Q8 shape [{}, {}], expected [{rows}, {cols}]", qm.rows, qm.cols));
            }
            return Ok(Weight::Q8(qm));
        }
        let data = self.take_f32(name, &[rows, cols])?;
        Ok(Weight::from_f32(data, rows, cols, q8))
    }

    fn is_empty(&self) -> bool {
        self.f32.is_empty() && self.q8.is_empty() && self.q4.is_empty()
    }

    fn leftover_keys(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.f32.keys().chain(self.q8.keys()).chain(self.q4.keys()).cloned().collect();
        keys.sort();
        keys
    }
}

impl Block {
    fn load(st: &mut RawStore, p: &str, dim: usize, heads: usize, dim_head: usize, hidden: usize, norm_output: bool, q8: bool) -> Result<Self, String> {
        let inner = heads * dim_head;
        let qkv_name = format!("{p}.layers.0.0.to_qkv.weight");
        let g_name = format!("{p}.layers.0.0.to_gates.weight");
        let w_qkvg = if q8 || st.q8.contains_key(&qkv_name) {
            let w_qkv = st.take_weight(&qkv_name, 3 * inner, dim, true)?;
            let w_g = st.take_weight(&g_name, heads, dim, true)?;
            match (w_qkv, w_g) {
                (Weight::Q8(a), Weight::Q8(b)) => Weight::Q8(a.concat_rows(b)),
                _ => return Err(format!("{qkv_name}: mixed weight precision in to_qkv/to_gates")),
            }
        } else {
            let mut w = st.take_f32(&qkv_name, &[3 * inner, dim])?;
            w.extend_from_slice(&st.take_f32(&g_name, &[heads, dim])?);
            Weight::F32(w)
        };
        let b = Block {
            attn_norm: st.take_f32(&format!("{p}.layers.0.0.norm.gamma"), &[dim])?,
            w_qkvg,
            b_gates: st.take_f32(&format!("{p}.layers.0.0.to_gates.bias"), &[heads])?,
            w_out: st.take_weight(&format!("{p}.layers.0.0.to_out.0.weight"), dim, inner, q8)?,
            ff_norm: st.take_f32(&format!("{p}.layers.0.1.net.0.gamma"), &[dim])?,
            w1: st.take_weight(&format!("{p}.layers.0.1.net.1.weight"), hidden, dim, q8)?,
            b1: st.take_f32(&format!("{p}.layers.0.1.net.1.bias"), &[hidden])?,
            w2: st.take_weight(&format!("{p}.layers.0.1.net.4.weight"), dim, hidden, q8)?,
            b2: st.take_f32(&format!("{p}.layers.0.1.net.4.bias"), &[dim])?,
            out_norm: if norm_output { Some(st.take_f32(&format!("{p}.norm.gamma"), &[dim])?) } else { None },
            freqs: st.take_f32(&format!("{p}.layers.0.0.rotary_embed.freqs"), &[dim_head / 2])?,
        };
        assert_eq!(b.b_gates.len(), heads);
        Ok(b)
    }

    /// x: `nseq` sequences of `len` tokens, (nseq * len, dim) row-major, transformed in place.
    /// `window`: optional half-window for local/banded attention (time transformer only).
    fn forward(&self, x: &mut [f32], len: usize, rope: &Rope, heads: usize, dim_head: usize, window: Option<usize>, sc: &mut Scratch) {
        let dim = self.attn_norm.len();
        let n = x.len() / dim;
        let inner = heads * dim_head;
        let wq = 3 * inner + heads; // qkv + gates columns
        let hidden = self.b1.len();
        let scale = (dim as f64).sqrt() as f32;
        debug_assert_eq!(rope.len, len);
        // Attention.
        let h = grow(&mut sc.h, n * dim);
        rms_norm_rows(x, h, dim, scale, &self.attn_norm);
        let big = grow(&mut sc.big, n * wq.max(hidden));
        {
            let _p = prof::gemm(prof::PROJ, n, wq, dim);
            self.w_qkvg.matmul(n, wq, dim, h, big, &mut sc.qsc);
        }
        let ao = grow(&mut sc.ao, n * inner);
        let rows = attn_rows();
        let tile = grow(&mut sc.scores, rows.min(len) * len);
        // One head at a time: 3 * len * dim_head fits in L2 cache (~1.3 MB for Mega 20s)
        // and stays hot from RoPE/pack straight into QK^T and AV.
        let qkv_h = grow(&mut sc.qkv_h, 3 * len * dim_head);
        let (qh, kv_h) = qkv_h.split_at_mut(len * dim_head);
        let (kh, vh) = kv_h.split_at_mut(len * dim_head);
        let head_o = grow(&mut sc.head_o, rows.min(len) * dim_head);
        let sm = 1.0 / (dim_head as f32).sqrt();
        let half_dh = dim_head / 2;
        for s0 in (0..n).step_by(len) {
            for hd in 0..heads {
                // Fused RoPE + contiguous packing for this head (3 sequential write streams).
                {
                    let _p = prof::scope(prof::ROPE);
                    let q_off = hd * dim_head;
                    let k_off = inner + q_off;
                    let v_off = 2 * inner + q_off;
                    for p in 0..len {
                        let base = (s0 + p) * wq;
                        let dst_off = p * dim_head;
                        let cos = &rope.cos[p * half_dh..(p + 1) * half_dh];
                        let sin = &rope.sin[p * half_dh..(p + 1) * half_dh];
                        crate::simd::rope_copy_head(&big[base + q_off..base + q_off + dim_head], &mut qh[dst_off..dst_off + dim_head], cos, sin);
                        crate::simd::rope_copy_head(&big[base + k_off..base + k_off + dim_head], &mut kh[dst_off..dst_off + dim_head], cos, sin);
                        vh[dst_off..dst_off + dim_head].copy_from_slice(&big[base + v_off..base + v_off + dim_head]);
                    }
                }
                let bg = self.b_gates[hd];
                for r0 in (0..len).step_by(rows) {
                    let m = rows.min(len - r0);
                    let (k_lo, k_hi) = match window {
                        Some(w) => (r0.saturating_sub(w), (r0 + m + w).min(len)),
                        None => (0, len),
                    };
                    let k_len = k_hi - k_lo;
                    let t = &mut tile[..m * k_len];
                    {
                        let _p = prof::gemm(prof::QK, m, k_len, dim_head);
                        sgemm_par(m, k_len, dim_head, &qh[r0 * dim_head..], dim_head, 1, &kh[k_lo * dim_head..], 1, dim_head, t, k_len, false, false);
                    }
                    let inv = &mut sc.inv;
                    {
                        let _p = prof::scope(prof::SOFTMAX);
                        inv.clear();
                        inv.extend(t.chunks_exact_mut(k_len).map(|row| softmax_unnorm(row, sm)));
                    }
                    let ob = &mut head_o[..m * dim_head];
                    {
                        let _p = prof::gemm(prof::AV, m, dim_head, k_len);
                        sgemm_par(m, dim_head, k_len, t, k_len, 1, &vh[k_lo * dim_head..], dim_head, 1, ob, dim_head, false, false);
                    }
                    // Fused softmax normalisation + per-head sigmoid gate + write to `ao`.
                    {
                        let _p = prof::scope(prof::GATES);
                        for (r, &inv_s) in inv.iter().enumerate() {
                            let g = big[(s0 + r0 + r) * wq + 3 * inner + hd] + bg;
                            let scale_g = inv_s * sigmoid_g::<crate::ops::Native>(g);
                            let dst = &mut ao[(s0 + r0 + r) * inner + hd * dim_head..(s0 + r0 + r) * inner + (hd + 1) * dim_head];
                            crate::simd::scale_copy(&ob[r * dim_head..(r + 1) * dim_head], dst, scale_g);
                        }
                    }
                }
            }
        }
        let o = grow(&mut sc.o, n * dim);
        {
            let _p = prof::gemm(prof::PROJ, n, dim, inner);
            self.w_out.matmul(n, dim, inner, ao, o, &mut sc.qsc);
        }
        {
            let _p = prof::scope(prof::COPY);
            add_assign(x, o);
        }
        // Feed-forward.
        rms_norm_rows(x, h, dim, scale, &self.ff_norm);
        let f = &mut big[..n * hidden];
        {
            let _p = prof::gemm(prof::FF, n, hidden, dim);
            self.w1.matmul(n, hidden, dim, h, f, &mut sc.qsc);
        }
        {
            let _p = prof::scope(prof::ACT);
            f.chunks_exact_mut(hidden).for_each(|r| bias_gelu_row(r, &self.b1));
        }
        {
            let _p = prof::gemm(prof::FF, n, dim, hidden);
            self.w2.matmul(n, dim, hidden, f, o, &mut sc.qsc);
        }
        {
            let _p = prof::scope(prof::COPY);
            for (xr, or) in x.chunks_exact_mut(dim).zip(o.chunks_exact(dim)) {
                residual_bias_row(xr, or, &self.b2);
            }
        }
        // Output norm.
        if let Some(g) = &self.out_norm {
            rms_norm_rows(x, h, dim, scale, g);
            let _p = prof::scope(prof::COPY);
            x.copy_from_slice(&h[..n * dim]);
        }
    }
}

/// RMSNorm of every `dim`-row of x into o.
fn rms_norm_rows(x: &[f32], o: &mut [f32], dim: usize, scale: f32, gamma: &[f32]) {
    let _p = prof::scope(prof::NORM);
    for (xr, hr) in x.chunks_exact(dim).zip(o.chunks_exact_mut(dim)) {
        rms_norm_row(xr, hr, scale, gamma);
    }
}

/// Band split for one band: RMSNorm(dim_in) + Linear(dim_in, dim).
struct BandIn {
    f0: usize,
    nf: usize,
    gamma: Vec<f32>,
    w: Vec<f32>,
    b: Vec<f32>,
}

/// Mask estimator MLP for one band: dim -> hidden (-> hidden ...) -> 2 * dim_in, tanh between
/// the layers, GLU after the last. (weight (out, in), bias) per layer.
struct BandOut {
    layers: Vec<(Weight, Vec<f32>)>,
}

/// A RoFormer separator (Kim's Mel-Band RoFormer or a BS-RoFormer; see the module doc).
pub struct Roformer {
    pub cfg: Config,
    spec: Spec,
    band_in: Vec<BandIn>,
    layers: Vec<(Block, Block)>,
    final_norm: Option<Vec<f32>>,
    /// Per mask head, per band.
    band_out: Vec<Vec<BandOut>>,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    metal: Option<crate::metal::MetalStack>,
}

/// The name this port started with (Kim's model only).
pub type MelRoformer = Roformer;

/// Frames per frequency-transformer task (60 bands each): fixed, so results do not depend on
/// the thread count; MR_FREQ_GROUP overrides.
fn freq_group() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    knob("MR_FREQ_GROUP", &C, 16)
}

impl Roformer {
    /// Loads `<dir>/<model>.json` and `<dir>/<name>.safetensors` (float32 or float16), where
    /// <model> is `name` up to its first '-' (melroformer-f16 -> melroformer.json).
    /// `$<MODEL>_WEIGHTS` overrides the name for measurements (MELROFORMER_WEIGHTS=melroformer-f32,
    /// MEGAGUITAR_WEIGHTS=megaguitar-f32).
    pub fn load(dir: impl AsRef<Path>, name: &str) -> Result<Self, String> {
        let dir = dir.as_ref();
        let model = name.split('-').next().unwrap_or(name).to_string();
        let name = std::env::var(format!("{}_WEIGHTS", model.to_uppercase())).unwrap_or_else(|_| name.to_string());
        let cfg = Config::load(dir.join(format!("{model}.json")))?;
        let q8 = quant_int8();
        let path = dir.join(format!("{name}.safetensors"));
        let mut store = RawStore::load_stream(&path, &cfg, q8)?;
        let m = Self::from_store(cfg, &mut store, q8)?;
        if !store.is_empty() {
            return Err(format!("unused weights: {:?}", store.leftover_keys()));
        }
        Ok(m)
    }

    #[allow(dead_code)]
    fn from_weights(cfg: Config, st: &mut SafeTensors) -> Result<Self, String> {
        let q8 = quant_int8();
        let mut store = RawStore::from_safetensors(st);
        Self::from_store(cfg, &mut store, q8)
    }

    fn from_store(cfg: Config, st: &mut RawStore, q8: bool) -> Result<Self, String> {
        let dim = cfg.dim;
        let mut band_in = vec![];
        let mut band_out: Vec<Vec<BandOut>> = (0..cfg.num_stems).map(|_| vec![]).collect();
        let hid = cfg.mask_estimator_hidden;
        for (b, bins) in cfg.bands.iter().enumerate() {
            let din = 4 * bins.len();
            let p = format!("band_split.to_features.{b}");
            band_in.push(BandIn {
                f0: bins[0],
                nf: bins.len(),
                gamma: st.take_f32(&format!("{p}.0.gamma"), &[din])?,
                w: st.take_f32(&format!("{p}.1.weight"), &[dim, din])?,
                b: st.take_f32(&format!("{p}.1.bias"), &[dim])?,
            });
            for (h, head) in band_out.iter_mut().enumerate() {
                let p = format!("mask_estimators.{h}.to_freqs.{b}.0");
                let nl = cfg.mask_estimator_linears;
                let layers = (0..nl)
                    .map(|j| {
                        let (o, i) = (if j + 1 == nl { 2 * din } else { hid }, if j == 0 { dim } else { hid });
                        // Keep the final mask projection in FP32 for full phase/magnitude precision.
                        let w = st.take_weight(&format!("{p}.{}.weight", 2 * j), o, i, q8 && j + 1 < nl)?;
                        let bias = st.take_f32(&format!("{p}.{}.bias", 2 * j), &[o])?;
                        Ok((w, bias))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                head.push(BandOut { layers });
            }
        }
        let final_norm = if cfg.final_norm { Some(st.take_f32("final_norm.gamma", &[dim])?) } else { None };
        let no = cfg.transformer_norm_output;
        let hidden = cfg.ff_mult * dim;
        let layers = (0..cfg.depth)
            .map(|i| {
                Ok((
                    Block::load(st, &format!("layers.{i}.0"), dim, cfg.heads, cfg.dim_head, hidden, no, q8)?,
                    Block::load(st, &format!("layers.{i}.1"), dim, cfg.heads, cfg.dim_head, hidden, no, q8)?,
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let inner = cfg.heads * cfg.dim_head;
        for (t, f) in &layers {
            for b in [t, f] {
                if b.w_qkvg.len() != (3 * inner + cfg.heads) * dim || b.w_out.len() != dim * inner || b.w1.len() != cfg.ff_mult * dim * dim || b.freqs.len() != cfg.dim_head / 2 {
                    return Err("transformer weight shapes".into());
                }
            }
        }
        let spec = Spec::new(cfg.stft_n_fft, cfg.stft_hop_length);
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let metal = if q8 {
            None
        } else {
            let m = crate::metal::MetalStack::new(
                cfg.depth,
                dim,
                cfg.heads,
                cfg.dim_head,
                hidden,
                cfg.num_bands,
                cfg.transformer_norm_output,
                final_norm.as_deref(),
            );
            if let Some(ref m) = m {
                for (i, (tb, fb)) in layers.iter().enumerate() {
                    m.set_block(
                        i,
                        false,
                        &tb.attn_norm,
                        &tb.w_qkvg.to_f32().unwrap(),
                        &tb.b_gates,
                        &tb.w_out.to_f32().unwrap(),
                        &tb.ff_norm,
                        &tb.w1.to_f32().unwrap(),
                        &tb.b1,
                        &tb.w2.to_f32().unwrap(),
                        &tb.b2,
                        tb.out_norm.as_deref(),
                    );
                    m.set_block(
                        i,
                        true,
                        &fb.attn_norm,
                        &fb.w_qkvg.to_f32().unwrap(),
                        &fb.b_gates,
                        &fb.w_out.to_f32().unwrap(),
                        &fb.ff_norm,
                        &fb.w1.to_f32().unwrap(),
                        &fb.b1,
                        &fb.w2.to_f32().unwrap(),
                        &fb.b2,
                        fb.out_norm.as_deref(),
                    );
                }
            }
            m
        };
        Ok(Roformer {
            cfg,
            spec,
            band_in,
            layers,
            final_norm,
            band_out,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            metal,
        })
    }

    /// Layer i's time transformer on x (band, frame, dim): one task per band.
    fn time_layer(&self, i: usize, x: &mut [f32], frames: usize, rope: &Rope) {
        let (dim, heads, dh) = (self.cfg.dim, self.cfg.heads, self.cfg.dim_head);
        let win = attn_window();
        prof::part(1);
        x.par_chunks_mut(frames * dim).for_each_init(Scratch::default, |sc, xb| self.layers[i].0.forward(xb, frames, rope, heads, dh, win, sc));
    }

    /// Layer i's frequency transformer on x (band, frame, dim): tasks of `freq_group()` frames, each
    /// gathering its (frame, band) tokens, transforming them and scattering them back.
    fn freq_layer(&self, i: usize, x: &mut [f32], frames: usize, rope: &Rope) {
        let (dim, heads, dh, nb) = (self.cfg.dim, self.cfg.heads, self.cfg.dim_head, self.cfg.num_bands);
        assert_eq!(x.len(), nb * frames * dim);
        prof::part(2);
        let fb = &self.layers[i].1;
        let xp = SendPtr(x.as_mut_ptr());
        let fg = freq_group();
        (0..frames.div_ceil(fg)).into_par_iter().for_each_init(Scratch::default, |sc, g| {
            let t0 = g * fg;
            let gt = fg.min(frames - t0);
            let mut loc = std::mem::take(&mut sc.x);
            let l = grow(&mut loc, gt * nb * dim);
            // SAFETY: task g reads and writes only tokens (b, t) with t in [t0, t0 + gt).
            let row = |b: usize, t: usize| unsafe { std::slice::from_raw_parts_mut(xp.get().add((b * frames + t) * dim), dim) };
            {
                let _p = prof::scope(prof::COPY);
                for t in 0..gt {
                    for b in 0..nb {
                        l[(t * nb + b) * dim..(t * nb + b + 1) * dim].copy_from_slice(row(b, t0 + t));
                    }
                }
            }
            fb.forward(l, nb, rope, heads, dh, None, sc);
            let _p = prof::scope(prof::COPY);
            for t in 0..gt {
                for b in 0..nb {
                    row(b, t0 + t).copy_from_slice(&l[(t * nb + b) * dim..(t * nb + b + 1) * dim]);
                }
            }
            sc.x = loc;
        });
    }

    /// Runs transformer `i` (time or frequency) alone on x in PyTorch's layout for its input -
    /// (band, frame, dim) for time, (frame, band, dim) for frequency - returning the same layout
    /// (the parity check's isolated per-layer comparison).
    pub fn transformer(&self, i: usize, freq: bool, x: &Tensor) -> Tensor {
        let (nb, dim) = (self.cfg.num_bands, self.cfg.dim);
        if freq {
            let frames = x.shape[0];
            let mut b = frame_to_band(&x.data, nb, frames, dim);
            self.freq_layer(i, &mut b, frames, &Rope::new(nb, &self.layers[i].1.freqs));
            Tensor::new(&x.shape, band_to_frame(&b, nb, frames, dim))
        } else {
            let frames = x.shape[1];
            let mut b = x.data.clone();
            self.time_layer(i, &mut b, frames, &Rope::new(frames, &self.layers[i].0.freqs));
            Tensor::new(&x.shape, b)
        }
    }

    /// The output stems: each head's target (vocals, guitar; drums, bass, ...), then the mix minus
    /// all of them.
    pub fn sources(&self) -> &[String] {
        &self.cfg.sources
    }

    /// Number of mask heads (stems per forward).
    pub fn num_heads(&self) -> usize {
        self.band_out.len()
    }

    /// One chunk: `mix` is 2 channels x len samples; returns every head's stem, (heads, 2, len).
    /// The backbone runs once; each head masks the same STFT (`head`).
    pub fn forward(&self, mix: &[f32], tr: &mut Tracer) -> Vec<f32> {
        let len = mix.len() / 2;
        let (spec, x, frames) = self.backbone(mix, tr);
        let n = self.num_heads();
        let mut x = Some(x);
        let mut spec = Some(spec);
        let mut out = Vec::with_capacity(n * 2 * len);
        for h in 0..n {
            let tag = if n == 1 { String::new() } else { format!(".{h}") };
            let masks = self.masks(h, x.as_deref().unwrap(), frames, &tag, tr);
            // The last head takes the spectrum and frees the tokens first (one head: as before
            // there were several).
            let y = if h + 1 == n {
                x = None;
                spec.take().unwrap()
            } else {
                spec.clone().unwrap()
            };
            let stem = self.apply(&masks, y, frames, len, &tag, tr);
            if n == 1 {
                return stem;
            }
            out.extend_from_slice(&stem);
        }
        drop(x);
        out
    }

    /// STFT, band split, transformers and final norm of one chunk: (spectrum (frames, bins, 2,
    /// 2), tokens (band, frame, dim), frames).
    fn backbone(&self, mix: &[f32], tr: &mut Tracer) -> (Vec<f32>, Vec<f32>, usize) {
        let cfg = &self.cfg;
        let len = mix.len() / 2;
        let (dim, nb) = (cfg.dim, cfg.num_bands);
        let bins = self.spec.bins();
        let frames = self.spec.frames(len);
        let spec = self.spec.stft(mix, len);
        if tr.on() {
            // torch layout (channel, bin, frame, re/im)
            let mut t = vec![0.0f32; spec.len()];
            for fr in 0..frames {
                for f in 0..bins {
                    for s in 0..2 {
                        for c in 0..2 {
                            t[((s * bins + f) * frames + fr) * 2 + c] = spec[((fr * bins + f) * 2 + s) * 2 + c];
                        }
                    }
                }
            }
            tr.emit("stft", &Tensor::new(&[2, bins, frames, 2], t));
        }

        // Band split -> x: (band, frame, dim).
        let mut x = vec![0.0f32; nb * frames * dim];
        prof::part(0);
        x.par_chunks_mut(frames * dim).zip(&self.band_in).for_each_init(Vec::new, |buf, (xb, bi)| {
            let din = 4 * bi.nf;
            let inp = grow(buf, frames * din);
            {
                let _p = prof::scope(prof::NORM);
                for (t, row) in inp.chunks_exact_mut(din).enumerate() {
                    let src = &spec[(t * bins + bi.f0) * 4..(t * bins + bi.f0) * 4 + din];
                    rms_norm_row(src, row, (din as f64).sqrt() as f32, &bi.gamma);
                }
            }
            let _p = prof::gemm(prof::SPLIT, frames, dim, din);
            sgemm_par(frames, dim, din, inp, din, 1, &bi.w, 1, din, xb, dim, false, false);
            for r in xb.chunks_exact_mut(dim) {
                add_assign(r, &bi.b);
            }
        });
        if tr.on() {
            tr.emit("band_split", &Tensor::new(&[frames, nb, dim], band_to_frame(&x, nb, frames, dim)));
        }

        let rope_t = Rope::new(frames, &self.layers[0].0.freqs);
        let rope_f = Rope::new(nb, &self.layers[0].1.freqs);
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if !tr.on() {
            if let Some(ref m) = self.metal {
                prof::part(1);
                let _p = prof::scope(prof::PROJ);
                if m.run_stack(&mut x, frames, &rope_t.cos, &rope_t.sin, &rope_f.cos, &rope_f.sin, attn_window().unwrap_or(0)) {
                    return (spec, x, frames);
                }
            }
        }
        for i in 0..self.layers.len() {
            self.time_layer(i, &mut x, frames, &rope_t);
            if tr.on() {
                tr.emit(&format!("layers.{i}.time"), &Tensor::new(&[nb, frames, dim], x.clone()));
            }
            self.freq_layer(i, &mut x, frames, &rope_f);
            if tr.on() {
                tr.emit(&format!("layers.{i}.freq"), &Tensor::new(&[frames, nb, dim], band_to_frame(&x, nb, frames, dim)));
            }
        }
        if let Some(g) = &self.final_norm {
            prof::part(3);
            let scale = (dim as f64).sqrt() as f32;
            x.par_chunks_mut(frames * dim).for_each_init(Vec::new, |buf, xb| {
                let h = grow(buf, frames * dim);
                rms_norm_rows(xb, h, dim, scale, g);
                xb.copy_from_slice(h);
            });
            if tr.on() {
                tr.emit("final_norm", &Tensor::new(&[frames, nb, dim], band_to_frame(&x, nb, frames, dim)));
            }
        }

        (spec, x, frames)
    }

    /// Mask head `h` on the backbone's tokens `x`: per band, (frames, dim_in) complex masks. `tag`
    /// suffixes the traced name ("" for one head).
    fn masks(&self, h: usize, x: &[f32], frames: usize, tag: &str, tr: &mut Tracer) -> Vec<Vec<f32>> {
        let dim = self.cfg.dim;
        // Mask estimators: per band (frames, dim_in) complex masks, (bin, channel, re/im) per frame.
        prof::part(3);
        let masks: Vec<Vec<f32>> = {
            x.par_chunks(frames * dim)
                .zip(self.band_out[h].par_iter().zip(&self.band_in))
                .map_init(
                    || (Vec::new(), Vec::new(), crate::quant::QScratch::default()),
                    |(h1, h2, qsc), (xb, (bo, bi))| {
                        let hid = bo.layers[0].1.len();
                        let din = 4 * bi.nf;
                        let nl = bo.layers.len();
                        // Hidden activations ping-pong between the two buffers: `a` holds the
                        // current layer's input, the GEMM writes `b`, then they swap.
                        let n = frames * hid.max(2 * din);
                        let (mut a, mut b) = (grow(h1, n), grow(h2, n));
                        let (w, bias) = &bo.layers[0];
                        {
                            let _p = prof::gemm(prof::MASKMLP, frames, hid, dim);
                            w.matmul(frames, hid, dim, xb, a, qsc);
                        }
                        {
                            let _p = prof::scope(prof::ACT);
                            a[..frames * hid].chunks_exact_mut(hid).for_each(|r| bias_tanh_row(r, bias));
                        }
                        for (w, bias) in &bo.layers[1..nl - 1] {
                            {
                                let _p = prof::gemm(prof::MASKMLP, frames, hid, hid);
                                w.matmul(frames, hid, hid, a, b, qsc);
                            }
                            {
                                let _p = prof::scope(prof::ACT);
                                b[..frames * hid].chunks_exact_mut(hid).for_each(|r| bias_tanh_row(r, bias));
                            }
                            std::mem::swap(&mut a, &mut b);
                        }
                        let (w3, b3) = &bo.layers[nl - 1];
                        let o = &mut b[..frames * 2 * din];
                        {
                            let _p = prof::gemm(prof::MASKMLP, frames, 2 * din, hid);
                            w3.matmul(frames, 2 * din, hid, a, o, qsc);
                        }
                        let _p = prof::scope(prof::ACT);
                        let mut m = vec![0.0f32; frames * din];
                        for (mr, or) in m.chunks_exact_mut(din).zip(o.chunks_exact(2 * din)) {
                            glu_bias_row(mr, &or[..din], &or[din..], &b3[..din], &b3[din..]);
                        }
                        m
                    },
                )
                .collect()
        };
        if tr.on() {
            let tot: usize = masks.iter().map(|m| m.len() / frames).sum();
            let mut t = Vec::with_capacity(frames * tot);
            for fr in 0..frames {
                for m in &masks {
                    let din = m.len() / frames;
                    t.extend_from_slice(&m[fr * din..(fr + 1) * din]);
                }
            }
            tr.emit(&format!("mask{tag}"), &Tensor::new(&[frames, tot], t));
        }
        masks
    }

    /// One head's masks applied to the chunk's spectrum `spec` (consumed), then the iSTFT: the
    /// head's stem, 2 x len.
    fn apply(&self, masks: &[Vec<f32>], spec: Vec<f32>, frames: usize, len: usize, tag: &str, tr: &mut Tracer) -> Vec<f32> {
        let cfg = &self.cfg;
        let bins = self.spec.bins();
        // Average the masks of bins in several bands, apply (complex multiply), iSTFT.
        prof::part(0);
        let mut y = spec;
        {
            let nbpf = &cfg.num_bands_per_freq;
            let zero_dc = cfg.zero_dc;
            y.par_chunks_mut(bins * 4).enumerate().for_each(|(t, row)| {
                let _p = prof::scope(prof::APPLY);
                let mut acc = vec![0.0f32; bins * 4];
                for (m, bi) in masks.iter().zip(&self.band_in) {
                    let din = 4 * bi.nf;
                    for (a, v) in acc[bi.f0 * 4..bi.f0 * 4 + din].iter_mut().zip(&m[t * din..(t + 1) * din]) {
                        *a += v;
                    }
                }
                for f in 0..bins {
                    let d = nbpf[f] as f32;
                    for s in 0..2 {
                        let i = f * 4 + s * 2;
                        let (mr, mi) = (acc[i] / d, acc[i + 1] / d);
                        let (xr, xi) = (row[i], row[i + 1]);
                        row[i] = xr * mr - xi * mi;
                        row[i + 1] = xr * mi + xi * mr;
                    }
                }
                if zero_dc {
                    row[..4].fill(0.0);
                }
            });
        }
        let out = self.spec.istft(&y, frames, len);
        tr.emit(&format!("output{tag}"), &Tensor::new(&[2, len], out.clone()));
        out
    }
}

/// Upstream `demix_track`'s chunking: chunk length C, step C / num_overlap, fades of C / 10 at
/// both ends of each chunk's window (none at the track's two ends), outputs overlap-added and
/// divided by the summed windows; the track is reflect-padded by C - step at both ends when it
/// is longer than twice that.
///
/// The two edge rules differ between Kim's `demix_track` and MSST's generic demix as
/// research/round4/r4_mega.py runs it (`msst`):
/// * a short last chunk is reflect-padded to C when longer than C/2 + 1 (Kim) or C/2 (MSST),
///   else zero-padded;
/// * the end fade is dropped (window ones) for the chunk with i + C >= total, unless it is the
///   first (Kim: `elif`), or for every chunk with i + step >= total, the first included (MSST).
pub struct Chunking {
    pub chunk: usize,
    pub step: usize,
    pub fade: usize,
    pub border: usize,
    pub msst: bool,
}

impl Chunking {
    pub fn new(cfg: &Config, num_overlap: usize) -> Result<Self, String> {
        Self::with_chunk(cfg, cfg.chunk_size, num_overlap)
    }

    /// `new` with another chunk length (samples; the model takes any length above n_fft / 2).
    pub fn with_chunk(cfg: &Config, c: usize, num_overlap: usize) -> Result<Self, String> {
        if c <= cfg.stft_n_fft / 2 || c < 10 {
            return Err(format!("chunk size must be above {} samples", (cfg.stft_n_fft / 2).max(9)));
        }
        if num_overlap == 0 || num_overlap > c {
            return Err(format!("num_overlap must be in 1..={c}"));
        }
        let step = c / num_overlap;
        Ok(Chunking { chunk: c, step, fade: c / 10, border: c - step, msst: cfg.demix == "msst" })
    }

    /// Fractional overlap in [0.0, 0.9] (e.g. 0.25 = 25% overlap, step = 0.75 * chunk),
    /// crossfading smoothly across the entire overlap region instead of forcing 50% overlap.
    pub fn with_overlap_ratio(cfg: &Config, c: usize, overlap_ratio: f32) -> Result<Self, String> {
        if c <= cfg.stft_n_fft / 2 || c < 10 {
            return Err(format!("chunk size must be above {} samples", (cfg.stft_n_fft / 2).max(9)));
        }
        if !(0.0..=0.9).contains(&overlap_ratio) || !overlap_ratio.is_finite() {
            return Err("overlap ratio must be in [0.0, 0.9]".into());
        }
        let step = (((1.0 - overlap_ratio as f64) * c as f64).round() as usize).clamp(1, c);
        let overlap_len = c - step;
        let fade = if overlap_len > 0 { overlap_len.min(c / 2) } else { c / 10 };
        Ok(Chunking { chunk: c, step, fade, border: overlap_len, msst: cfg.demix == "msst" })
    }

    fn padded(&self, len: usize) -> bool {
        self.border > 0 && len > 2 * self.border
    }

    /// Length of the (padded) track the chunks walk over.
    pub fn total(&self, len: usize) -> usize {
        if self.padded(len) { len + 2 * self.border } else { len }
    }

    /// Number of model forwards for a track of `len` samples.
    pub fn chunks(&self, len: usize) -> usize {
        self.total(len).div_ceil(self.step)
    }

    /// Drops the fades at the track's ends from chunk i's window (see the type's doc).
    fn edges(&self, w: &mut [f32], i: usize, total: usize) {
        let c = self.chunk;
        if i == 0 {
            w[..self.fade].fill(1.0);
        }
        if (self.msst && i + self.step >= total) || (!self.msst && i != 0 && i + c >= total) {
            w[c - self.fade..].fill(1.0);
        }
    }

    /// get_windowing_array: ones with linspace fades (torch.linspace's float32 arithmetic).
    fn window(&self) -> Vec<f32> {
        let (c, fade) = (self.chunk, self.fade);
        let lin = |start: f32, end: f32| -> Vec<f32> {
            if fade == 1 {
                return vec![start];
            }
            let step = (end - start) / (fade - 1) as f32;
            let half = fade / 2;
            (0..fade).map(|i| if i < half { start + step * i as f32 } else { end - step * (fade - i - 1) as f32 }).collect()
        };
        let mut w = vec![1.0f32; c];
        for (v, f) in w[c - fade..].iter_mut().zip(lin(1.0, 0.0)) {
            *v *= f;
        }
        for (v, f) in w[..fade].iter_mut().zip(lin(0.0, 1.0)) {
            *v *= f;
        }
        w
    }
}

/// Separates a track (2 channels x len, 44.1 kHz) as upstream's demix_track; returns the
/// vocals, 2 x len. `progress` is called after every chunk.
///
/// Streams: the padded track is read on demand (never copied), and each chunk's weighted output
/// is added into a one-chunk window; positions no later chunk reaches are divided by their summed
/// weights and written to the output as the walk goes (same operations, same order as upstream's
/// whole-track `result` / `counter` buffers).
pub fn separate(model: &MelRoformer, wav: &[f32], ch: &Chunking, progress: &mut dyn FnMut()) -> Vec<f32> {
    separate_with(wav, ch, &|part: &[f32]| model.forward(part, &mut Tracer::none()), progress)
}

/// `separate` with any chunk model (2 x chunk samples in, 2 x chunk out).
pub fn separate_with(wav: &[f32], ch: &Chunking, model: &dyn Fn(&[f32]) -> Vec<f32>, progress: &mut dyn FnMut()) -> Vec<f32> {
    let len = wav.len() / 2;
    let mut out = vec![0.0f32; 2 * len];
    separate_stream(wav, ch, model, progress, &mut |t0, l, r| {
        out[t0..t0 + l.len()].copy_from_slice(l);
        out[len + t0..len + t0 + r.len()].copy_from_slice(r);
    });
    out
}

/// `separate_with`, handing the vocals out as they are finalised: `emit(t0, left, right)` gets
/// track samples [t0, t0 + left.len()) of both channels, in order, covering the track once.
pub fn separate_stream(wav: &[f32], ch: &Chunking, model: &dyn Fn(&[f32]) -> Vec<f32>, progress: &mut dyn FnMut(), emit: &mut dyn FnMut(usize, &[f32], &[f32])) {
    separate_stream_n(wav, ch, 1, model, progress, &mut |t0, rows| emit(t0, rows[0], rows[1]));
}

/// `separate_stream` for a model with `nout` stems per forward ((nout, 2, chunk) out):
/// `emit(t0, rows)` gets rows[2 * stem + channel], each the same span of track samples. Each stem
/// is overlap-added exactly as a one-stem model's output would be (same operations, same order).
pub fn separate_stream_n(wav: &[f32], ch: &Chunking, nout: usize, model: &dyn Fn(&[f32]) -> Vec<f32>, progress: &mut dyn FnMut(), emit: &mut dyn FnMut(usize, &[&[f32]])) {
    let len = wav.len() / 2;
    let rows = 2 * nout;
    let c = ch.chunk;
    let total = ch.total(len);
    let border = if ch.padded(len) { ch.border } else { 0 };
    // Sample p of the (padded) track, channel s: reflect padding without edge repetition.
    let at = |s: usize, p: usize| -> f32 {
        let mut j = p as isize - border as isize;
        if j < 0 {
            j = -j;
        }
        if j >= len as isize {
            j = 2 * (len as isize - 1) - j;
        }
        wav[s * len + j as usize]
    };
    let base = ch.window();
    // Window [wbase, wbase + c) of upstream's result (2 rows per stem) and counter.
    let mut res = vec![0.0f32; rows * c];
    let mut cnt = vec![0.0f32; c];
    let mut wbase = 0usize;
    let mut fin = vec![0.0f32; rows * c];
    let mut flush = |res: &mut Vec<f32>, cnt: &mut Vec<f32>, wbase: &mut usize, upto: usize| {
        let w = upto - *wbase;
        if w == 0 {
            return;
        }
        assert!(w <= c);
        // The part of [wbase, upto) inside the track (padded positions border .. border + len).
        let (k0, k1) = (border.saturating_sub(*wbase).min(w), (border + len).saturating_sub(*wbase).min(w));
        for s in 0..rows {
            for k in k0..k1 {
                let v = res[s * c + k] / cnt[k];
                fin[s * c + k] = if v.is_nan() { 0.0 } else { v.clamp(f32::MIN, f32::MAX) };
            }
            res.copy_within(s * c + w..(s + 1) * c, s * c);
            res[(s + 1) * c - w..(s + 1) * c].fill(0.0);
        }
        if k0 < k1 {
            let out: Vec<&[f32]> = (0..rows).map(|s| &fin[s * c + k0..s * c + k1]).collect();
            emit(*wbase + k0 - border, &out);
        }
        cnt.copy_within(w.., 0);
        cnt[c - w..].fill(0.0);
        *wbase = upto;
    };
    let mut part = vec![0.0f32; 2 * c];
    let mut i = 0;
    while i < total {
        flush(&mut res, &mut cnt, &mut wbase, i);
        let length = c.min(total - i);
        let reflect_min = if ch.msst { c / 2 } else { c / 2 + 1 };
        part.par_chunks_mut(c).enumerate().for_each(|(s, row)| {
            for (q, v) in row.iter_mut().enumerate() {
                *v = if q < length {
                    at(s, i + q)
                } else if length > reflect_min {
                    at(s, i + 2 * (length - 1) - q) // reflect-pad the short last chunk
                } else {
                    0.0
                };
            }
        });
        let y = model(&part);
        assert_eq!(y.len(), rows * c, "model output: {nout} stems x 2 x chunk");
        progress();
        let mut w = base.clone();
        ch.edges(&mut w, i, total);
        let rel = i - wbase;
        for s in 0..rows {
            for q in 0..length {
                res[s * c + rel + q] += y[s * c + q] * w[q];
            }
        }
        for q in 0..length {
            cnt[rel + q] += w[q];
        }
        i += ch.step;
    }
    flush(&mut res, &mut cnt, &mut wbase, total);
}

/// (frame, band, dim) -> (band, frame, dim).
fn frame_to_band(x: &[f32], nb: usize, frames: usize, dim: usize) -> Vec<f32> {
    let mut o = vec![0.0f32; x.len()];
    for b in 0..nb {
        for t in 0..frames {
            o[(b * frames + t) * dim..(b * frames + t + 1) * dim].copy_from_slice(&x[(t * nb + b) * dim..(t * nb + b + 1) * dim]);
        }
    }
    o
}

/// (band, frame, dim) -> (frame, band, dim).
fn band_to_frame(x: &[f32], nb: usize, frames: usize, dim: usize) -> Vec<f32> {
    let mut o = vec![0.0f32; x.len()];
    for b in 0..nb {
        for t in 0..frames {
            o[(t * nb + b) * dim..(t * nb + b + 1) * dim].copy_from_slice(&x[(b * frames + t) * dim..(b * frames + t + 1) * dim]);
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{Fused, Unfused};

    fn tanh_worst<F: MulAdd>() -> f64 {
        let mut worst = 0f64;
        let mut x = -20.0f32;
        while x < 20.0 {
            let t = (x as f64).tanh();
            worst = worst.max((tanh_g::<F>(x) as f64 - t).abs() / t.abs().max(1e-30));
            x += 0.000_731;
        }
        worst
    }

    #[test]
    fn tanh_accuracy() {
        for (name, w) in [("unfused", tanh_worst::<Unfused>()), ("fused", tanh_worst::<Fused>())] {
            assert!(w < 4e-7, "tanh ({name}) rel err {w}");
        }
        assert_eq!(tanh_g::<Unfused>(0.0), 0.0);
        assert_eq!(tanh_g::<Unfused>(100.0), 1.0);
        assert_eq!(tanh_g::<Unfused>(-100.0), -1.0);
    }

    /// Upstream demix_track with whole-track buffers, literally (padded copy, result, counter).
    fn demix_reference(wav: &[f32], ch: &Chunking, model: &dyn Fn(&[f32]) -> Vec<f32>) -> Vec<f32> {
        let len = wav.len() / 2;
        let c = ch.chunk;
        let pad = ch.padded(len);
        let b = if pad { ch.border } else { 0 };
        let total = len + 2 * b;
        let refl = |j: isize, n: usize| -> usize {
            let j = if j < 0 { -j } else { j };
            (if j >= n as isize { 2 * (n as isize - 1) - j } else { j }) as usize
        };
        let mix: Vec<f32> = (0..2).flat_map(|s| (0..total).map(move |p| (s, p))).map(|(s, p)| wav[s * len + refl(p as isize - b as isize, len)]).collect();
        let w0 = ch.window();
        let mut result = vec![0.0f32; 2 * total];
        let mut counter = vec![0.0f32; total];
        let mut i = 0;
        while i < total {
            let length = c.min(total - i);
            let mut part = vec![0.0f32; 2 * c];
            for s in 0..2 {
                for q in 0..c {
                    part[s * c + q] = if q < length {
                        mix[s * total + i + q]
                    } else if (ch.msst && length > c / 2) || (!ch.msst && length > c / 2 + 1) {
                        mix[s * total + i + refl(q as isize, length)]
                    } else {
                        0.0
                    };
                }
            }
            let y = model(&part);
            let mut w = w0.clone();
            if ch.msst {
                // r4_mega.py: two independent ifs.
                if i == 0 {
                    w[..ch.fade].fill(1.0);
                }
                if i + ch.step >= total {
                    w[c - ch.fade..].fill(1.0);
                }
            } else if i == 0 {
                w[..ch.fade].fill(1.0);
            } else if i + c >= total {
                w[c - ch.fade..].fill(1.0);
            }
            for s in 0..2 {
                for q in 0..length {
                    result[s * total + i + q] += y[s * c + q] * w[q];
                }
            }
            for q in 0..length {
                counter[i + q] += w[q];
            }
            i += ch.step;
        }
        (0..2).flat_map(|s| (b..b + len).map(move |p| (s, p))).map(|(s, p)| {
            let v = result[s * total + p] / counter[p];
            if v.is_nan() { 0.0 } else { v }
        }).collect()
    }

    #[test]
    fn streamed_demix_matches_whole_track() {
        // A toy chunk "model" that depends on the position in the chunk, so misplaced chunks or
        // windows show; small chunks so every branch (padding, short last chunk reflect / zero
        // padded, one-chunk tracks) is reached.
        let model = |x: &[f32]| -> Vec<f32> { x.iter().enumerate().map(|(i, v)| v * 0.5 + (i % 7) as f32 * 1e-3).collect() };
        for (chunk, n, msst) in [(100usize, 2usize, false), (100, 4, false), (100, 1, false), (120, 3, false), (100, 2, true), (100, 4, true), (100, 1, true), (120, 3, true), (101, 2, true)] {
            let step = chunk / n;
            let ch = Chunking { chunk, step, fade: chunk / 10, border: chunk - step, msst };
            for len in [1usize, 2, 30, 52, 99, 100, 101, 150, 199, 200, 201, 260, 333, 1000, 1037] {
                let wav: Vec<f32> = (0..2 * len).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
                let mut calls = 0;
                let a = separate_with(&wav, &ch, &model, &mut || calls += 1);
                let b = demix_reference(&wav, &ch, &model);
                assert_eq!(calls, ch.chunks(len), "chunk {chunk} n {n} len {len} msst {msst}");
                assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "chunk {chunk} n {n} len {len} msst {msst}");
            }
        }
    }

    #[test]
    fn streamed_demix_several_stems() {
        // Two stems per forward: each must come out exactly as a one-stem model of it would.
        let m0 = |x: &[f32]| -> Vec<f32> { x.iter().enumerate().map(|(i, v)| v * 0.5 + (i % 7) as f32 * 1e-3).collect() };
        let m1 = |x: &[f32]| -> Vec<f32> { x.iter().enumerate().map(|(i, v)| v * -0.25 + (i % 5) as f32 * 3e-3).collect() };
        let both = |x: &[f32]| -> Vec<f32> { m0(x).into_iter().chain(m1(x)).collect() };
        for (chunk, n, msst) in [(100usize, 2usize, true), (120, 3, true), (100, 2, false), (101, 1, true)] {
            let step = chunk / n;
            let ch = Chunking { chunk, step, fade: chunk / 10, border: chunk - step, msst };
            for len in [1usize, 52, 100, 201, 333, 1037] {
                let wav: Vec<f32> = (0..2 * len).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
                let mut got = vec![vec![0.0f32; 2 * len]; 2];
                let mut next = 0;
                separate_stream_n(&wav, &ch, 2, &both, &mut || {}, &mut |t0, rows| {
                    assert_eq!(t0, next);
                    next += rows[0].len();
                    for (k, r) in rows.iter().enumerate() {
                        let (stem, c) = (k / 2, k % 2);
                        got[stem][c * len + t0..c * len + t0 + r.len()].copy_from_slice(r);
                    }
                });
                assert_eq!(next, len);
                for (stem, m) in [(0, &m0 as &dyn Fn(&[f32]) -> Vec<f32>), (1, &m1)] {
                    let want = separate_with(&wav, &ch, m, &mut || {});
                    assert!(got[stem].iter().zip(&want).all(|(x, y)| x.to_bits() == y.to_bits()), "stem {stem} chunk {chunk} n {n} len {len}");
                }
            }
        }
    }

    #[test]
    fn fade_window() {
        let ch = Chunking { chunk: 352800, step: 176400, fade: 35280, border: 176400, msst: false };
        let w = ch.window();
        assert_eq!((w[0], w[35279], w[35280], w[352800 - 35281], w[352799]), (0.0, 1.0, 1.0, 1.0, 0.0));
        assert!((w[1] - 1.0 / 35279.0).abs() < 1e-9);
        assert_eq!(ch.chunks(10 * 44100), 5); // padded to 441000 + 2 * 176400 samples
        assert_eq!(ch.chunks(8 * 44100), 2); // not padded (not longer than 2 * border)
    }

    #[test]
    fn stft_round_trip() {
        // iSTFT(STFT(x)) = x (Hann at hop 441 < n_fft / 4: the envelope never vanishes).
        let s = Spec::new(2048, 441);
        let len = 441 * 40;
        let x: Vec<f32> = (0..2 * len).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * 0.5).collect();
        let y = s.istft(&s.stft(&x, len), s.frames(len), len);
        let err = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 1e-6, "round trip error {err}");
    }
}

/// Kernel entry points for micro-benchmarks (examples/).
#[doc(hidden)]
pub mod micro {
    pub fn softmax(rows: &mut [f32], n: usize) {
        rows.chunks_exact_mut(n).for_each(|r| {
            super::softmax_unnorm(r, 0.125);
        });
    }
    pub fn exp_pass(rows: &mut [f32], n: usize) {
        rows.chunks_exact_mut(n).for_each(|r| super::exp_pass_row(r, 0.125, 3.0));
    }
    pub fn sum_pass(rows: &[f32], n: usize) -> f64 {
        rows.chunks_exact(n).map(crate::ops::sum64).sum()
    }
    pub fn bias_gelu(x: &mut [f32], b: &[f32]) {
        x.chunks_exact_mut(b.len()).for_each(|r| super::bias_gelu_row(r, b));
    }
    pub fn bias_tanh(x: &mut [f32], b: &[f32]) {
        x.chunks_exact_mut(b.len()).for_each(|r| super::bias_tanh_row(r, b));
    }
    pub fn rms(x: &[f32], o: &mut [f32], g: &[f32]) {
        for (a, b) in x.chunks_exact(g.len()).zip(o.chunks_exact_mut(g.len())) {
            super::rms_norm_row(a, b, 19.6, g);
        }
    }
}
