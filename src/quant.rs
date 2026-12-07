//! Per-channel symmetric INT8 weight quantization with dynamic per-row INT8 activation
//! quantization (`W8A8`) and register-blocked SIMD GEMM kernels:
//! - aarch64 NEON `dotprod` (`vdotq_s32`, 16 MACs/instruction)
//! - x86-64 AVX-512 VNNI (`_mm512_dpbusd_epi32`, 64 MACs/instruction)
//! - x86-64 AVX2 (`_mm256_abs_epi8` + `_mm256_sign_epi8` + `_mm256_maddubs_epi16`, saturation-free)
//! - portable scalar fallback
//!
//! Cuts linear weight memory/storage by ~4x vs f32 (2x vs f16) and accelerates CPU GEMMs on
//! non-AMX CPUs (Linux x86-64 containers and NEON builds). Every GEMM is single-threaded with a
//! fixed reduction order, so outputs are bit-identical across thread counts.

/// Row-major `(rows, cols)` weight matrix quantized per output row to symmetric `i8` in `[-127, 127]`.
pub struct QMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
    /// Per-row sum of quantized weights, used by x86 AVX-512 VNNI unsigned-x-signed dot products.
    pub col_sums: Vec<i32>,
}

/// Reusable scratch buffers for dynamic activation quantization inside a worker thread.
#[derive(Default)]
pub struct QScratch {
    pub aq_i8: Vec<i8>,
    pub aq_u8: Vec<u8>,
    pub scales_a: Vec<f32>,
}

impl QMatrix {
    /// Quantizes row-major `w` of shape `(rows, cols)` to per-row symmetric INT8.
    pub fn quantize(w: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(w.len(), rows * cols);
        let mut data = vec![0i8; rows * cols];
        let mut scales = vec![0.0f32; rows];
        let mut col_sums = vec![0i32; rows];
        for r in 0..rows {
            let src = &w[r * cols..(r + 1) * cols];
            let dst = &mut data[r * cols..(r + 1) * cols];
            let max_abs = src.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
            let inv = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };
            scales[r] = scale;
            let mut sum = 0i32;
            for (d, &v) in dst.iter_mut().zip(src) {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                *d = q;
                sum += q as i32;
            }
            col_sums[r] = sum;
        }
        QMatrix { rows, cols, data, scales, col_sums }
    }

    /// Constructs from pre-quantized `i8` weights and per-row `f32` scales.
    pub fn from_i8(data: Vec<i8>, scales: Vec<f32>, rows: usize, cols: usize) -> Self {
        assert_eq!(data.len(), rows * cols);
        assert_eq!(scales.len(), rows);
        let col_sums: Vec<i32> = (0..rows)
            .map(|r| data[r * cols..(r + 1) * cols].iter().map(|&v| v as i32).sum())
            .collect();
        QMatrix { rows, cols, data, scales, col_sums }
    }

    /// Appends another quantized matrix with the same column count (row-wise concatenation).
    pub fn concat_rows(mut self, other: Self) -> Self {
        assert_eq!(self.cols, other.cols);
        self.rows += other.rows;
        self.data.extend_from_slice(&other.data);
        self.scales.extend_from_slice(&other.scales);
        self.col_sums.extend_from_slice(&other.col_sums);
        self
    }

    /// Dequantizes back to row-major FP32 (used for uploading pre-quantized Q8 weights to Metal FP16).
    pub fn dequantize_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            let s = self.scales[r];
            let src = &self.data[r * self.cols..(r + 1) * self.cols];
            let dst = &mut out[r * self.cols..(r + 1) * self.cols];
            for (d, &q) in dst.iter_mut().zip(src) {
                *d = q as f32 * s;
            }
        }
        out
    }

    /// Computes `out (m, rows) = a (m, cols) * self^T` using dynamic per-row W8A8 GEMM.
    pub fn matmul_f32(&self, a: &[f32], m: usize, out: &mut [f32], sc: &mut QScratch) {
        let (n, k) = (self.rows, self.cols);
        debug_assert_eq!(a.len(), m * k);
        debug_assert_eq!(out.len(), m * n);
        if m == 0 || n == 0 {
            return;
        }

        #[cfg(target_arch = "x86_64")]
        if has_avx512_vnni() {
            quantize_rows_u8(a, m, k, &mut sc.aq_u8, &mut sc.scales_a);
            unsafe { avx512_vnni::gemm_u8_i8(m, n, k, &sc.aq_u8, &sc.scales_a, &self.data, &self.scales, &self.col_sums, out) };
            return;
        }

        quantize_rows_i8(a, m, k, &mut sc.aq_i8, &mut sc.scales_a);

        #[cfg(target_arch = "aarch64")]
        if has_neon_dotprod() {
            unsafe { neon_sdot::gemm_i8(m, n, k, &sc.aq_i8, &sc.scales_a, &self.data, &self.scales, out) };
            return;
        }

        #[cfg(target_arch = "x86_64")]
        if crate::ops::avx2_fma() {
            unsafe { avx2_i8::gemm_i8(m, n, k, &sc.aq_i8, &sc.scales_a, &self.data, &self.scales, out) };
            return;
        }

        gemm_i8_scalar(m, n, k, &sc.aq_i8, &sc.scales_a, &self.data, &self.scales, out);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn has_neon_dotprod() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static S: AtomicU8 = AtomicU8::new(0);
    match S.load(Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = std::arch::is_aarch64_feature_detected!("dotprod");
            S.store(if on { 1 } else { 2 }, Relaxed);
            on
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx512_vnni() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static S: AtomicU8 = AtomicU8::new(0);
    match S.load(Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = crate::ops::avx512() && std::is_x86_feature_detected!("avx512vnni");
            S.store(if on { 1 } else { 2 }, Relaxed);
            on
        }
    }
}

fn quantize_rows_i8(a: &[f32], m: usize, k: usize, aq: &mut Vec<i8>, scales: &mut Vec<f32>) {
    aq.resize(m * k, 0);
    scales.resize(m, 0.0);
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon_sdot::quantize_rows_i8(a, m, k, aq, scales) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::ops::avx2_fma() {
        unsafe { avx2_i8::quantize_rows_i8(a, m, k, aq, scales) };
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    quantize_rows_i8_scalar(a, m, k, aq, scales);
}

#[cfg(any(not(target_arch = "aarch64"), test))]
fn quantize_rows_i8_scalar(a: &[f32], m: usize, k: usize, aq: &mut Vec<i8>, scales: &mut Vec<f32>) {
    aq.resize(m * k, 0);
    scales.resize(m, 0.0);
    for r in 0..m {
        let src = &a[r * k..(r + 1) * k];
        let dst = &mut aq[r * k..(r + 1) * k];
        let max_abs = src.iter().fold(0.0f32, |mx, &v| mx.max(v.abs()));
        let (scale, inv) = if max_abs > 0.0 { (max_abs / 127.0, 127.0 / max_abs) } else { (0.0, 0.0) };
        scales[r] = scale;
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn quantize_rows_u8(a: &[f32], m: usize, k: usize, aq: &mut Vec<u8>, scales: &mut Vec<f32>) {
    aq.resize(m * k, 128);
    scales.resize(m, 0.0);
    for r in 0..m {
        let src = &a[r * k..(r + 1) * k];
        let dst = &mut aq[r * k..(r + 1) * k];
        let max_abs = src.iter().fold(0.0f32, |mx, &v| mx.max(v.abs()));
        let (scale, inv) = if max_abs > 0.0 { (max_abs / 127.0, 127.0 / max_abs) } else { (0.0, 0.0) };
        scales[r] = scale;
        for (d, &v) in dst.iter_mut().zip(src) {
            let q = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i32;
            *d = (q + 128) as u8;
        }
    }
}

fn gemm_i8_scalar(m: usize, n: usize, k: usize, a: &[i8], sa: &[f32], b: &[i8], sb: &[f32], out: &mut [f32]) {
    for i in 0..m {
        let ar = &a[i * k..(i + 1) * k];
        let sai = sa[i];
        let orow = &mut out[i * n..(i + 1) * n];
        for j in 0..n {
            let br = &b[j * k..(j + 1) * k];
            let mut acc = 0i32;
            for l in 0..k {
                acc += ar[l] as i32 * br[l] as i32;
            }
            orow[j] = acc as f32 * (sai * sb[j]);
        }
    }
}

// ---------------------------------------------------------------------------
// aarch64 NEON dotprod (4x4 register-blocked vdotq_s32)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
mod neon_sdot {
    use std::arch::aarch64::*;

    pub unsafe fn quantize_rows_i8(a: &[f32], m: usize, k: usize, aq: &mut [i8], scales: &mut [f32]) {
        unsafe {
            let lo = vdupq_n_s32(-127);
            let hi = vdupq_n_s32(127);
            for r in 0..m {
                let sp = a.as_ptr().add(r * k);
                let dp = aq.as_mut_ptr().add(r * k);
                let mut mx0 = vdupq_n_f32(0.0);
                let mut mx1 = mx0;
                let mut mx2 = mx0;
                let mut mx3 = mx0;
                let mut l = 0;
                while l + 16 <= k {
                    mx0 = vmaxq_f32(mx0, vabsq_f32(vld1q_f32(sp.add(l))));
                    mx1 = vmaxq_f32(mx1, vabsq_f32(vld1q_f32(sp.add(l + 4))));
                    mx2 = vmaxq_f32(mx2, vabsq_f32(vld1q_f32(sp.add(l + 8))));
                    mx3 = vmaxq_f32(mx3, vabsq_f32(vld1q_f32(sp.add(l + 12))));
                    l += 16;
                }
                let mut max_abs = vmaxvq_f32(vmaxq_f32(vmaxq_f32(mx0, mx1), vmaxq_f32(mx2, mx3)));
                while l < k {
                    max_abs = max_abs.max((*sp.add(l)).abs());
                    l += 1;
                }
                let (scale, inv) = if max_abs > 0.0 { (max_abs / 127.0, 127.0 / max_abs) } else { (0.0, 0.0) };
                scales[r] = scale;
                let vinv = vdupq_n_f32(inv);
                let mut l = 0;
                while l + 16 <= k {
                    let q0 = vmaxq_s32(vminq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp.add(l)), vinv)), hi), lo);
                    let q1 = vmaxq_s32(vminq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp.add(l + 4)), vinv)), hi), lo);
                    let q2 = vmaxq_s32(vminq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp.add(l + 8)), vinv)), hi), lo);
                    let q3 = vmaxq_s32(vminq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp.add(l + 12)), vinv)), hi), lo);
                    let p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                    let p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                    let p = vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23));
                    vst1q_s8(dp.add(l), p);
                    l += 16;
                }
                while l < k {
                    *dp.add(l) = (*sp.add(l) * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                    l += 1;
                }
            }
        }
    }

    #[target_feature(enable = "dotprod")]
    pub unsafe fn gemm_i8(m: usize, n: usize, k: usize, a: &[i8], sa: &[f32], b: &[i8], sb: &[f32], out: &mut [f32]) {
        unsafe {
            let ap = a.as_ptr();
            let bp = b.as_ptr();
            let op = out.as_mut_ptr();
            // L1-cache blocking over weight rows B so the active (jb x k) strip stays L1-resident
            // across all M activation rows (huge win for mask-MLP 1536x1536 GEMMs).
            let jb = ((49152 / k.max(1)).clamp(8, 128)) & !3;

            let mut j0 = 0;
            while j0 < n {
                let j_end = (j0 + jb).min(n);
                let j_end4 = j0 + ((j_end - j0) & !3);

                let mut i = 0;
                while i + 4 <= m {
                    let a0 = ap.add(i * k);
                    let a1 = ap.add((i + 1) * k);
                    let a2 = ap.add((i + 2) * k);
                    let a3 = ap.add((i + 3) * k);
                    let (sa0, sa1, sa2, sa3) = (sa[i], sa[i + 1], sa[i + 2], sa[i + 3]);

                    let mut j = j0;
                    while j < j_end4 {
                        let b0 = bp.add(j * k);
                        let b1 = bp.add((j + 1) * k);
                        let b2 = bp.add((j + 2) * k);
                        let b3 = bp.add((j + 3) * k);

                        let mut c00 = vdupq_n_s32(0);
                        let mut c01 = c00;
                        let mut c02 = c00;
                        let mut c03 = c00;
                        let mut c10 = c00;
                        let mut c11 = c00;
                        let mut c12 = c00;
                        let mut c13 = c00;
                        let mut c20 = c00;
                        let mut c21 = c00;
                        let mut c22 = c00;
                        let mut c23 = c00;
                        let mut c30 = c00;
                        let mut c31 = c00;
                        let mut c32 = c00;
                        let mut c33 = c00;

                        let mut l = 0;
                        while l + 16 <= k {
                            let va0 = vld1q_s8(a0.add(l));
                            let va1 = vld1q_s8(a1.add(l));
                            let va2 = vld1q_s8(a2.add(l));
                            let va3 = vld1q_s8(a3.add(l));

                            let vb0 = vld1q_s8(b0.add(l));
                            c00 = vdotq_s32(c00, va0, vb0);
                            c10 = vdotq_s32(c10, va1, vb0);
                            c20 = vdotq_s32(c20, va2, vb0);
                            c30 = vdotq_s32(c30, va3, vb0);

                            let vb1 = vld1q_s8(b1.add(l));
                            c01 = vdotq_s32(c01, va0, vb1);
                            c11 = vdotq_s32(c11, va1, vb1);
                            c21 = vdotq_s32(c21, va2, vb1);
                            c31 = vdotq_s32(c31, va3, vb1);

                            let vb2 = vld1q_s8(b2.add(l));
                            c02 = vdotq_s32(c02, va0, vb2);
                            c12 = vdotq_s32(c12, va1, vb2);
                            c22 = vdotq_s32(c22, va2, vb2);
                            c32 = vdotq_s32(c32, va3, vb2);

                            let vb3 = vld1q_s8(b3.add(l));
                            c03 = vdotq_s32(c03, va0, vb3);
                            c13 = vdotq_s32(c13, va1, vb3);
                            c23 = vdotq_s32(c23, va2, vb3);
                            c33 = vdotq_s32(c33, va3, vb3);

                            l += 16;
                        }
                        if l == k {
                            let sbv = vld1q_f32(sb.as_ptr().add(j));
                            let r0 = vpaddq_s32(vpaddq_s32(c00, c01), vpaddq_s32(c02, c03));
                            let r1 = vpaddq_s32(vpaddq_s32(c10, c11), vpaddq_s32(c12, c13));
                            let r2 = vpaddq_s32(vpaddq_s32(c20, c21), vpaddq_s32(c22, c23));
                            let r3 = vpaddq_s32(vpaddq_s32(c30, c31), vpaddq_s32(c32, c33));
                            vst1q_f32(op.add(i * n + j), vmulq_f32(vcvtq_f32_s32(r0), vmulq_f32(vdupq_n_f32(sa0), sbv)));
                            vst1q_f32(op.add((i + 1) * n + j), vmulq_f32(vcvtq_f32_s32(r1), vmulq_f32(vdupq_n_f32(sa1), sbv)));
                            vst1q_f32(op.add((i + 2) * n + j), vmulq_f32(vcvtq_f32_s32(r2), vmulq_f32(vdupq_n_f32(sa2), sbv)));
                            vst1q_f32(op.add((i + 3) * n + j), vmulq_f32(vcvtq_f32_s32(r3), vmulq_f32(vdupq_n_f32(sa3), sbv)));
                        } else {
                            let mut s00 = vaddvq_s32(c00); let mut s01 = vaddvq_s32(c01); let mut s02 = vaddvq_s32(c02); let mut s03 = vaddvq_s32(c03);
                            let mut s10 = vaddvq_s32(c10); let mut s11 = vaddvq_s32(c11); let mut s12 = vaddvq_s32(c12); let mut s13 = vaddvq_s32(c13);
                            let mut s20 = vaddvq_s32(c20); let mut s21 = vaddvq_s32(c21); let mut s22 = vaddvq_s32(c22); let mut s23 = vaddvq_s32(c23);
                            let mut s30 = vaddvq_s32(c30); let mut s31 = vaddvq_s32(c31); let mut s32 = vaddvq_s32(c32); let mut s33 = vaddvq_s32(c33);
                            while l < k {
                                let (x0, x1, x2, x3) = (*a0.add(l) as i32, *a1.add(l) as i32, *a2.add(l) as i32, *a3.add(l) as i32);
                                let (y0, y1, y2, y3) = (*b0.add(l) as i32, *b1.add(l) as i32, *b2.add(l) as i32, *b3.add(l) as i32);
                                s00 += x0 * y0; s01 += x0 * y1; s02 += x0 * y2; s03 += x0 * y3;
                                s10 += x1 * y0; s11 += x1 * y1; s12 += x1 * y2; s13 += x1 * y3;
                                s20 += x2 * y0; s21 += x2 * y1; s22 += x2 * y2; s23 += x2 * y3;
                                s30 += x3 * y0; s31 += x3 * y1; s32 += x3 * y2; s33 += x3 * y3;
                                l += 1;
                            }
                            let (sb0, sb1, sb2, sb3) = (sb[j], sb[j + 1], sb[j + 2], sb[j + 3]);
                            *op.add(i * n + j) = s00 as f32 * (sa0 * sb0);
                            *op.add(i * n + j + 1) = s01 as f32 * (sa0 * sb1);
                            *op.add(i * n + j + 2) = s02 as f32 * (sa0 * sb2);
                            *op.add(i * n + j + 3) = s03 as f32 * (sa0 * sb3);

                            *op.add((i + 1) * n + j) = s10 as f32 * (sa1 * sb0);
                            *op.add((i + 1) * n + j + 1) = s11 as f32 * (sa1 * sb1);
                            *op.add((i + 1) * n + j + 2) = s12 as f32 * (sa1 * sb2);
                            *op.add((i + 1) * n + j + 3) = s13 as f32 * (sa1 * sb3);

                            *op.add((i + 2) * n + j) = s20 as f32 * (sa2 * sb0);
                            *op.add((i + 2) * n + j + 1) = s21 as f32 * (sa2 * sb1);
                            *op.add((i + 2) * n + j + 2) = s22 as f32 * (sa2 * sb2);
                            *op.add((i + 2) * n + j + 3) = s23 as f32 * (sa2 * sb3);

                            *op.add((i + 3) * n + j) = s30 as f32 * (sa3 * sb0);
                            *op.add((i + 3) * n + j + 1) = s31 as f32 * (sa3 * sb1);
                            *op.add((i + 3) * n + j + 2) = s32 as f32 * (sa3 * sb2);
                            *op.add((i + 3) * n + j + 3) = s33 as f32 * (sa3 * sb3);
                        }
                        j += 4;
                    }
                    while j < j_end {
                        let bj = bp.add(j * k);
                        let (mut c0, mut c1, mut c2, mut c3) = (vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0));
                        let mut l = 0;
                        while l + 16 <= k {
                            let vb = vld1q_s8(bj.add(l));
                            c0 = vdotq_s32(c0, vld1q_s8(a0.add(l)), vb);
                            c1 = vdotq_s32(c1, vld1q_s8(a1.add(l)), vb);
                            c2 = vdotq_s32(c2, vld1q_s8(a2.add(l)), vb);
                            c3 = vdotq_s32(c3, vld1q_s8(a3.add(l)), vb);
                            l += 16;
                        }
                        let (mut s0, mut s1, mut s2, mut s3) = (vaddvq_s32(c0), vaddvq_s32(c1), vaddvq_s32(c2), vaddvq_s32(c3));
                        while l < k {
                            let y = *bj.add(l) as i32;
                            s0 += *a0.add(l) as i32 * y;
                            s1 += *a1.add(l) as i32 * y;
                            s2 += *a2.add(l) as i32 * y;
                            s3 += *a3.add(l) as i32 * y;
                            l += 1;
                        }
                        let sbj = sb[j];
                        *op.add(i * n + j) = s0 as f32 * (sa0 * sbj);
                        *op.add((i + 1) * n + j) = s1 as f32 * (sa1 * sbj);
                        *op.add((i + 2) * n + j) = s2 as f32 * (sa2 * sbj);
                        *op.add((i + 3) * n + j) = s3 as f32 * (sa3 * sbj);
                        j += 1;
                    }
                    i += 4;
                }
                while i < m {
                    let ai = ap.add(i * k);
                    let sai = sa[i];
                    for j in j0..j_end {
                        let bj = bp.add(j * k);
                        let mut c = vdupq_n_s32(0);
                        let mut l = 0;
                        while l + 16 <= k {
                            c = vdotq_s32(c, vld1q_s8(ai.add(l)), vld1q_s8(bj.add(l)));
                            l += 16;
                        }
                        let mut s = vaddvq_s32(c);
                        while l < k {
                            s += *ai.add(l) as i32 * *bj.add(l) as i32;
                            l += 1;
                        }
                        *op.add(i * n + j) = s as f32 * (sai * sb[j]);
                    }
                    i += 1;
                }
                j0 = j_end;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// x86-64 AVX2 saturation-free signed i8 GEMM (abs + sign + maddubs + madd)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod avx2_i8 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn quantize_rows_i8(a: &[f32], m: usize, k: usize, aq: &mut [i8], scales: &mut [f32]) {
        unsafe {
            let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
            let lo = _mm256_set1_epi32(-127);
            let hi = _mm256_set1_epi32(127);
            let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            for r in 0..m {
                let sp = a.as_ptr().add(r * k);
                let dp = aq.as_mut_ptr().add(r * k);
                let mut mx0 = _mm256_setzero_ps();
                let mut mx1 = mx0;
                let mut l = 0;
                while l + 16 <= k {
                    mx0 = _mm256_max_ps(mx0, _mm256_and_ps(_mm256_loadu_ps(sp.add(l)), abs_mask));
                    mx1 = _mm256_max_ps(mx1, _mm256_and_ps(_mm256_loadu_ps(sp.add(l + 8)), abs_mask));
                    l += 16;
                }
                let mx = _mm256_max_ps(mx0, mx1);
                let m128 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps::<1>(mx));
                let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
                let m32 = _mm_max_ss(m64, _mm_shuffle_ps::<1>(m64, m64));
                let mut max_abs = _mm_cvtss_f32(m32);
                while l < k {
                    max_abs = max_abs.max((*sp.add(l)).abs());
                    l += 1;
                }
                let (scale, inv) = if max_abs > 0.0 { (max_abs / 127.0, 127.0 / max_abs) } else { (0.0, 0.0) };
                scales[r] = scale;
                let vinv = _mm256_set1_ps(inv);
                let mut l = 0;
                while l + 32 <= k {
                    let q0 = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sp.add(l)), vinv)), hi), lo);
                    let q1 = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sp.add(l + 8)), vinv)), hi), lo);
                    let q2 = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sp.add(l + 16)), vinv)), hi), lo);
                    let q3 = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sp.add(l + 24)), vinv)), hi), lo);
                    // packs_epi32 / packs_epi16 operate per 128-bit lane; permute32 restores linear order.
                    let p01 = _mm256_packs_epi32(q0, q1);
                    let p23 = _mm256_packs_epi32(q2, q3);
                    let p = _mm256_packs_epi16(p01, p23);
                    let fixed = _mm256_permutevar8x32_epi32(p, perm);
                    _mm256_storeu_si256(dp.add(l) as *mut __m256i, fixed);
                    l += 32;
                }
                while l < k {
                    *dp.add(l) = (*sp.add(l) * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                    l += 1;
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hsum_epi32(v: __m256i) -> i32 {
        let hi = _mm256_extracti128_si256::<1>(v);
        let lo = _mm256_castsi256_si128(v);
        let s4 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32::<0b01_00_11_10>(s4));
        let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0b00_00_00_01>(s2));
        _mm_cvtsi128_si32(s1)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn dot32(a_abs: __m256i, a_raw: __m256i, b: __m256i, ones: __m256i) -> __m256i {
        let b_signed = _mm256_sign_epi8(b, a_raw);
        let p16 = _mm256_maddubs_epi16(a_abs, b_signed);
        _mm256_madd_epi16(p16, ones)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemm_i8(m: usize, n: usize, k: usize, a: &[i8], sa: &[f32], b: &[i8], sb: &[f32], out: &mut [f32]) {
        unsafe {
            let ap = a.as_ptr();
            let bp = b.as_ptr();
            let op = out.as_mut_ptr();
            let ones = _mm256_set1_epi16(1);
            let jb = ((24576 / k.max(1)).clamp(8, 128)) & !3;

            let mut j0 = 0;
            while j0 < n {
                let j_end = (j0 + jb).min(n);
                let j_end4 = j0 + ((j_end - j0) & !3);

                let mut i = 0;
                while i + 2 <= m {
                    let a0 = ap.add(i * k);
                    let a1 = ap.add((i + 1) * k);
                    let (sa0, sa1) = (sa[i], sa[i + 1]);
                    let mut j = j0;
                    while j < j_end4 {
                        let b0 = bp.add(j * k);
                        let b1 = bp.add((j + 1) * k);
                        let b2 = bp.add((j + 2) * k);
                        let b3 = bp.add((j + 3) * k);
                        let mut c00 = _mm256_setzero_si256();
                        let mut c01 = c00; let mut c02 = c00; let mut c03 = c00;
                        let mut c10 = c00; let mut c11 = c00; let mut c12 = c00; let mut c13 = c00;
                        let mut l = 0;
                        while l + 32 <= k {
                            let va0 = _mm256_loadu_si256(a0.add(l) as *const __m256i);
                            let va1 = _mm256_loadu_si256(a1.add(l) as *const __m256i);
                            let aa0 = _mm256_abs_epi8(va0);
                            let aa1 = _mm256_abs_epi8(va1);

                            let vb0 = _mm256_loadu_si256(b0.add(l) as *const __m256i);
                            c00 = _mm256_add_epi32(c00, dot32(aa0, va0, vb0, ones));
                            c10 = _mm256_add_epi32(c10, dot32(aa1, va1, vb0, ones));

                            let vb1 = _mm256_loadu_si256(b1.add(l) as *const __m256i);
                            c01 = _mm256_add_epi32(c01, dot32(aa0, va0, vb1, ones));
                            c11 = _mm256_add_epi32(c11, dot32(aa1, va1, vb1, ones));

                            let vb2 = _mm256_loadu_si256(b2.add(l) as *const __m256i);
                            c02 = _mm256_add_epi32(c02, dot32(aa0, va0, vb2, ones));
                            c12 = _mm256_add_epi32(c12, dot32(aa1, va1, vb2, ones));

                            let vb3 = _mm256_loadu_si256(b3.add(l) as *const __m256i);
                            c03 = _mm256_add_epi32(c03, dot32(aa0, va0, vb3, ones));
                            c13 = _mm256_add_epi32(c13, dot32(aa1, va1, vb3, ones));
                            l += 32;
                        }
                        if l == k {
                            let p0 = _mm256_hadd_epi32(_mm256_hadd_epi32(c00, c01), _mm256_hadd_epi32(c02, c03));
                            let p1 = _mm256_hadd_epi32(_mm256_hadd_epi32(c10, c11), _mm256_hadd_epi32(c12, c13));
                            let r0 = _mm_add_epi32(_mm256_castsi256_si128(p0), _mm256_extracti128_si256::<1>(p0));
                            let r1 = _mm_add_epi32(_mm256_castsi256_si128(p1), _mm256_extracti128_si256::<1>(p1));
                            let sbv = _mm_loadu_ps(sb.as_ptr().add(j));
                            _mm_storeu_ps(op.add(i * n + j), _mm_mul_ps(_mm_cvtepi32_ps(r0), _mm_mul_ps(_mm_set1_ps(sa0), sbv)));
                            _mm_storeu_ps(op.add((i + 1) * n + j), _mm_mul_ps(_mm_cvtepi32_ps(r1), _mm_mul_ps(_mm_set1_ps(sa1), sbv)));
                        } else {
                            let mut s00 = hsum_epi32(c00); let mut s01 = hsum_epi32(c01); let mut s02 = hsum_epi32(c02); let mut s03 = hsum_epi32(c03);
                            let mut s10 = hsum_epi32(c10); let mut s11 = hsum_epi32(c11); let mut s12 = hsum_epi32(c12); let mut s13 = hsum_epi32(c13);
                            while l < k {
                                let (x0, x1) = (*a0.add(l) as i32, *a1.add(l) as i32);
                                let (y0, y1, y2, y3) = (*b0.add(l) as i32, *b1.add(l) as i32, *b2.add(l) as i32, *b3.add(l) as i32);
                                s00 += x0 * y0; s01 += x0 * y1; s02 += x0 * y2; s03 += x0 * y3;
                                s10 += x1 * y0; s11 += x1 * y1; s12 += x1 * y2; s13 += x1 * y3;
                                l += 1;
                            }
                            *op.add(i * n + j) = s00 as f32 * (sa0 * sb[j]);
                            *op.add(i * n + j + 1) = s01 as f32 * (sa0 * sb[j + 1]);
                            *op.add(i * n + j + 2) = s02 as f32 * (sa0 * sb[j + 2]);
                            *op.add(i * n + j + 3) = s03 as f32 * (sa0 * sb[j + 3]);
                            *op.add((i + 1) * n + j) = s10 as f32 * (sa1 * sb[j]);
                            *op.add((i + 1) * n + j + 1) = s11 as f32 * (sa1 * sb[j + 1]);
                            *op.add((i + 1) * n + j + 2) = s12 as f32 * (sa1 * sb[j + 2]);
                            *op.add((i + 1) * n + j + 3) = s13 as f32 * (sa1 * sb[j + 3]);
                        }
                        j += 4;
                    }
                    while j < j_end {
                        let bj = bp.add(j * k);
                        let (mut c0, mut c1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
                        let mut l = 0;
                        while l + 32 <= k {
                            let va0 = _mm256_loadu_si256(a0.add(l) as *const __m256i);
                            let va1 = _mm256_loadu_si256(a1.add(l) as *const __m256i);
                            let vb = _mm256_loadu_si256(bj.add(l) as *const __m256i);
                            c0 = _mm256_add_epi32(c0, dot32(_mm256_abs_epi8(va0), va0, vb, ones));
                            c1 = _mm256_add_epi32(c1, dot32(_mm256_abs_epi8(va1), va1, vb, ones));
                            l += 32;
                        }
                        let (mut s0, mut s1) = (hsum_epi32(c0), hsum_epi32(c1));
                        while l < k {
                            let y = *bj.add(l) as i32;
                            s0 += *a0.add(l) as i32 * y;
                            s1 += *a1.add(l) as i32 * y;
                            l += 1;
                        }
                        *op.add(i * n + j) = s0 as f32 * (sa0 * sb[j]);
                        *op.add((i + 1) * n + j) = s1 as f32 * (sa1 * sb[j]);
                        j += 1;
                    }
                    i += 2;
                }
                while i < m {
                    let ai = ap.add(i * k);
                    let sai = sa[i];
                    for j in j0..j_end {
                        let bj = bp.add(j * k);
                        let mut c = _mm256_setzero_si256();
                        let mut l = 0;
                        while l + 32 <= k {
                            let va = _mm256_loadu_si256(ai.add(l) as *const __m256i);
                            let vb = _mm256_loadu_si256(bj.add(l) as *const __m256i);
                            c = _mm256_add_epi32(c, dot32(_mm256_abs_epi8(va), va, vb, ones));
                            l += 32;
                        }
                        let mut s = hsum_epi32(c);
                        while l < k {
                            s += *ai.add(l) as i32 * *bj.add(l) as i32;
                            l += 1;
                        }
                        *op.add(i * n + j) = s as f32 * (sai * sb[j]);
                    }
                    i += 1;
                }
                j0 = j_end;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// x86-64 AVX-512 VNNI (4x4 register-blocked _mm512_dpbusd_epi32, 64 MACs/insn)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod avx512_vnni {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f,avx512vl,avx512vnni")]
    pub unsafe fn gemm_u8_i8(
        m: usize, n: usize, k: usize,
        a: &[u8], sa: &[f32],
        b: &[i8], sb: &[f32], b_sums: &[i32],
        out: &mut [f32],
    ) {
        unsafe {
            let ap = a.as_ptr();
            let bp = b.as_ptr();
            let op = out.as_mut_ptr();
            let jb = ((24576 / k.max(1)).clamp(8, 128)) & !3;

            let mut j0 = 0;
            while j0 < n {
                let j_end = (j0 + jb).min(n);
                let j_end4 = j0 + ((j_end - j0) & !3);

                let mut i = 0;
                while i + 4 <= m {
                    let a0 = ap.add(i * k);
                    let a1 = ap.add((i + 1) * k);
                    let a2 = ap.add((i + 2) * k);
                    let a3 = ap.add((i + 3) * k);
                    let (sa0, sa1, sa2, sa3) = (sa[i], sa[i + 1], sa[i + 2], sa[i + 3]);

                    let mut j = j0;
                    while j < j_end4 {
                        let b0 = bp.add(j * k);
                        let b1 = bp.add((j + 1) * k);
                        let b2 = bp.add((j + 2) * k);
                        let b3 = bp.add((j + 3) * k);

                        let z = _mm512_setzero_si512();
                        let (mut c00, mut c01, mut c02, mut c03) = (z, z, z, z);
                        let (mut c10, mut c11, mut c12, mut c13) = (z, z, z, z);
                        let (mut c20, mut c21, mut c22, mut c23) = (z, z, z, z);
                        let (mut c30, mut c31, mut c32, mut c33) = (z, z, z, z);

                        let mut l = 0;
                        while l + 64 <= k {
                            let va0 = _mm512_loadu_si512(a0.add(l) as *const __m512i);
                            let va1 = _mm512_loadu_si512(a1.add(l) as *const __m512i);
                            let va2 = _mm512_loadu_si512(a2.add(l) as *const __m512i);
                            let va3 = _mm512_loadu_si512(a3.add(l) as *const __m512i);

                            let vb0 = _mm512_loadu_si512(b0.add(l) as *const __m512i);
                            c00 = _mm512_dpbusd_epi32(c00, va0, vb0);
                            c10 = _mm512_dpbusd_epi32(c10, va1, vb0);
                            c20 = _mm512_dpbusd_epi32(c20, va2, vb0);
                            c30 = _mm512_dpbusd_epi32(c30, va3, vb0);

                            let vb1 = _mm512_loadu_si512(b1.add(l) as *const __m512i);
                            c01 = _mm512_dpbusd_epi32(c01, va0, vb1);
                            c11 = _mm512_dpbusd_epi32(c11, va1, vb1);
                            c21 = _mm512_dpbusd_epi32(c21, va2, vb1);
                            c31 = _mm512_dpbusd_epi32(c31, va3, vb1);

                            let vb2 = _mm512_loadu_si512(b2.add(l) as *const __m512i);
                            c02 = _mm512_dpbusd_epi32(c02, va0, vb2);
                            c12 = _mm512_dpbusd_epi32(c12, va1, vb2);
                            c22 = _mm512_dpbusd_epi32(c22, va2, vb2);
                            c32 = _mm512_dpbusd_epi32(c32, va3, vb2);

                            let vb3 = _mm512_loadu_si512(b3.add(l) as *const __m512i);
                            c03 = _mm512_dpbusd_epi32(c03, va0, vb3);
                            c13 = _mm512_dpbusd_epi32(c13, va1, vb3);
                            c23 = _mm512_dpbusd_epi32(c23, va2, vb3);
                            c33 = _mm512_dpbusd_epi32(c33, va3, vb3);
                            l += 64;
                        }
                        let (o0, o1, o2, o3) = (128 * b_sums[j], 128 * b_sums[j + 1], 128 * b_sums[j + 2], 128 * b_sums[j + 3]);
                        let mut s00 = _mm512_reduce_add_epi32(c00) - o0; let mut s01 = _mm512_reduce_add_epi32(c01) - o1;
                        let mut s02 = _mm512_reduce_add_epi32(c02) - o2; let mut s03 = _mm512_reduce_add_epi32(c03) - o3;
                        let mut s10 = _mm512_reduce_add_epi32(c10) - o0; let mut s11 = _mm512_reduce_add_epi32(c11) - o1;
                        let mut s12 = _mm512_reduce_add_epi32(c12) - o2; let mut s13 = _mm512_reduce_add_epi32(c13) - o3;
                        let mut s20 = _mm512_reduce_add_epi32(c20) - o0; let mut s21 = _mm512_reduce_add_epi32(c21) - o1;
                        let mut s22 = _mm512_reduce_add_epi32(c22) - o2; let mut s23 = _mm512_reduce_add_epi32(c23) - o3;
                        let mut s30 = _mm512_reduce_add_epi32(c30) - o0; let mut s31 = _mm512_reduce_add_epi32(c31) - o1;
                        let mut s32 = _mm512_reduce_add_epi32(c32) - o2; let mut s33 = _mm512_reduce_add_epi32(c33) - o3;
                        while l < k {
                            let (x0, x1, x2, x3) = (*a0.add(l) as i32, *a1.add(l) as i32, *a2.add(l) as i32, *a3.add(l) as i32);
                            let (y0, y1, y2, y3) = (*b0.add(l) as i32, *b1.add(l) as i32, *b2.add(l) as i32, *b3.add(l) as i32);
                            s00 += x0 * y0; s01 += x0 * y1; s02 += x0 * y2; s03 += x0 * y3;
                            s10 += x1 * y0; s11 += x1 * y1; s12 += x1 * y2; s13 += x1 * y3;
                            s20 += x2 * y0; s21 += x2 * y1; s22 += x2 * y2; s23 += x2 * y3;
                            s30 += x3 * y0; s31 += x3 * y1; s32 += x3 * y2; s33 += x3 * y3;
                            l += 1;
                        }
                        let (sb0, sb1, sb2, sb3) = (sb[j], sb[j + 1], sb[j + 2], sb[j + 3]);
                        *op.add(i * n + j) = s00 as f32 * (sa0 * sb0);
                        *op.add(i * n + j + 1) = s01 as f32 * (sa0 * sb1);
                        *op.add(i * n + j + 2) = s02 as f32 * (sa0 * sb2);
                        *op.add(i * n + j + 3) = s03 as f32 * (sa0 * sb3);
                        *op.add((i + 1) * n + j) = s10 as f32 * (sa1 * sb0);
                        *op.add((i + 1) * n + j + 1) = s11 as f32 * (sa1 * sb1);
                        *op.add((i + 1) * n + j + 2) = s12 as f32 * (sa1 * sb2);
                        *op.add((i + 1) * n + j + 3) = s13 as f32 * (sa1 * sb3);
                        *op.add((i + 2) * n + j) = s20 as f32 * (sa2 * sb0);
                        *op.add((i + 2) * n + j + 1) = s21 as f32 * (sa2 * sb1);
                        *op.add((i + 2) * n + j + 2) = s22 as f32 * (sa2 * sb2);
                        *op.add((i + 2) * n + j + 3) = s23 as f32 * (sa2 * sb3);
                        *op.add((i + 3) * n + j) = s30 as f32 * (sa3 * sb0);
                        *op.add((i + 3) * n + j + 1) = s31 as f32 * (sa3 * sb1);
                        *op.add((i + 3) * n + j + 2) = s32 as f32 * (sa3 * sb2);
                        *op.add((i + 3) * n + j + 3) = s33 as f32 * (sa3 * sb3);
                        j += 4;
                    }
                    while j < j_end {
                        let bj = bp.add(j * k);
                        let z = _mm512_setzero_si512();
                        let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
                        let mut l = 0;
                        while l + 64 <= k {
                            let vb = _mm512_loadu_si512(bj.add(l) as *const __m512i);
                            c0 = _mm512_dpbusd_epi32(c0, _mm512_loadu_si512(a0.add(l) as *const __m512i), vb);
                            c1 = _mm512_dpbusd_epi32(c1, _mm512_loadu_si512(a1.add(l) as *const __m512i), vb);
                            c2 = _mm512_dpbusd_epi32(c2, _mm512_loadu_si512(a2.add(l) as *const __m512i), vb);
                            c3 = _mm512_dpbusd_epi32(c3, _mm512_loadu_si512(a3.add(l) as *const __m512i), vb);
                            l += 64;
                        }
                        let off = 128 * b_sums[j];
                        let (mut s0, mut s1, mut s2, mut s3) = (
                            _mm512_reduce_add_epi32(c0) - off,
                            _mm512_reduce_add_epi32(c1) - off,
                            _mm512_reduce_add_epi32(c2) - off,
                            _mm512_reduce_add_epi32(c3) - off,
                        );
                        while l < k {
                            let y = *bj.add(l) as i32;
                            s0 += *a0.add(l) as i32 * y;
                            s1 += *a1.add(l) as i32 * y;
                            s2 += *a2.add(l) as i32 * y;
                            s3 += *a3.add(l) as i32 * y;
                            l += 1;
                        }
                        let sbj = sb[j];
                        *op.add(i * n + j) = s0 as f32 * (sa0 * sbj);
                        *op.add((i + 1) * n + j) = s1 as f32 * (sa1 * sbj);
                        *op.add((i + 2) * n + j) = s2 as f32 * (sa2 * sbj);
                        *op.add((i + 3) * n + j) = s3 as f32 * (sa3 * sbj);
                        j += 1;
                    }
                    i += 4;
                }
                while i < m {
                    let ai = ap.add(i * k);
                    let sai = sa[i];
                    for j in j0..j_end {
                        let bj = bp.add(j * k);
                        let mut c = _mm512_setzero_si512();
                        let mut l = 0;
                        while l + 64 <= k {
                            c = _mm512_dpbusd_epi32(c, _mm512_loadu_si512(ai.add(l) as *const __m512i), _mm512_loadu_si512(bj.add(l) as *const __m512i));
                            l += 64;
                        }
                        let mut s = _mm512_reduce_add_epi32(c) - 128 * b_sums[j];
                        while l < k {
                            s += *ai.add(l) as i32 * *bj.add(l) as i32;
                            l += 1;
                        }
                        *op.add(i * n + j) = s as f32 * (sai * sb[j]);
                    }
                    i += 1;
                }
                j0 = j_end;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Group-32 symmetric INT4 (Q4_0-style) weight matrix with W4A8 SIMD GEMM
// ---------------------------------------------------------------------------

/// Row-major `(rows, cols)` weight matrix quantized in groups of 32 along `cols` to symmetric
/// signed 4-bit integers in `[-7, 7]` (biased by `+8` into `1..15`).
/// Within each 32-element group (16 packed bytes), byte `t` holds element `t` in its low nibble
/// and element `t + 16` in its high nibble, enabling branchless 4-instruction SIMD unpacking.
pub struct Q4Matrix {
    pub rows: usize,
    pub cols: usize,
    pub groups: usize,
    pub packed: Vec<u8>,
    pub scales: Vec<f32>,
}

impl Q4Matrix {
    pub fn quantize(w: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(w.len(), rows * cols);
        assert_eq!(cols % 32, 0, "Q4Matrix requires cols % 32 == 0");
        let groups = cols / 32;
        let mut packed = vec![0u8; rows * groups * 16];
        let mut scales = vec![0.0f32; rows * groups];
        for r in 0..rows {
            for g in 0..groups {
                let src = &w[r * cols + g * 32..r * cols + (g + 1) * 32];
                let max_abs = src.iter().fold(0.0f32, |mx, &v| mx.max(v.abs()));
                let (scale, inv) = if max_abs > 0.0 { (max_abs / 7.0, 7.0 / max_abs) } else { (0.0, 0.0) };
                scales[r * groups + g] = scale;
                let dst = &mut packed[(r * groups + g) * 16..(r * groups + g + 1) * 16];
                for t in 0..16 {
                    let lo = ((src[t] * inv).round_ties_even().clamp(-7.0, 7.0) as i32 + 8) as u8;
                    let hi = ((src[t + 16] * inv).round_ties_even().clamp(-7.0, 7.0) as i32 + 8) as u8;
                    dst[t] = (lo & 0x0f) | (hi << 4);
                }
            }
        }
        Q4Matrix { rows, cols, groups, packed, scales }
    }

    pub fn from_packed(packed: Vec<u8>, scales: Vec<f32>, rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 32, 0, "Q4Matrix requires cols % 32 == 0");
        let groups = cols / 32;
        assert_eq!(packed.len(), rows * groups * 16);
        assert_eq!(scales.len(), rows * groups);
        Q4Matrix { rows, cols, groups, packed, scales }
    }

    /// Computes `out (m, rows) = a (m, cols) * self^T` using dynamic per-row W4A8 GEMM.
    pub fn matmul_f32(&self, a: &[f32], m: usize, out: &mut [f32], sc: &mut QScratch) {
        let (n, k, g) = (self.rows, self.cols, self.groups);
        debug_assert_eq!(a.len(), m * k);
        debug_assert_eq!(out.len(), m * n);
        if m == 0 || n == 0 {
            return;
        }
        quantize_rows_i8(a, m, k, &mut sc.aq_i8, &mut sc.scales_a);

        #[cfg(target_arch = "aarch64")]
        if has_neon_dotprod() {
            unsafe { neon_q4::gemm_q4(m, n, g, &sc.aq_i8, &sc.scales_a, &self.packed, &self.scales, out) };
            return;
        }

        #[cfg(target_arch = "x86_64")]
        if crate::ops::avx2_fma() {
            unsafe { avx2_q4::gemm_q4(m, n, g, &sc.aq_i8, &sc.scales_a, &self.packed, &self.scales, out) };
            return;
        }

        gemm_q4_scalar(m, n, g, &sc.aq_i8, &sc.scales_a, &self.packed, &self.scales, out);
    }
}

fn gemm_q4_scalar(m: usize, n: usize, groups: usize, a: &[i8], sa: &[f32], packed: &[u8], sb: &[f32], out: &mut [f32]) {
    let k = groups * 32;
    for i in 0..m {
        let ar = &a[i * k..(i + 1) * k];
        let sai = sa[i];
        let orow = &mut out[i * n..(i + 1) * n];
        for j in 0..n {
            let mut acc = 0.0f32;
            for g in 0..groups {
                let p = &packed[(j * groups + g) * 16..(j * groups + g + 1) * 16];
                let ag = &ar[g * 32..(g + 1) * 32];
                let mut d = 0i32;
                for t in 0..16 {
                    let b = p[t];
                    let lo = (b & 0x0f) as i32 - 8;
                    let hi = (b >> 4) as i32 - 8;
                    d += ag[t] as i32 * lo + ag[t + 16] as i32 * hi;
                }
                acc += d as f32 * sb[j * groups + g];
            }
            orow[j] = acc * sai;
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon_q4 {
    use std::arch::aarch64::*;

    #[target_feature(enable = "dotprod")]
    pub unsafe fn gemm_q4(m: usize, n: usize, groups: usize, a: &[i8], sa: &[f32], packed: &[u8], sb: &[f32], out: &mut [f32]) {
        unsafe {
            let k = groups * 32;
            let ap = a.as_ptr();
            let bp = packed.as_ptr();
            let sbp = sb.as_ptr();
            let op = out.as_mut_ptr();
            let m0f = vdupq_n_u8(0x0f);
            let v8 = vdupq_n_s8(8);
            let jb = ((49152 / (groups * 16).max(1)).clamp(8, 128)) & !3;

            let mut j0 = 0;
            while j0 < n {
                let j_end = (j0 + jb).min(n);
                let j_end4 = j0 + ((j_end - j0) & !3);
                let mut i = 0;
                while i + 4 <= m {
                    let a0 = ap.add(i * k);
                    let a1 = ap.add((i + 1) * k);
                    let a2 = ap.add((i + 2) * k);
                    let a3 = ap.add((i + 3) * k);
                    let (sa0, sa1, sa2, sa3) = (sa[i], sa[i + 1], sa[i + 2], sa[i + 3]);

                    let mut j = j0;
                    while j < j_end4 {
                        let b0 = bp.add(j * groups * 16);
                        let b1 = bp.add((j + 1) * groups * 16);
                        let b2 = bp.add((j + 2) * groups * 16);
                        let b3 = bp.add((j + 3) * groups * 16);
                        let mut col0 = vdupq_n_f32(0.0);
                        let mut col1 = col0;
                        let mut col2 = col0;
                        let mut col3 = col0;
                        for g in 0..groups {
                            let go = g * 32;
                            let pgo = g * 16;
                            let va0_l = vld1q_s8(a0.add(go));      let va0_h = vld1q_s8(a0.add(go + 16));
                            let va1_l = vld1q_s8(a1.add(go));      let va1_h = vld1q_s8(a1.add(go + 16));
                            let va2_l = vld1q_s8(a2.add(go));      let va2_h = vld1q_s8(a2.add(go + 16));
                            let va3_l = vld1q_s8(a3.add(go));      let va3_h = vld1q_s8(a3.add(go + 16));

                            macro_rules! step {
                                ($bp:expr, $sb_idx:expr, $acc:ident) => {{
                                    let pk = vld1q_u8($bp.add(pgo));
                                    let wl = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk, m0f)), v8);
                                    let wh = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(pk)), v8);
                                    let z = vdupq_n_s32(0);
                                    let c0 = vdotq_s32(vdotq_s32(z, va0_l, wl), va0_h, wh);
                                    let c1 = vdotq_s32(vdotq_s32(z, va1_l, wl), va1_h, wh);
                                    let c2 = vdotq_s32(vdotq_s32(z, va2_l, wl), va2_h, wh);
                                    let c3 = vdotq_s32(vdotq_s32(z, va3_l, wl), va3_h, wh);
                                    let sums = vpaddq_s32(vpaddq_s32(c0, c1), vpaddq_s32(c2, c3));
                                    $acc = vfmaq_n_f32($acc, vcvtq_f32_s32(sums), *sbp.add($sb_idx));
                                }};
                            }
                            step!(b0, j * groups + g, col0);
                            step!(b1, (j + 1) * groups + g, col1);
                            step!(b2, (j + 2) * groups + g, col2);
                            step!(b3, (j + 3) * groups + g, col3);
                        }
                        // Transpose 4x4 (col0..col3 hold rows 0..3 for columns j..j+3) and scale by sa0..sa3.
                        let t0 = vzip1q_f32(col0, col1);
                        let t1 = vzip2q_f32(col0, col1);
                        let t2 = vzip1q_f32(col2, col3);
                        let t3 = vzip2q_f32(col2, col3);
                        let r0 = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
                        let r1 = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
                        let r2 = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
                        let r3 = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
                        vst1q_f32(op.add(i * n + j), vmulq_n_f32(r0, sa0));
                        vst1q_f32(op.add((i + 1) * n + j), vmulq_n_f32(r1, sa1));
                        vst1q_f32(op.add((i + 2) * n + j), vmulq_n_f32(r2, sa2));
                        vst1q_f32(op.add((i + 3) * n + j), vmulq_n_f32(r3, sa3));
                        j += 4;
                    }
                    while j < j_end {
                        let bj = bp.add(j * groups * 16);
                        let (mut f0, mut f1, mut f2, mut f3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        for g in 0..groups {
                            let pk = vld1q_u8(bj.add(g * 16));
                            let wl = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk, m0f)), v8);
                            let wh = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(pk)), v8);
                            let go = g * 32;
                            let z = vdupq_n_s32(0);
                            let s = *sbp.add(j * groups + g);
                            f0 += vaddvq_s32(vdotq_s32(vdotq_s32(z, vld1q_s8(a0.add(go)), wl), vld1q_s8(a0.add(go + 16)), wh)) as f32 * s;
                            f1 += vaddvq_s32(vdotq_s32(vdotq_s32(z, vld1q_s8(a1.add(go)), wl), vld1q_s8(a1.add(go + 16)), wh)) as f32 * s;
                            f2 += vaddvq_s32(vdotq_s32(vdotq_s32(z, vld1q_s8(a2.add(go)), wl), vld1q_s8(a2.add(go + 16)), wh)) as f32 * s;
                            f3 += vaddvq_s32(vdotq_s32(vdotq_s32(z, vld1q_s8(a3.add(go)), wl), vld1q_s8(a3.add(go + 16)), wh)) as f32 * s;
                        }
                        *op.add(i * n + j) = f0 * sa0; *op.add((i + 1) * n + j) = f1 * sa1;
                        *op.add((i + 2) * n + j) = f2 * sa2; *op.add((i + 3) * n + j) = f3 * sa3;
                        j += 1;
                    }
                    i += 4;
                }
                while i < m {
                    let ai = ap.add(i * k);
                    let sai = sa[i];
                    for j in j0..j_end {
                        let bj = bp.add(j * groups * 16);
                        let mut f = 0.0f32;
                        for g in 0..groups {
                            let pk = vld1q_u8(bj.add(g * 16));
                            let wl = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk, m0f)), v8);
                            let wh = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(pk)), v8);
                            let go = g * 32;
                            let d = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(ai.add(go)), wl), vld1q_s8(ai.add(go + 16)), wh));
                            f += d as f32 * *sbp.add(j * groups + g);
                        }
                        *op.add(i * n + j) = f * sai;
                    }
                    i += 1;
                }
                j0 = j_end;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2_q4 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hsum_epi32(v: __m256i) -> i32 {
        let hi = _mm256_extracti128_si256::<1>(v);
        let lo = _mm256_castsi256_si128(v);
        let s4 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32::<0b01_00_11_10>(s4));
        let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0b00_00_00_01>(s2));
        _mm_cvtsi128_si32(s1)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemm_q4(m: usize, n: usize, groups: usize, a: &[i8], sa: &[f32], packed: &[u8], sb: &[f32], out: &mut [f32]) {
        unsafe {
            let k = groups * 32;
            let ap = a.as_ptr();
            let bp = packed.as_ptr();
            let sbp = sb.as_ptr();
            let op = out.as_mut_ptr();
            let m0f = _mm_set1_epi8(0x0f);
            let v8 = _mm_set1_epi8(8);
            let ones = _mm256_set1_epi16(1);
            let jb = ((24576 / (groups * 16).max(1)).clamp(8, 128)) & !3;

            let mut j0 = 0;
            while j0 < n {
                let j_end = (j0 + jb).min(n);
                for i in 0..m {
                    let ai = ap.add(i * k);
                    let sai = sa[i];
                    for j in j0..j_end {
                        let bj = bp.add(j * groups * 16);
                        let mut acc = 0.0f32;
                        for g in 0..groups {
                            let p128 = _mm_loadu_si128(bj.add(g * 16) as *const __m128i);
                            let lo = _mm_sub_epi8(_mm_and_si128(p128, m0f), v8);
                            let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(p128), m0f), v8);
                            let w = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                            let va = _mm256_loadu_si256(ai.add(g * 32) as *const __m256i);
                            let ws = _mm256_sign_epi8(w, va);
                            let p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(va), ws);
                            let d = hsum_epi32(_mm256_madd_epi16(p16, ones));
                            acc += d as f32 * *sbp.add(j * groups + g);
                        }
                        *op.add(i * n + j) = acc * sai;
                    }
                }
                j0 = j_end;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qmatrix_matches_f32_and_scalar() {
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut rng = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
        };
        for &(m, n, k) in &[(17, 19, 64), (65, 130, 256), (33, 67, 73)] {
            let a: Vec<f32> = (0..m * k).map(|_| rng()).collect();
            let w: Vec<f32> = (0..n * k).map(|_| rng()).collect();
            let qm = QMatrix::quantize(&w, n, k);
            let mut out = vec![0.0f32; m * n];
            let mut sc = QScratch::default();
            qm.matmul_f32(&a, m, &mut out, &mut sc);

            // Bit-exact against scalar W8A8
            let mut aq = vec![];
            let mut sa = vec![];
            quantize_rows_i8_scalar(&a, m, k, &mut aq, &mut sa);
            let mut out_sc = vec![0.0f32; m * n];
            gemm_i8_scalar(m, n, k, &aq, &sa, &qm.data, &qm.scales, &mut out_sc);
            assert_eq!(out, out_sc, "SIMD vs scalar mismatch for ({m},{n},{k})");

            // SNR against FP32 reference > 40 dB
            let mut sig = 0.0f64;
            let mut err = 0.0f64;
            for i in 0..m {
                for j in 0..n {
                    let mut ref_v = 0.0f64;
                    for l in 0..k {
                        ref_v += a[i * k + l] as f64 * w[j * k + l] as f64;
                    }
                    let d = out[i * n + j] as f64 - ref_v;
                    sig += ref_v * ref_v;
                    err += d * d;
                }
            }
            let snr = 10.0 * (sig / err).log10();
            assert!(snr > 40.0, "W8A8 SNR too low: {snr:.2} dB for ({m},{n},{k})");
        }
    }

    #[test]
    fn q4matrix_matches_f32_and_scalar() {
        let mut s = 0xfedc_ba98_7654_3210u64;
        let mut rng = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
        };
        for &(m, n, k) in &[(17, 19, 64), (33, 67, 256)] {
            let a: Vec<f32> = (0..m * k).map(|_| rng()).collect();
            let w: Vec<f32> = (0..n * k).map(|_| rng()).collect();
            let q4 = Q4Matrix::quantize(&w, n, k);
            let mut out = vec![0.0f32; m * n];
            let mut sc = QScratch::default();
            q4.matmul_f32(&a, m, &mut out, &mut sc);

            let mut aq = vec![];
            let mut sa = vec![];
            quantize_rows_i8_scalar(&a, m, k, &mut aq, &mut sa);
            let mut out_sc = vec![0.0f32; m * n];
            gemm_q4_scalar(m, n, k / 32, &aq, &sa, &q4.packed, &q4.scales, &mut out_sc);
            for (x, y) in out.iter().zip(&out_sc) {
                assert!((x - y).abs() < 1e-4, "Q4 SIMD vs scalar mismatch: {x} vs {y}");
            }

            let (mut sig, mut err) = (0.0f64, 0.0f64);
            for i in 0..m {
                for j in 0..n {
                    let mut ref_v = 0.0f64;
                    for l in 0..k {
                        ref_v += a[i * k + l] as f64 * w[j * k + l] as f64;
                    }
                    let d = out[i * n + j] as f64 - ref_v;
                    sig += ref_v * ref_v;
                    err += d * d;
                }
            }
            let snr = 10.0 * (sig / err).log10();
            assert!(snr > 20.0, "W4A8 SNR too low: {snr:.2} dB for ({m},{n},{k})");
        }
    }
}
