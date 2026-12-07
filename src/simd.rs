//! Explicit SIMD kernels (aarch64 NEON, x86-64 AVX2+FMA and AVX-512) for the hot elementwise
//! and reduction passes: softmax, GELU, tanh, GLU, RMSNorm and RoPE.
//!
//! Every kernel computes a fixed, thread-independent reduction order so outputs stay bit-identical
//! across thread counts.
//!
//! `exp2` uses a degree-5 minimax polynomial on `[-0.5, 0.5]` (max relative error ~1.0e-7, < 1 ULP)
//! with hardware round-to-nearest (`vrndnq_f32` / `_mm256_round_ps` / `_mm512_roundscale_ps`) and a
//! single exponent shift `((n + 127) << 23)`, avoiding Cody-Waite range reduction and double scaling.

const LOG2E: f32 = std::f32::consts::LOG2_E;
const FRAC_1_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;

// Degree-5 minimax polynomial for 2^f on [-0.5, 0.5] (max relative error 1.04e-7).
const E2_C5: f32 = 0.001_340_043_2;
const E2_C4: f32 = 0.009_676_037;
const E2_C3: f32 = 0.055_503_272;
const E2_C2: f32 = 0.240_221_07;
const E2_C1: f32 = 0.693_147_2;
const E2_C0: f32 = 1.0;

// Softmax zeroing cutoff: -40 * log2(e) = -57.7078016 (e^-40 ~= 4.2e-18, zero in f32 sum).
const SM_CUT_LOG2: f32 = -57.707_8;

// Numerical Recipes Chebyshev fit to erfc, scaled by log2(e) so the final exp is base-2.
const NR0: f32 = 0.246_517_3;
const NR1: f32 = -1.186_114_9;
const NR2: f32 = 2.147_474_5;
const NR3: f32 = -1.637_753_1;
const NR4: f32 = 0.402_321_58;
const NR5: f32 = -0.268_756_87;
const NR6: f32 = 0.139_630_05;
const NR7: f32 = 0.539_700_6;
const NR8: f32 = 1.442_729_2;
const NR9: f32 = -1.825_748_2;

// Cephes tanhf odd polynomial coefficients for |x| < 0.625.
const TH3: f32 = -5.704_988_7e-3;
const TH2: f32 = 2.063_908_9e-2;
const TH1: f32 = -5.373_971_6e-2;
const TH0: f32 = 1.333_144_2e-1;
const THM: f32 = -3.333_328_2e-1;

// ---------------------------------------------------------------------------
// Scalar reference / fallback helpers
// ---------------------------------------------------------------------------

#[inline(always)]
fn exp2_scalar(y: f32) -> f32 {
    let y = y.clamp(-126.0, 127.0);
    let n = y.round_ties_even();
    let f = y - n;
    let mut p = E2_C5.mul_add(f, E2_C4);
    p = p.mul_add(f, E2_C3);
    p = p.mul_add(f, E2_C2);
    p = p.mul_add(f, E2_C1);
    p = p.mul_add(f, E2_C0);
    let scale = f32::from_bits(((n as i32 + 127) << 23) as u32);
    p * scale
}

#[inline(always)]
fn gelu_scalar(x: f32) -> f32 {
    let u = -x * FRAC_1_SQRT_2;
    let z = u.abs();
    let t = 1.0 / (0.5 * z + 1.0);
    let mut p = t.mul_add(NR0, NR1);
    p = t.mul_add(p, NR2);
    p = t.mul_add(p, NR3);
    p = t.mul_add(p, NR4);
    p = t.mul_add(p, NR5);
    p = t.mul_add(p, NR6);
    p = t.mul_add(p, NR7);
    p = t.mul_add(p, NR8);
    let poly = t.mul_add(p, NR9);
    let e = (-z * z).mul_add(LOG2E, poly);
    let ans = if e <= -126.0 { 0.0 } else { t * exp2_scalar(e) };
    let erfc = if u >= 0.0 { ans } else { 2.0 - ans };
    0.5 * x * erfc
}

#[inline(always)]
fn tanh_scalar(x: f32) -> f32 {
    let a = x.abs();
    if a < 0.625 {
        let z = x * x;
        let mut p = TH3.mul_add(z, TH2);
        p = p.mul_add(z, TH1);
        p = p.mul_add(z, TH0);
        p = p.mul_add(z, THM);
        (p * z).mul_add(x, x)
    } else {
        let e = exp2_scalar((2.0 * a * LOG2E).min(80.0));
        (1.0 - 2.0 / (e + 1.0)).copysign(x)
    }
}

#[inline(always)]
fn sigmoid_scalar(x: f32) -> f32 {
    let y = (-x * LOG2E).clamp(-126.0, 80.0);
    1.0 / (1.0 + exp2_scalar(y))
}

#[allow(dead_code)]
fn softmax_unnorm_scalar(row: &mut [f32], scale: f32) -> f32 {
    let mut mx = f32::NEG_INFINITY;
    for &v in row.iter() {
        mx = mx.max(v);
    }
    let s = scale * LOG2E;
    let m = mx * s;
    let mut sum = 0.0f64;
    for v in row.iter_mut() {
        let y = (*v).mul_add(s, -m);
        let w = if y < SM_CUT_LOG2 { 0.0 } else { exp2_scalar(y) };
        *v = w;
        sum += w as f64;
    }
    (1.0 / sum) as f32
}

// ---------------------------------------------------------------------------
// aarch64 NEON implementations (4x unrolled = 16 floats/iter)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn rcp_nr(x: float32x4_t) -> float32x4_t {
        unsafe {
            let e = vrecpeq_f32(x);
            let e = vmulq_f32(e, vrecpsq_f32(x, e));
            vmulq_f32(e, vrecpsq_f32(x, e))
        }
    }

    /// 2^y for y already clamped to [-126, 127], using Estrin's scheme (3-FMA depth).
    #[inline(always)]
    unsafe fn exp2_clamped(y: float32x4_t) -> float32x4_t {
        unsafe {
            let n = vrndnq_f32(y);
            let f = vsubq_f32(y, n);
            let f2 = vmulq_f32(f, f);
            let p01 = vfmaq_f32(vdupq_n_f32(E2_C0), vdupq_n_f32(E2_C1), f);
            let p23 = vfmaq_f32(vdupq_n_f32(E2_C2), vdupq_n_f32(E2_C3), f);
            let p45 = vfmaq_f32(vdupq_n_f32(E2_C4), vdupq_n_f32(E2_C5), f);
            let p = vfmaq_f32(p01, f2, vfmaq_f32(p23, f2, p45));
            let ni = vcvtq_s32_f32(n);
            let exp_bits = vshlq_n_s32::<23>(vaddq_s32(ni, vdupq_n_s32(127)));
            vmulq_f32(p, vreinterpretq_f32_s32(exp_bits))
        }
    }

    #[inline(always)]
    unsafe fn gelu_vec(x: float32x4_t) -> float32x4_t {
        unsafe {
            let u = vmulq_f32(x, vdupq_n_f32(-FRAC_1_SQRT_2));
            let z = vabsq_f32(u);
            let denom = vfmaq_f32(vdupq_n_f32(1.0), vdupq_n_f32(0.5), z);
            let t = rcp_nr(denom);
            let t2 = vmulq_f32(t, t);
            let t4 = vmulq_f32(t2, t2);
            let t8 = vmulq_f32(t4, t4);
            let q0 = vfmaq_f32(vdupq_n_f32(NR9), vdupq_n_f32(NR8), t);
            let q1 = vfmaq_f32(vdupq_n_f32(NR7), vdupq_n_f32(NR6), t);
            let q2 = vfmaq_f32(vdupq_n_f32(NR5), vdupq_n_f32(NR4), t);
            let q3 = vfmaq_f32(vdupq_n_f32(NR3), vdupq_n_f32(NR2), t);
            let q4 = vfmaq_f32(vdupq_n_f32(NR1), vdupq_n_f32(NR0), t);
            let r0 = vfmaq_f32(q0, t2, q1);
            let r1 = vfmaq_f32(q2, t2, q3);
            let poly = vfmaq_f32(vfmaq_f32(r0, t4, r1), t8, q4);
            let zz = vmulq_f32(z, z);
            let e = vfmaq_f32(poly, zz, vdupq_n_f32(-LOG2E));
            let lo = vdupq_n_f32(-126.0);
            let mask = vcgtq_f32(e, lo);
            let ec = vminq_f32(vmaxq_f32(e, lo), vdupq_n_f32(0.0));
            let raw = vmulq_f32(t, exp2_clamped(ec));
            let ans = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(raw), mask));
            let u_ge_0 = vcgeq_f32(u, vdupq_n_f32(0.0));
            let erfc = vbslq_f32(u_ge_0, ans, vsubq_f32(vdupq_n_f32(2.0), ans));
            vmulq_f32(vmulq_f32(vdupq_n_f32(0.5), x), erfc)
        }
    }

    #[inline(always)]
    unsafe fn tanh_vec(x: float32x4_t) -> float32x4_t {
        unsafe {
            let a = vabsq_f32(x);
            let z = vmulq_f32(x, x);
            let mut p = vfmaq_f32(vdupq_n_f32(TH2), vdupq_n_f32(TH3), z);
            p = vfmaq_f32(vdupq_n_f32(TH1), p, z);
            p = vfmaq_f32(vdupq_n_f32(TH0), p, z);
            p = vfmaq_f32(vdupq_n_f32(THM), p, z);
            let small = vfmaq_f32(x, vmulq_f32(p, z), x);

            let y = vminq_f32(vmulq_f32(a, vdupq_n_f32(2.0 * LOG2E)), vdupq_n_f32(80.0));
            let e = exp2_clamped(y);
            let mag = vsubq_f32(vdupq_n_f32(1.0), vmulq_f32(vdupq_n_f32(2.0), rcp_nr(vaddq_f32(e, vdupq_n_f32(1.0)))));
            let sign_mask = vdupq_n_u32(0x8000_0000);
            let big = vreinterpretq_f32_u32(vorrq_u32(
                vandq_u32(vreinterpretq_u32_f32(x), sign_mask),
                vreinterpretq_u32_f32(mag),
            ));
            let is_small = vcltq_f32(a, vdupq_n_f32(0.625));
            vbslq_f32(is_small, small, big)
        }
    }

    #[inline(always)]
    unsafe fn sigmoid_vec(x: float32x4_t) -> float32x4_t {
        unsafe {
            let y = vminq_f32(vmaxq_f32(vmulq_f32(x, vdupq_n_f32(-LOG2E)), vdupq_n_f32(-126.0)), vdupq_n_f32(80.0));
            rcp_nr(vaddq_f32(vdupq_n_f32(1.0), exp2_clamped(y)))
        }
    }

    pub unsafe fn softmax_unnorm(row: &mut [f32], scale: f32) -> f32 {
        unsafe {
            let n = row.len();
            let ptr = row.as_mut_ptr();
            // Pass 1: 4x unrolled max
            let mut m0 = vdupq_n_f32(f32::NEG_INFINITY);
            let mut m1 = m0;
            let mut m2 = m0;
            let mut m3 = m0;
            let mut i = 0;
            while i + 16 <= n {
                m0 = vmaxq_f32(m0, vld1q_f32(ptr.add(i)));
                m1 = vmaxq_f32(m1, vld1q_f32(ptr.add(i + 4)));
                m2 = vmaxq_f32(m2, vld1q_f32(ptr.add(i + 8)));
                m3 = vmaxq_f32(m3, vld1q_f32(ptr.add(i + 12)));
                i += 16;
            }
            while i + 4 <= n {
                m0 = vmaxq_f32(m0, vld1q_f32(ptr.add(i)));
                i += 4;
            }
            let m01 = vmaxq_f32(m0, m1);
            let m23 = vmaxq_f32(m2, m3);
            let mut mx = vmaxvq_f32(vmaxq_f32(m01, m23));
            while i < n {
                mx = mx.max(*ptr.add(i));
                i += 1;
            }

            // Pass 2 (fused exp2 + sum): 4x unrolled
            let s_val = scale * LOG2E;
            let m_val = mx * s_val;
            let vs = vdupq_n_f32(s_val);
            let vnm = vdupq_n_f32(-m_val);
            let vcut = vdupq_n_f32(SM_CUT_LOG2);
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = s0;
            let mut s2 = s0;
            let mut s3 = s0;

            let mut j = 0;
            while j + 16 <= n {
                let x0 = vfmaq_f32(vnm, vld1q_f32(ptr.add(j)), vs);
                let x1 = vfmaq_f32(vnm, vld1q_f32(ptr.add(j + 4)), vs);
                let x2 = vfmaq_f32(vnm, vld1q_f32(ptr.add(j + 8)), vs);
                let x3 = vfmaq_f32(vnm, vld1q_f32(ptr.add(j + 12)), vs);

                let k0 = vcgeq_f32(x0, vcut);
                let k1 = vcgeq_f32(x1, vcut);
                let k2 = vcgeq_f32(x2, vcut);
                let k3 = vcgeq_f32(x3, vcut);

                let e0 = exp2_clamped(vmaxq_f32(x0, vcut));
                let e1 = exp2_clamped(vmaxq_f32(x1, vcut));
                let e2 = exp2_clamped(vmaxq_f32(x2, vcut));
                let e3 = exp2_clamped(vmaxq_f32(x3, vcut));

                let w0 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(e0), k0));
                let w1 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(e1), k1));
                let w2 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(e2), k2));
                let w3 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(e3), k3));

                vst1q_f32(ptr.add(j), w0);
                vst1q_f32(ptr.add(j + 4), w1);
                vst1q_f32(ptr.add(j + 8), w2);
                vst1q_f32(ptr.add(j + 12), w3);

                s0 = vaddq_f32(s0, w0);
                s1 = vaddq_f32(s1, w1);
                s2 = vaddq_f32(s2, w2);
                s3 = vaddq_f32(s3, w3);
                j += 16;
            }
            while j + 4 <= n {
                let x0 = vfmaq_f32(vnm, vld1q_f32(ptr.add(j)), vs);
                let k0 = vcgeq_f32(x0, vcut);
                let e0 = exp2_clamped(vmaxq_f32(x0, vcut));
                let w0 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(e0), k0));
                vst1q_f32(ptr.add(j), w0);
                s0 = vaddq_f32(s0, w0);
                j += 4;
            }
            let sum_v = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
            let mut sum = (vgetq_lane_f32::<0>(sum_v) as f64 + vgetq_lane_f32::<1>(sum_v) as f64)
                + (vgetq_lane_f32::<2>(sum_v) as f64 + vgetq_lane_f32::<3>(sum_v) as f64);
            while j < n {
                let y = (*ptr.add(j)).mul_add(s_val, -m_val);
                let w = if y < SM_CUT_LOG2 { 0.0 } else { exp2_scalar(y) };
                *ptr.add(j) = w;
                sum += w as f64;
                j += 1;
            }
            (1.0 / sum) as f32
        }
    }

    pub unsafe fn scale_copy(src: &[f32], dst: &mut [f32], s: f32) {
        unsafe {
            let n = src.len();
            let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
            let vs = vdupq_n_f32(s);
            let mut i = 0;
            while i + 16 <= n {
                vst1q_f32(dp.add(i), vmulq_f32(vld1q_f32(sp.add(i)), vs));
                vst1q_f32(dp.add(i + 4), vmulq_f32(vld1q_f32(sp.add(i + 4)), vs));
                vst1q_f32(dp.add(i + 8), vmulq_f32(vld1q_f32(sp.add(i + 8)), vs));
                vst1q_f32(dp.add(i + 12), vmulq_f32(vld1q_f32(sp.add(i + 12)), vs));
                i += 16;
            }
            while i + 4 <= n {
                vst1q_f32(dp.add(i), vmulq_f32(vld1q_f32(sp.add(i)), vs));
                i += 4;
            }
            while i < n {
                *dp.add(i) = *sp.add(i) * s;
                i += 1;
            }
        }
    }

    pub unsafe fn scale_slice(row: &mut [f32], s: f32) {
        unsafe {
            let n = row.len();
            let ptr = row.as_mut_ptr();
            let vs = vdupq_n_f32(s);
            let mut i = 0;
            while i + 16 <= n {
                vst1q_f32(ptr.add(i), vmulq_f32(vld1q_f32(ptr.add(i)), vs));
                vst1q_f32(ptr.add(i + 4), vmulq_f32(vld1q_f32(ptr.add(i + 4)), vs));
                vst1q_f32(ptr.add(i + 8), vmulq_f32(vld1q_f32(ptr.add(i + 8)), vs));
                vst1q_f32(ptr.add(i + 12), vmulq_f32(vld1q_f32(ptr.add(i + 12)), vs));
                i += 16;
            }
            while i + 4 <= n {
                vst1q_f32(ptr.add(i), vmulq_f32(vld1q_f32(ptr.add(i)), vs));
                i += 4;
            }
            while i < n {
                *ptr.add(i) *= s;
                i += 1;
            }
        }
    }

    pub unsafe fn gelu_slice(x: &mut [f32]) {
        unsafe {
            let n = x.len();
            let ptr = x.as_mut_ptr();
            let mut i = 0;
            while i + 16 <= n {
                let v0 = gelu_vec(vld1q_f32(ptr.add(i)));
                let v1 = gelu_vec(vld1q_f32(ptr.add(i + 4)));
                let v2 = gelu_vec(vld1q_f32(ptr.add(i + 8)));
                let v3 = gelu_vec(vld1q_f32(ptr.add(i + 12)));
                vst1q_f32(ptr.add(i), v0);
                vst1q_f32(ptr.add(i + 4), v1);
                vst1q_f32(ptr.add(i + 8), v2);
                vst1q_f32(ptr.add(i + 12), v3);
                i += 16;
            }
            while i + 4 <= n {
                vst1q_f32(ptr.add(i), gelu_vec(vld1q_f32(ptr.add(i))));
                i += 4;
            }
            while i < n {
                *ptr.add(i) = gelu_scalar(*ptr.add(i));
                i += 1;
            }
        }
    }

    pub unsafe fn bias_gelu_row(v: &mut [f32], b: &[f32]) {
        unsafe {
            let n = v.len();
            debug_assert_eq!(n, b.len());
            let vp = v.as_mut_ptr();
            let bp = b.as_ptr();
            let mut i = 0;
            while i + 16 <= n {
                let x0 = vaddq_f32(vld1q_f32(vp.add(i)), vld1q_f32(bp.add(i)));
                let x1 = vaddq_f32(vld1q_f32(vp.add(i + 4)), vld1q_f32(bp.add(i + 4)));
                let x2 = vaddq_f32(vld1q_f32(vp.add(i + 8)), vld1q_f32(bp.add(i + 8)));
                let x3 = vaddq_f32(vld1q_f32(vp.add(i + 12)), vld1q_f32(bp.add(i + 12)));
                vst1q_f32(vp.add(i), gelu_vec(x0));
                vst1q_f32(vp.add(i + 4), gelu_vec(x1));
                vst1q_f32(vp.add(i + 8), gelu_vec(x2));
                vst1q_f32(vp.add(i + 12), gelu_vec(x3));
                i += 16;
            }
            while i + 4 <= n {
                let x0 = vaddq_f32(vld1q_f32(vp.add(i)), vld1q_f32(bp.add(i)));
                vst1q_f32(vp.add(i), gelu_vec(x0));
                i += 4;
            }
            while i < n {
                *vp.add(i) = gelu_scalar(*vp.add(i) + *bp.add(i));
                i += 1;
            }
        }
    }

    pub unsafe fn bias_gelu_slice(v: &mut [f32], b: f32) {
        unsafe {
            let n = v.len();
            let vp = v.as_mut_ptr();
            let vb = vdupq_n_f32(b);
            let mut i = 0;
            while i + 16 <= n {
                let x0 = vaddq_f32(vld1q_f32(vp.add(i)), vb);
                let x1 = vaddq_f32(vld1q_f32(vp.add(i + 4)), vb);
                let x2 = vaddq_f32(vld1q_f32(vp.add(i + 8)), vb);
                let x3 = vaddq_f32(vld1q_f32(vp.add(i + 12)), vb);
                vst1q_f32(vp.add(i), gelu_vec(x0));
                vst1q_f32(vp.add(i + 4), gelu_vec(x1));
                vst1q_f32(vp.add(i + 8), gelu_vec(x2));
                vst1q_f32(vp.add(i + 12), gelu_vec(x3));
                i += 16;
            }
            while i + 4 <= n {
                vst1q_f32(vp.add(i), gelu_vec(vaddq_f32(vld1q_f32(vp.add(i)), vb)));
                i += 4;
            }
            while i < n {
                *vp.add(i) = gelu_scalar(*vp.add(i) + b);
                i += 1;
            }
        }
    }

    pub unsafe fn bias_tanh_row(v: &mut [f32], b: &[f32]) {
        unsafe {
            let n = v.len();
            debug_assert_eq!(n, b.len());
            let vp = v.as_mut_ptr();
            let bp = b.as_ptr();
            let mut i = 0;
            while i + 16 <= n {
                let x0 = vaddq_f32(vld1q_f32(vp.add(i)), vld1q_f32(bp.add(i)));
                let x1 = vaddq_f32(vld1q_f32(vp.add(i + 4)), vld1q_f32(bp.add(i + 4)));
                let x2 = vaddq_f32(vld1q_f32(vp.add(i + 8)), vld1q_f32(bp.add(i + 8)));
                let x3 = vaddq_f32(vld1q_f32(vp.add(i + 12)), vld1q_f32(bp.add(i + 12)));
                vst1q_f32(vp.add(i), tanh_vec(x0));
                vst1q_f32(vp.add(i + 4), tanh_vec(x1));
                vst1q_f32(vp.add(i + 8), tanh_vec(x2));
                vst1q_f32(vp.add(i + 12), tanh_vec(x3));
                i += 16;
            }
            while i + 4 <= n {
                let x0 = vaddq_f32(vld1q_f32(vp.add(i)), vld1q_f32(bp.add(i)));
                vst1q_f32(vp.add(i), tanh_vec(x0));
                i += 4;
            }
            while i < n {
                *vp.add(i) = tanh_scalar(*vp.add(i) + *bp.add(i));
                i += 1;
            }
        }
    }

    pub unsafe fn glu_bias_row(o: &mut [f32], a: &[f32], g: &[f32], ba: &[f32], bg: &[f32]) {
        unsafe {
            let n = o.len();
            let (op, ap, gp, bap, bgp) = (o.as_mut_ptr(), a.as_ptr(), g.as_ptr(), ba.as_ptr(), bg.as_ptr());
            let mut i = 0;
            while i + 8 <= n {
                let a0 = vaddq_f32(vld1q_f32(ap.add(i)), vld1q_f32(bap.add(i)));
                let g0 = vaddq_f32(vld1q_f32(gp.add(i)), vld1q_f32(bgp.add(i)));
                let a1 = vaddq_f32(vld1q_f32(ap.add(i + 4)), vld1q_f32(bap.add(i + 4)));
                let g1 = vaddq_f32(vld1q_f32(gp.add(i + 4)), vld1q_f32(bgp.add(i + 4)));
                vst1q_f32(op.add(i), vmulq_f32(a0, sigmoid_vec(g0)));
                vst1q_f32(op.add(i + 4), vmulq_f32(a1, sigmoid_vec(g1)));
                i += 8;
            }
            while i + 4 <= n {
                let a0 = vaddq_f32(vld1q_f32(ap.add(i)), vld1q_f32(bap.add(i)));
                let g0 = vaddq_f32(vld1q_f32(gp.add(i)), vld1q_f32(bgp.add(i)));
                vst1q_f32(op.add(i), vmulq_f32(a0, sigmoid_vec(g0)));
                i += 4;
            }
            while i < n {
                *op.add(i) = (*ap.add(i) + *bap.add(i)) * sigmoid_scalar(*gp.add(i) + *bgp.add(i));
                i += 1;
            }
        }
    }

    pub unsafe fn rms_norm_row(x: &[f32], o: &mut [f32], scale: f32, gamma: &[f32]) {
        unsafe {
            let n = x.len();
            let (xp, op, gp) = (x.as_ptr(), o.as_mut_ptr(), gamma.as_ptr());
            let mut s0 = vdupq_n_f64(0.0);
            let mut s1 = s0;
            let mut s2 = s0;
            let mut s3 = s0;
            let mut i = 0;
            while i + 8 <= n {
                let v0 = vld1q_f32(xp.add(i));
                let v1 = vld1q_f32(xp.add(i + 4));
                let d0 = vcvt_f64_f32(vget_low_f32(v0));
                let d1 = vcvt_high_f64_f32(v0);
                let d2 = vcvt_f64_f32(vget_low_f32(v1));
                let d3 = vcvt_high_f64_f32(v1);
                s0 = vfmaq_f64(s0, d0, d0);
                s1 = vfmaq_f64(s1, d1, d1);
                s2 = vfmaq_f64(s2, d2, d2);
                s3 = vfmaq_f64(s3, d3, d3);
                i += 8;
            }
            let sum_v = vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3));
            let mut ss = vgetq_lane_f64::<0>(sum_v) + vgetq_lane_f64::<1>(sum_v);
            while i < n {
                let v = *xp.add(i) as f64;
                ss += v * v;
                i += 1;
            }
            let inv_n = 1.0 / (ss.sqrt() as f32).max(1e-12);
            let factor = inv_n * scale;
            let vf = vdupq_n_f32(factor);
            let mut j = 0;
            while j + 16 <= n {
                vst1q_f32(op.add(j), vmulq_f32(vmulq_f32(vld1q_f32(xp.add(j)), vf), vld1q_f32(gp.add(j))));
                vst1q_f32(op.add(j + 4), vmulq_f32(vmulq_f32(vld1q_f32(xp.add(j + 4)), vf), vld1q_f32(gp.add(j + 4))));
                vst1q_f32(op.add(j + 8), vmulq_f32(vmulq_f32(vld1q_f32(xp.add(j + 8)), vf), vld1q_f32(gp.add(j + 8))));
                vst1q_f32(op.add(j + 12), vmulq_f32(vmulq_f32(vld1q_f32(xp.add(j + 12)), vf), vld1q_f32(gp.add(j + 12))));
                j += 16;
            }
            while j + 4 <= n {
                vst1q_f32(op.add(j), vmulq_f32(vmulq_f32(vld1q_f32(xp.add(j)), vf), vld1q_f32(gp.add(j))));
                j += 4;
            }
            while j < n {
                *op.add(j) = *xp.add(j) * factor * *gp.add(j);
                j += 1;
            }
        }
    }

    /// Rotate pairs (a, b) -> (a*c - b*s, b*c + a*s) using NEON vld2q/vst2q de-interleaving.
    pub unsafe fn rope_row(x: &mut [f32], c: &[f32], s: &[f32]) {
        unsafe {
            let h = c.len();
            let dim_head = 2 * h;
            let cp = c.as_ptr();
            let sp = s.as_ptr();
            for head in x.chunks_exact_mut(dim_head) {
                let hp = head.as_mut_ptr();
                let mut i = 0;
                while i + 4 <= h {
                    let ab = vld2q_f32(hp.add(2 * i));
                    let vc = vld1q_f32(cp.add(i));
                    let vs = vld1q_f32(sp.add(i));
                    let r0 = vsubq_f32(vmulq_f32(ab.0, vc), vmulq_f32(ab.1, vs));
                    let r1 = vaddq_f32(vmulq_f32(ab.1, vc), vmulq_f32(ab.0, vs));
                    vst2q_f32(hp.add(2 * i), float32x4x2_t(r0, r1));
                    i += 4;
                }
                while i < h {
                    let a = *hp.add(2 * i);
                    let b = *hp.add(2 * i + 1);
                    let ci = *cp.add(i);
                    let si = *sp.add(i);
                    *hp.add(2 * i) = a * ci - b * si;
                    *hp.add(2 * i + 1) = b * ci + a * si;
                    i += 1;
                }
            }
        }
    }

    /// Rotate one head from `src` (dim_head) into `dst` (dim_head), fusing RoPE with copy.
    pub unsafe fn rope_copy_head(src: &[f32], dst: &mut [f32], c: &[f32], s: &[f32]) {
        unsafe {
            let h = c.len();
            let sp_in = src.as_ptr();
            let dp = dst.as_mut_ptr();
            let cp = c.as_ptr();
            let sp = s.as_ptr();
            let mut i = 0;
            while i + 4 <= h {
                let ab = vld2q_f32(sp_in.add(2 * i));
                let vc = vld1q_f32(cp.add(i));
                let vs = vld1q_f32(sp.add(i));
                let r0 = vsubq_f32(vmulq_f32(ab.0, vc), vmulq_f32(ab.1, vs));
                let r1 = vaddq_f32(vmulq_f32(ab.1, vc), vmulq_f32(ab.0, vs));
                vst2q_f32(dp.add(2 * i), float32x4x2_t(r0, r1));
                i += 4;
            }
            while i < h {
                let a = *sp_in.add(2 * i);
                let b = *sp_in.add(2 * i + 1);
                let ci = *cp.add(i);
                let si = *sp.add(i);
                *dp.add(2 * i) = a * ci - b * si;
                *dp.add(2 * i + 1) = b * ci + a * si;
                i += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// x86_64 AVX2 + FMA implementations (4x unrolled = 32 floats/iter)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn rcp_nr(x: __m256) -> __m256 {
        unsafe {
            let e = _mm256_rcp_ps(x);
            // One Newton step: e * (2 - x * e) gives ~23-bit precision
            let two = _mm256_set1_ps(2.0);
            _mm256_mul_ps(e, _mm256_fnmadd_ps(x, e, two))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn exp2_clamped(y: __m256) -> __m256 {
        unsafe {
            let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(y);
            let f = _mm256_sub_ps(y, n);
            let f2 = _mm256_mul_ps(f, f);
            let p01 = _mm256_fmadd_ps(_mm256_set1_ps(E2_C1), f, _mm256_set1_ps(E2_C0));
            let p23 = _mm256_fmadd_ps(_mm256_set1_ps(E2_C3), f, _mm256_set1_ps(E2_C2));
            let p45 = _mm256_fmadd_ps(_mm256_set1_ps(E2_C5), f, _mm256_set1_ps(E2_C4));
            let p = _mm256_fmadd_ps(f2, _mm256_fmadd_ps(f2, p45, p23), p01);
            let ni = _mm256_cvtps_epi32(n);
            let exp_bits = _mm256_slli_epi32::<23>(_mm256_add_epi32(ni, _mm256_set1_epi32(127)));
            _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn gelu_vec(x: __m256) -> __m256 {
        unsafe {
            let u = _mm256_mul_ps(x, _mm256_set1_ps(-FRAC_1_SQRT_2));
            let sign_mask = _mm256_set1_ps(-0.0);
            let z = _mm256_andnot_ps(sign_mask, u);
            let denom = _mm256_fmadd_ps(_mm256_set1_ps(0.5), z, _mm256_set1_ps(1.0));
            let t = rcp_nr(denom);
            let t2 = _mm256_mul_ps(t, t);
            let t4 = _mm256_mul_ps(t2, t2);
            let t8 = _mm256_mul_ps(t4, t4);
            let q0 = _mm256_fmadd_ps(_mm256_set1_ps(NR8), t, _mm256_set1_ps(NR9));
            let q1 = _mm256_fmadd_ps(_mm256_set1_ps(NR6), t, _mm256_set1_ps(NR7));
            let q2 = _mm256_fmadd_ps(_mm256_set1_ps(NR4), t, _mm256_set1_ps(NR5));
            let q3 = _mm256_fmadd_ps(_mm256_set1_ps(NR2), t, _mm256_set1_ps(NR3));
            let q4 = _mm256_fmadd_ps(_mm256_set1_ps(NR0), t, _mm256_set1_ps(NR1));
            let r0 = _mm256_fmadd_ps(t2, q1, q0);
            let r1 = _mm256_fmadd_ps(t2, q3, q2);
            let poly = _mm256_fmadd_ps(t8, q4, _mm256_fmadd_ps(t4, r1, r0));
            let zz = _mm256_mul_ps(z, z);
            let e = _mm256_fmadd_ps(zz, _mm256_set1_ps(-LOG2E), poly);
            let lo = _mm256_set1_ps(-126.0);
            let mask = _mm256_cmp_ps::<_CMP_GT_OQ>(e, lo);
            let ec = _mm256_min_ps(_mm256_max_ps(e, lo), _mm256_setzero_ps());
            let ans = _mm256_and_ps(_mm256_mul_ps(t, exp2_clamped(ec)), mask);
            let u_ge_0 = _mm256_cmp_ps::<_CMP_GE_OQ>(u, _mm256_setzero_ps());
            let erfc = _mm256_blendv_ps(_mm256_sub_ps(_mm256_set1_ps(2.0), ans), ans, u_ge_0);
            _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5), x), erfc)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn tanh_vec(x: __m256) -> __m256 {
        unsafe {
            let sign_mask = _mm256_set1_ps(-0.0);
            let a = _mm256_andnot_ps(sign_mask, x);
            let z = _mm256_mul_ps(x, x);
            let mut p = _mm256_fmadd_ps(_mm256_set1_ps(TH3), z, _mm256_set1_ps(TH2));
            p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(TH1));
            p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(TH0));
            p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(THM));
            let small = _mm256_fmadd_ps(_mm256_mul_ps(p, z), x, x);

            let y = _mm256_min_ps(_mm256_mul_ps(a, _mm256_set1_ps(2.0 * LOG2E)), _mm256_set1_ps(80.0));
            let e = exp2_clamped(y);
            let mag = _mm256_sub_ps(
                _mm256_set1_ps(1.0),
                _mm256_mul_ps(_mm256_set1_ps(2.0), rcp_nr(_mm256_add_ps(e, _mm256_set1_ps(1.0)))),
            );
            let big = _mm256_or_ps(_mm256_and_ps(x, sign_mask), mag);
            let is_small = _mm256_cmp_ps::<_CMP_LT_OQ>(a, _mm256_set1_ps(0.625));
            _mm256_blendv_ps(big, small, is_small)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn sigmoid_vec(x: __m256) -> __m256 {
        unsafe {
            let y = _mm256_min_ps(
                _mm256_max_ps(_mm256_mul_ps(x, _mm256_set1_ps(-LOG2E)), _mm256_set1_ps(-126.0)),
                _mm256_set1_ps(80.0),
            );
            rcp_nr(_mm256_add_ps(_mm256_set1_ps(1.0), exp2_clamped(y)))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn softmax_unnorm(row: &mut [f32], scale: f32) -> f32 {
        unsafe {
            let n = row.len();
            let ptr = row.as_mut_ptr();
            let mut m0 = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut m1 = m0;
            let mut m2 = m0;
            let mut m3 = m0;
            let mut i = 0;
            while i + 32 <= n {
                m0 = _mm256_max_ps(m0, _mm256_loadu_ps(ptr.add(i)));
                m1 = _mm256_max_ps(m1, _mm256_loadu_ps(ptr.add(i + 8)));
                m2 = _mm256_max_ps(m2, _mm256_loadu_ps(ptr.add(i + 16)));
                m3 = _mm256_max_ps(m3, _mm256_loadu_ps(ptr.add(i + 24)));
                i += 32;
            }
            while i + 8 <= n {
                m0 = _mm256_max_ps(m0, _mm256_loadu_ps(ptr.add(i)));
                i += 8;
            }
            let m01 = _mm256_max_ps(m0, m1);
            let m23 = _mm256_max_ps(m2, m3);
            let m = _mm256_max_ps(m01, m23);
            let hi = _mm256_extractf128_ps::<1>(m);
            let lo = _mm256_castps256_ps128(m);
            let m4 = _mm_max_ps(lo, hi);
            let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            let m1 = _mm_max_ss(m2, _mm_shuffle_ps::<1>(m2, m2));
            let mut mx = _mm_cvtss_f32(m1);
            while i < n {
                mx = mx.max(*ptr.add(i));
                i += 1;
            }

            let s_val = scale * LOG2E;
            let m_val = mx * s_val;
            let vs = _mm256_set1_ps(s_val);
            let vnm = _mm256_set1_ps(-m_val);
            let vcut = _mm256_set1_ps(SM_CUT_LOG2);
            let mut s0 = _mm256_setzero_ps();
            let mut s1 = s0;
            let mut s2 = s0;
            let mut s3 = s0;

            let mut j = 0;
            while j + 32 <= n {
                let x0 = _mm256_fmadd_ps(_mm256_loadu_ps(ptr.add(j)), vs, vnm);
                let x1 = _mm256_fmadd_ps(_mm256_loadu_ps(ptr.add(j + 8)), vs, vnm);
                let x2 = _mm256_fmadd_ps(_mm256_loadu_ps(ptr.add(j + 16)), vs, vnm);
                let x3 = _mm256_fmadd_ps(_mm256_loadu_ps(ptr.add(j + 24)), vs, vnm);

                let k0 = _mm256_cmp_ps::<_CMP_GE_OQ>(x0, vcut);
                let k1 = _mm256_cmp_ps::<_CMP_GE_OQ>(x1, vcut);
                let k2 = _mm256_cmp_ps::<_CMP_GE_OQ>(x2, vcut);
                let k3 = _mm256_cmp_ps::<_CMP_GE_OQ>(x3, vcut);

                let w0 = _mm256_and_ps(exp2_clamped(_mm256_max_ps(x0, vcut)), k0);
                let w1 = _mm256_and_ps(exp2_clamped(_mm256_max_ps(x1, vcut)), k1);
                let w2 = _mm256_and_ps(exp2_clamped(_mm256_max_ps(x2, vcut)), k2);
                let w3 = _mm256_and_ps(exp2_clamped(_mm256_max_ps(x3, vcut)), k3);

                _mm256_storeu_ps(ptr.add(j), w0);
                _mm256_storeu_ps(ptr.add(j + 8), w1);
                _mm256_storeu_ps(ptr.add(j + 16), w2);
                _mm256_storeu_ps(ptr.add(j + 24), w3);

                s0 = _mm256_add_ps(s0, w0);
                s1 = _mm256_add_ps(s1, w1);
                s2 = _mm256_add_ps(s2, w2);
                s3 = _mm256_add_ps(s3, w3);
                j += 32;
            }
            while j + 8 <= n {
                let x0 = _mm256_fmadd_ps(_mm256_loadu_ps(ptr.add(j)), vs, vnm);
                let k0 = _mm256_cmp_ps::<_CMP_GE_OQ>(x0, vcut);
                let w0 = _mm256_and_ps(exp2_clamped(_mm256_max_ps(x0, vcut)), k0);
                _mm256_storeu_ps(ptr.add(j), w0);
                s0 = _mm256_add_ps(s0, w0);
                j += 8;
            }
            let sum_v = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
            let mut lanes = [0.0f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), sum_v);
            let mut sum: f64 = lanes.iter().map(|&v| v as f64).sum();
            while j < n {
                let y = (*ptr.add(j)).mul_add(s_val, -m_val);
                let w = if y < SM_CUT_LOG2 { 0.0 } else { exp2_scalar(y) };
                *ptr.add(j) = w;
                sum += w as f64;
                j += 1;
            }
            (1.0 / sum) as f32
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn scale_copy(src: &[f32], dst: &mut [f32], s: f32) {
        unsafe {
            let n = src.len();
            let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
            let vs = _mm256_set1_ps(s);
            let mut i = 0;
            while i + 32 <= n {
                _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(_mm256_loadu_ps(sp.add(i)), vs));
                _mm256_storeu_ps(dp.add(i + 8), _mm256_mul_ps(_mm256_loadu_ps(sp.add(i + 8)), vs));
                _mm256_storeu_ps(dp.add(i + 16), _mm256_mul_ps(_mm256_loadu_ps(sp.add(i + 16)), vs));
                _mm256_storeu_ps(dp.add(i + 24), _mm256_mul_ps(_mm256_loadu_ps(sp.add(i + 24)), vs));
                i += 32;
            }
            while i + 8 <= n {
                _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(_mm256_loadu_ps(sp.add(i)), vs));
                i += 8;
            }
            while i < n {
                *dp.add(i) = *sp.add(i) * s;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn scale_slice(row: &mut [f32], s: f32) {
        unsafe {
            let n = row.len();
            let ptr = row.as_mut_ptr();
            let vs = _mm256_set1_ps(s);
            let mut i = 0;
            while i + 32 <= n {
                _mm256_storeu_ps(ptr.add(i), _mm256_mul_ps(_mm256_loadu_ps(ptr.add(i)), vs));
                _mm256_storeu_ps(ptr.add(i + 8), _mm256_mul_ps(_mm256_loadu_ps(ptr.add(i + 8)), vs));
                _mm256_storeu_ps(ptr.add(i + 16), _mm256_mul_ps(_mm256_loadu_ps(ptr.add(i + 16)), vs));
                _mm256_storeu_ps(ptr.add(i + 24), _mm256_mul_ps(_mm256_loadu_ps(ptr.add(i + 24)), vs));
                i += 32;
            }
            while i + 8 <= n {
                _mm256_storeu_ps(ptr.add(i), _mm256_mul_ps(_mm256_loadu_ps(ptr.add(i)), vs));
                i += 8;
            }
            while i < n {
                *ptr.add(i) *= s;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gelu_slice(x: &mut [f32]) {
        unsafe {
            let n = x.len();
            let ptr = x.as_mut_ptr();
            let mut i = 0;
            while i + 32 <= n {
                _mm256_storeu_ps(ptr.add(i), gelu_vec(_mm256_loadu_ps(ptr.add(i))));
                _mm256_storeu_ps(ptr.add(i + 8), gelu_vec(_mm256_loadu_ps(ptr.add(i + 8))));
                _mm256_storeu_ps(ptr.add(i + 16), gelu_vec(_mm256_loadu_ps(ptr.add(i + 16))));
                _mm256_storeu_ps(ptr.add(i + 24), gelu_vec(_mm256_loadu_ps(ptr.add(i + 24))));
                i += 32;
            }
            while i + 8 <= n {
                _mm256_storeu_ps(ptr.add(i), gelu_vec(_mm256_loadu_ps(ptr.add(i))));
                i += 8;
            }
            while i < n {
                *ptr.add(i) = gelu_scalar(*ptr.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn bias_gelu_row(v: &mut [f32], b: &[f32]) {
        unsafe {
            let n = v.len();
            let (vp, bp) = (v.as_mut_ptr(), b.as_ptr());
            let mut i = 0;
            while i + 32 <= n {
                let x0 = _mm256_add_ps(_mm256_loadu_ps(vp.add(i)), _mm256_loadu_ps(bp.add(i)));
                let x1 = _mm256_add_ps(_mm256_loadu_ps(vp.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8)));
                let x2 = _mm256_add_ps(_mm256_loadu_ps(vp.add(i + 16)), _mm256_loadu_ps(bp.add(i + 16)));
                let x3 = _mm256_add_ps(_mm256_loadu_ps(vp.add(i + 24)), _mm256_loadu_ps(bp.add(i + 24)));
                _mm256_storeu_ps(vp.add(i), gelu_vec(x0));
                _mm256_storeu_ps(vp.add(i + 8), gelu_vec(x1));
                _mm256_storeu_ps(vp.add(i + 16), gelu_vec(x2));
                _mm256_storeu_ps(vp.add(i + 24), gelu_vec(x3));
                i += 32;
            }
            while i + 8 <= n {
                let x0 = _mm256_add_ps(_mm256_loadu_ps(vp.add(i)), _mm256_loadu_ps(bp.add(i)));
                _mm256_storeu_ps(vp.add(i), gelu_vec(x0));
                i += 8;
            }
            while i < n {
                *vp.add(i) = gelu_scalar(*vp.add(i) + *bp.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn bias_gelu_slice(v: &mut [f32], b: f32) {
        unsafe {
            let n = v.len();
            let vp = v.as_mut_ptr();
            let vb = _mm256_set1_ps(b);
            let mut i = 0;
            while i + 32 <= n {
                _mm256_storeu_ps(vp.add(i), gelu_vec(_mm256_add_ps(_mm256_loadu_ps(vp.add(i)), vb)));
                _mm256_storeu_ps(vp.add(i + 8), gelu_vec(_mm256_add_ps(_mm256_loadu_ps(vp.add(i + 8)), vb)));
                _mm256_storeu_ps(vp.add(i + 16), gelu_vec(_mm256_add_ps(_mm256_loadu_ps(vp.add(i + 16)), vb)));
                _mm256_storeu_ps(vp.add(i + 24), gelu_vec(_mm256_add_ps(_mm256_loadu_ps(vp.add(i + 24)), vb)));
                i += 32;
            }
            while i + 8 <= n {
                _mm256_storeu_ps(vp.add(i), gelu_vec(_mm256_add_ps(_mm256_loadu_ps(vp.add(i)), vb)));
                i += 8;
            }
            while i < n {
                *vp.add(i) = gelu_scalar(*vp.add(i) + b);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn bias_tanh_row(v: &mut [f32], b: &[f32]) {
        unsafe {
            let n = v.len();
            let (vp, bp) = (v.as_mut_ptr(), b.as_ptr());
            let mut i = 0;
            while i + 32 <= n {
                let x0 = _mm256_add_ps(_mm256_loadu_ps(vp.add(i)), _mm256_loadu_ps(bp.add(i)));
                let x1 = _mm256_add_ps(_mm256_loadu_ps(vp.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8)));
                let x2 = _mm256_add_ps(_mm256_loadu_ps(vp.add(i + 16)), _mm256_loadu_ps(bp.add(i + 16)));
                let x3 = _mm256_add_ps(_mm256_loadu_ps(vp.add(i + 24)), _mm256_loadu_ps(bp.add(i + 24)));
                _mm256_storeu_ps(vp.add(i), tanh_vec(x0));
                _mm256_storeu_ps(vp.add(i + 8), tanh_vec(x1));
                _mm256_storeu_ps(vp.add(i + 16), tanh_vec(x2));
                _mm256_storeu_ps(vp.add(i + 24), tanh_vec(x3));
                i += 32;
            }
            while i + 8 <= n {
                let x0 = _mm256_add_ps(_mm256_loadu_ps(vp.add(i)), _mm256_loadu_ps(bp.add(i)));
                _mm256_storeu_ps(vp.add(i), tanh_vec(x0));
                i += 8;
            }
            while i < n {
                *vp.add(i) = tanh_scalar(*vp.add(i) + *bp.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn glu_bias_row(o: &mut [f32], a: &[f32], g: &[f32], ba: &[f32], bg: &[f32]) {
        unsafe {
            let n = o.len();
            let (op, ap, gp, bap, bgp) = (o.as_mut_ptr(), a.as_ptr(), g.as_ptr(), ba.as_ptr(), bg.as_ptr());
            let mut i = 0;
            while i + 16 <= n {
                let a0 = _mm256_add_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bap.add(i)));
                let g0 = _mm256_add_ps(_mm256_loadu_ps(gp.add(i)), _mm256_loadu_ps(bgp.add(i)));
                let a1 = _mm256_add_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bap.add(i + 8)));
                let g1 = _mm256_add_ps(_mm256_loadu_ps(gp.add(i + 8)), _mm256_loadu_ps(bgp.add(i + 8)));
                _mm256_storeu_ps(op.add(i), _mm256_mul_ps(a0, sigmoid_vec(g0)));
                _mm256_storeu_ps(op.add(i + 8), _mm256_mul_ps(a1, sigmoid_vec(g1)));
                i += 16;
            }
            while i + 8 <= n {
                let a0 = _mm256_add_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bap.add(i)));
                let g0 = _mm256_add_ps(_mm256_loadu_ps(gp.add(i)), _mm256_loadu_ps(bgp.add(i)));
                _mm256_storeu_ps(op.add(i), _mm256_mul_ps(a0, sigmoid_vec(g0)));
                i += 8;
            }
            while i < n {
                *op.add(i) = (*ap.add(i) + *bap.add(i)) * sigmoid_scalar(*gp.add(i) + *bgp.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn rms_norm_row(x: &[f32], o: &mut [f32], scale: f32, gamma: &[f32]) {
        unsafe {
            let n = x.len();
            let (xp, op, gp) = (x.as_ptr(), o.as_mut_ptr(), gamma.as_ptr());
            let mut s0 = _mm256_setzero_pd();
            let mut s1 = s0;
            let mut i = 0;
            while i + 8 <= n {
                let d0 = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(i)));
                let d1 = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(i + 4)));
                s0 = _mm256_fmadd_pd(d0, d0, s0);
                s1 = _mm256_fmadd_pd(d1, d1, s1);
                i += 8;
            }
            let sv = _mm256_add_pd(s0, s1);
            let mut lanes = [0.0f64; 4];
            _mm256_storeu_pd(lanes.as_mut_ptr(), sv);
            let mut ss = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
            while i < n {
                let v = *xp.add(i) as f64;
                ss += v * v;
                i += 1;
            }
            let factor = (1.0 / (ss.sqrt() as f32).max(1e-12)) * scale;
            let vf = _mm256_set1_ps(factor);
            let mut j = 0;
            while j + 32 <= n {
                _mm256_storeu_ps(op.add(j), _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(j)), vf), _mm256_loadu_ps(gp.add(j))));
                _mm256_storeu_ps(op.add(j + 8), _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(j + 8)), vf), _mm256_loadu_ps(gp.add(j + 8))));
                _mm256_storeu_ps(op.add(j + 16), _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(j + 16)), vf), _mm256_loadu_ps(gp.add(j + 16))));
                _mm256_storeu_ps(op.add(j + 24), _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(j + 24)), vf), _mm256_loadu_ps(gp.add(j + 24))));
                j += 32;
            }
            while j + 8 <= n {
                _mm256_storeu_ps(op.add(j), _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(j)), vf), _mm256_loadu_ps(gp.add(j))));
                j += 8;
            }
            while j < n {
                *op.add(j) = *xp.add(j) * factor * *gp.add(j);
                j += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn rope_copy_head(src: &[f32], dst: &mut [f32], c: &[f32], s: &[f32]) {
        unsafe {
            let h = c.len();
            let (sp_in, dp, cp, sp) = (src.as_ptr(), dst.as_mut_ptr(), c.as_ptr(), s.as_ptr());
            let mut i = 0;
            while i + 4 <= h {
                // 4 pairs = 8 floats: [a0, b0, a1, b1, a2, b2, a3, b3]
                let xy = _mm256_loadu_ps(sp_in.add(2 * i));
                // Duplicate each cos/sin into adjacent pairs: [c0,c0, c1,c1, c2,c2, c3,c3]
                let c4 = _mm_loadu_ps(cp.add(i));
                let s4 = _mm_loadu_ps(sp.add(i));
                let c_lo = _mm_unpacklo_ps(c4, c4);
                let c_hi = _mm_unpackhi_ps(c4, c4);
                let vc = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(c_lo), c_hi);
                let s_lo = _mm_unpacklo_ps(s4, s4);
                let s_hi = _mm_unpackhi_ps(s4, s4);
                let vs = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(s_lo), s_hi);
                // Swap pairs: [b0, a0, b1, a1, b2, a2, b3, a3]
                let yx = _mm256_permute_ps::<0b10_11_00_01>(xy);
                // addsub: even lanes subtract (a*c - b*s), odd lanes add (b*c + a*s)
                let out = _mm256_addsub_ps(_mm256_mul_ps(xy, vc), _mm256_mul_ps(yx, vs));
                _mm256_storeu_ps(dp.add(2 * i), out);
                i += 4;
            }
            while i < h {
                let a = *sp_in.add(2 * i);
                let b = *sp_in.add(2 * i + 1);
                let ci = *cp.add(i);
                let si = *sp.add(i);
                *dp.add(2 * i) = a * ci - b * si;
                *dp.add(2 * i + 1) = b * ci + a * si;
                i += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// x86_64 AVX-512F + VL implementations (4x unrolled = 64 floats/iter)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f,avx512vl,avx2,fma")]
    #[inline]
    unsafe fn rcp_nr(x: __m512) -> __m512 {
        unsafe {
            let e = _mm512_rcp14_ps(x);
            let two = _mm512_set1_ps(2.0);
            _mm512_mul_ps(e, _mm512_fnmadd_ps(x, e, two))
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx2,fma")]
    #[inline]
    unsafe fn exp2_clamped(y: __m512) -> __m512 {
        unsafe {
            let n = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(y);
            let f = _mm512_sub_ps(y, n);
            let f2 = _mm512_mul_ps(f, f);
            let p01 = _mm512_fmadd_ps(_mm512_set1_ps(E2_C1), f, _mm512_set1_ps(E2_C0));
            let p23 = _mm512_fmadd_ps(_mm512_set1_ps(E2_C3), f, _mm512_set1_ps(E2_C2));
            let p45 = _mm512_fmadd_ps(_mm512_set1_ps(E2_C5), f, _mm512_set1_ps(E2_C4));
            let p = _mm512_fmadd_ps(f2, _mm512_fmadd_ps(f2, p45, p23), p01);
            let ni = _mm512_cvtps_epi32(n);
            let exp_bits = _mm512_slli_epi32::<23>(_mm512_add_epi32(ni, _mm512_set1_epi32(127)));
            _mm512_mul_ps(p, _mm512_castsi512_ps(exp_bits))
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx2,fma")]
    #[inline]
    unsafe fn gelu_vec(x: __m512) -> __m512 {
        unsafe {
            let u = _mm512_mul_ps(x, _mm512_set1_ps(-FRAC_1_SQRT_2));
            let z = _mm512_abs_ps(u);
            let denom = _mm512_fmadd_ps(_mm512_set1_ps(0.5), z, _mm512_set1_ps(1.0));
            let t = rcp_nr(denom);
            let t2 = _mm512_mul_ps(t, t);
            let t4 = _mm512_mul_ps(t2, t2);
            let t8 = _mm512_mul_ps(t4, t4);
            let q0 = _mm512_fmadd_ps(_mm512_set1_ps(NR8), t, _mm512_set1_ps(NR9));
            let q1 = _mm512_fmadd_ps(_mm512_set1_ps(NR6), t, _mm512_set1_ps(NR7));
            let q2 = _mm512_fmadd_ps(_mm512_set1_ps(NR4), t, _mm512_set1_ps(NR5));
            let q3 = _mm512_fmadd_ps(_mm512_set1_ps(NR2), t, _mm512_set1_ps(NR3));
            let q4 = _mm512_fmadd_ps(_mm512_set1_ps(NR0), t, _mm512_set1_ps(NR1));
            let r0 = _mm512_fmadd_ps(t2, q1, q0);
            let r1 = _mm512_fmadd_ps(t2, q3, q2);
            let poly = _mm512_fmadd_ps(t8, q4, _mm512_fmadd_ps(t4, r1, r0));
            let zz = _mm512_mul_ps(z, z);
            let e = _mm512_fmadd_ps(zz, _mm512_set1_ps(-LOG2E), poly);
            let lo = _mm512_set1_ps(-126.0);
            let mask = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(e, lo);
            let ec = _mm512_min_ps(_mm512_max_ps(e, lo), _mm512_setzero_ps());
            let ans = _mm512_maskz_mul_ps(mask, t, exp2_clamped(ec));
            let u_ge_0 = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(u, _mm512_setzero_ps());
            let erfc = _mm512_mask_blend_ps(u_ge_0, _mm512_sub_ps(_mm512_set1_ps(2.0), ans), ans);
            _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5), x), erfc)
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx2,fma")]
    #[inline]
    unsafe fn tanh_vec(x: __m512) -> __m512 {
        unsafe {
            let a = _mm512_abs_ps(x);
            let z = _mm512_mul_ps(x, x);
            let mut p = _mm512_fmadd_ps(_mm512_set1_ps(TH3), z, _mm512_set1_ps(TH2));
            p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(TH1));
            p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(TH0));
            p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(THM));
            let small = _mm512_fmadd_ps(_mm512_mul_ps(p, z), x, x);

            let y = _mm512_min_ps(_mm512_mul_ps(a, _mm512_set1_ps(2.0 * LOG2E)), _mm512_set1_ps(80.0));
            let e = exp2_clamped(y);
            let mag = _mm512_sub_ps(
                _mm512_set1_ps(1.0),
                _mm512_mul_ps(_mm512_set1_ps(2.0), rcp_nr(_mm512_add_ps(e, _mm512_set1_ps(1.0)))),
            );
            let sign_bits = _mm512_and_epi32(_mm512_castps_si512(x), _mm512_set1_epi32(i32::MIN));
            let big = _mm512_castsi512_ps(_mm512_or_epi32(sign_bits, _mm512_castps_si512(mag)));
            let is_small = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(a, _mm512_set1_ps(0.625));
            _mm512_mask_blend_ps(is_small, big, small)
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx2,fma")]
    #[inline]
    unsafe fn sigmoid_vec(x: __m512) -> __m512 {
        unsafe {
            let y = _mm512_min_ps(
                _mm512_max_ps(_mm512_mul_ps(x, _mm512_set1_ps(-LOG2E)), _mm512_set1_ps(-126.0)),
                _mm512_set1_ps(80.0),
            );
            rcp_nr(_mm512_add_ps(_mm512_set1_ps(1.0), exp2_clamped(y)))
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx2,fma")]
    pub unsafe fn softmax_unnorm(row: &mut [f32], scale: f32) -> f32 {
        unsafe {
            let n = row.len();
            let ptr = row.as_mut_ptr();
            let mut m0 = _mm512_set1_ps(f32::NEG_INFINITY);
            let mut m1 = m0;
            let mut m2 = m0;
            let mut m3 = m0;
            let mut i = 0;
            while i + 64 <= n {
                m0 = _mm512_max_ps(m0, _mm512_loadu_ps(ptr.add(i)));
                m1 = _mm512_max_ps(m1, _mm512_loadu_ps(ptr.add(i + 16)));
                m2 = _mm512_max_ps(m2, _mm512_loadu_ps(ptr.add(i + 32)));
                m3 = _mm512_max_ps(m3, _mm512_loadu_ps(ptr.add(i + 48)));
                i += 64;
            }
            while i + 16 <= n {
                m0 = _mm512_max_ps(m0, _mm512_loadu_ps(ptr.add(i)));
                i += 16;
            }
            let m = _mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3));
            let mut mx = _mm512_reduce_max_ps(m);
            while i < n {
                mx = mx.max(*ptr.add(i));
                i += 1;
            }

            let s_val = scale * LOG2E;
            let m_val = mx * s_val;
            let vs = _mm512_set1_ps(s_val);
            let vnm = _mm512_set1_ps(-m_val);
            let vcut = _mm512_set1_ps(SM_CUT_LOG2);
            let mut s0 = _mm512_setzero_ps();
            let mut s1 = s0;
            let mut s2 = s0;
            let mut s3 = s0;

            let mut j = 0;
            while j + 64 <= n {
                let x0 = _mm512_fmadd_ps(_mm512_loadu_ps(ptr.add(j)), vs, vnm);
                let x1 = _mm512_fmadd_ps(_mm512_loadu_ps(ptr.add(j + 16)), vs, vnm);
                let x2 = _mm512_fmadd_ps(_mm512_loadu_ps(ptr.add(j + 32)), vs, vnm);
                let x3 = _mm512_fmadd_ps(_mm512_loadu_ps(ptr.add(j + 48)), vs, vnm);

                let k0 = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(x0, vcut);
                let k1 = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(x1, vcut);
                let k2 = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(x2, vcut);
                let k3 = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(x3, vcut);

                let w0 = _mm512_maskz_mov_ps(k0, exp2_clamped(_mm512_max_ps(x0, vcut)));
                let w1 = _mm512_maskz_mov_ps(k1, exp2_clamped(_mm512_max_ps(x1, vcut)));
                let w2 = _mm512_maskz_mov_ps(k2, exp2_clamped(_mm512_max_ps(x2, vcut)));
                let w3 = _mm512_maskz_mov_ps(k3, exp2_clamped(_mm512_max_ps(x3, vcut)));

                _mm512_storeu_ps(ptr.add(j), w0);
                _mm512_storeu_ps(ptr.add(j + 16), w1);
                _mm512_storeu_ps(ptr.add(j + 32), w2);
                _mm512_storeu_ps(ptr.add(j + 48), w3);

                s0 = _mm512_add_ps(s0, w0);
                s1 = _mm512_add_ps(s1, w1);
                s2 = _mm512_add_ps(s2, w2);
                s3 = _mm512_add_ps(s3, w3);
                j += 64;
            }
            while j + 16 <= n {
                let x0 = _mm512_fmadd_ps(_mm512_loadu_ps(ptr.add(j)), vs, vnm);
                let k0 = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(x0, vcut);
                let w0 = _mm512_maskz_mov_ps(k0, exp2_clamped(_mm512_max_ps(x0, vcut)));
                _mm512_storeu_ps(ptr.add(j), w0);
                s0 = _mm512_add_ps(s0, w0);
                j += 16;
            }
            let sum_v = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
            let mut lanes = [0.0f32; 16];
            _mm512_storeu_ps(lanes.as_mut_ptr(), sum_v);
            let mut sum: f64 = lanes.iter().map(|&v| v as f64).sum();
            while j < n {
                let y = (*ptr.add(j)).mul_add(s_val, -m_val);
                let w = if y < SM_CUT_LOG2 { 0.0 } else { exp2_scalar(y) };
                *ptr.add(j) = w;
                sum += w as f64;
                j += 1;
            }
            (1.0 / sum) as f32
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx2,fma")]
    pub unsafe fn scale_copy(src: &[f32], dst: &mut [f32], s: f32) {
        unsafe {
            let n = src.len();
            let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
            let vs = _mm512_set1_ps(s);
            let mut i = 0;
            while i + 64 <= n {
                _mm512_storeu_ps(dp.add(i), _mm512_mul_ps(_mm512_loadu_ps(sp.add(i)), vs));
                _mm512_storeu_ps(dp.add(i + 16), _mm512_mul_ps(_mm512_loadu_ps(sp.add(i + 16)), vs));
                _mm512_storeu_ps(dp.add(i + 32), _mm512_mul_ps(_mm512_loadu_ps(sp.add(i + 32)), vs));
                _mm512_storeu_ps(dp.add(i + 48), _mm512_mul_ps(_mm512_loadu_ps(sp.add(i + 48)), vs));
                i += 64;
            }
            while i + 16 <= n {
                _mm512_storeu_ps(dp.add(i), _mm512_mul_ps(_mm512_loadu_ps(sp.add(i)), vs));
                i += 16;
            }
            while i < n {
                *dp.add(i) = *sp.add(i) * s;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx2,fma")]
    pub unsafe fn scale_slice(row: &mut [f32], s: f32) {
        unsafe {
            let n = row.len();
            let ptr = row.as_mut_ptr();
            let vs = _mm512_set1_ps(s);
            let mut i = 0;
            while i + 64 <= n {
                _mm512_storeu_ps(ptr.add(i), _mm512_mul_ps(_mm512_loadu_ps(ptr.add(i)), vs));
                _mm512_storeu_ps(ptr.add(i + 16), _mm512_mul_ps(_mm512_loadu_ps(ptr.add(i + 16)), vs));
                _mm512_storeu_ps(ptr.add(i + 32), _mm512_mul_ps(_mm512_loadu_ps(ptr.add(i + 32)), vs));
                _mm512_storeu_ps(ptr.add(i + 48), _mm512_mul_ps(_mm512_loadu_ps(ptr.add(i + 48)), vs));
                i += 64;
            }
            while i + 16 <= n {
                _mm512_storeu_ps(ptr.add(i), _mm512_mul_ps(_mm512_loadu_ps(ptr.add(i)), vs));
                i += 16;
            }
            while i < n {
                *ptr.add(i) *= s;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx2,fma")]
    pub unsafe fn gelu_slice(x: &mut [f32]) {
        unsafe {
            let n = x.len();
            let ptr = x.as_mut_ptr();
            let mut i = 0;
            while i + 64 <= n {
                _mm512_storeu_ps(ptr.add(i), gelu_vec(_mm512_loadu_ps(ptr.add(i))));
                _mm512_storeu_ps(ptr.add(i + 16), gelu_vec(_mm512_loadu_ps(ptr.add(i + 16))));
                _mm512_storeu_ps(ptr.add(i + 32), gelu_vec(_mm512_loadu_ps(ptr.add(i + 32))));
                _mm512_storeu_ps(ptr.add(i + 48), gelu_vec(_mm512_loadu_ps(ptr.add(i + 48))));
                i += 64;
            }
            while i + 16 <= n {
                _mm512_storeu_ps(ptr.add(i), gelu_vec(_mm512_loadu_ps(ptr.add(i))));
                i += 16;
            }
            while i < n {
                *ptr.add(i) = gelu_scalar(*ptr.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx2,fma")]
    pub unsafe fn bias_gelu_row(v: &mut [f32], b: &[f32]) {
        unsafe {
            let n = v.len();
            let (vp, bp) = (v.as_mut_ptr(), b.as_ptr());
            let mut i = 0;
            while i + 64 <= n {
                _mm512_storeu_ps(vp.add(i), gelu_vec(_mm512_add_ps(_mm512_loadu_ps(vp.add(i)), _mm512_loadu_ps(bp.add(i)))));
                _mm512_storeu_ps(vp.add(i + 16), gelu_vec(_mm512_add_ps(_mm512_loadu_ps(vp.add(i + 16)), _mm512_loadu_ps(bp.add(i + 16)))));
                _mm512_storeu_ps(vp.add(i + 32), gelu_vec(_mm512_add_ps(_mm512_loadu_ps(vp.add(i + 32)), _mm512_loadu_ps(bp.add(i + 32)))));
                _mm512_storeu_ps(vp.add(i + 48), gelu_vec(_mm512_add_ps(_mm512_loadu_ps(vp.add(i + 48)), _mm512_loadu_ps(bp.add(i + 48)))));
                i += 64;
            }
            while i + 16 <= n {
                _mm512_storeu_ps(vp.add(i), gelu_vec(_mm512_add_ps(_mm512_loadu_ps(vp.add(i)), _mm512_loadu_ps(bp.add(i)))));
                i += 16;
            }
            while i < n {
                *vp.add(i) = gelu_scalar(*vp.add(i) + *bp.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx2,fma")]
    pub unsafe fn bias_gelu_slice(v: &mut [f32], b: f32) {
        unsafe {
            let n = v.len();
            let vp = v.as_mut_ptr();
            let vb = _mm512_set1_ps(b);
            let mut i = 0;
            while i + 64 <= n {
                _mm512_storeu_ps(vp.add(i), gelu_vec(_mm512_add_ps(_mm512_loadu_ps(vp.add(i)), vb)));
                _mm512_storeu_ps(vp.add(i + 16), gelu_vec(_mm512_add_ps(_mm512_loadu_ps(vp.add(i + 16)), vb)));
                _mm512_storeu_ps(vp.add(i + 32), gelu_vec(_mm512_add_ps(_mm512_loadu_ps(vp.add(i + 32)), vb)));
                _mm512_storeu_ps(vp.add(i + 48), gelu_vec(_mm512_add_ps(_mm512_loadu_ps(vp.add(i + 48)), vb)));
                i += 64;
            }
            while i + 16 <= n {
                _mm512_storeu_ps(vp.add(i), gelu_vec(_mm512_add_ps(_mm512_loadu_ps(vp.add(i)), vb)));
                i += 16;
            }
            while i < n {
                *vp.add(i) = gelu_scalar(*vp.add(i) + b);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx2,fma")]
    pub unsafe fn bias_tanh_row(v: &mut [f32], b: &[f32]) {
        unsafe {
            let n = v.len();
            let (vp, bp) = (v.as_mut_ptr(), b.as_ptr());
            let mut i = 0;
            while i + 64 <= n {
                _mm512_storeu_ps(vp.add(i), tanh_vec(_mm512_add_ps(_mm512_loadu_ps(vp.add(i)), _mm512_loadu_ps(bp.add(i)))));
                _mm512_storeu_ps(vp.add(i + 16), tanh_vec(_mm512_add_ps(_mm512_loadu_ps(vp.add(i + 16)), _mm512_loadu_ps(bp.add(i + 16)))));
                _mm512_storeu_ps(vp.add(i + 32), tanh_vec(_mm512_add_ps(_mm512_loadu_ps(vp.add(i + 32)), _mm512_loadu_ps(bp.add(i + 32)))));
                _mm512_storeu_ps(vp.add(i + 48), tanh_vec(_mm512_add_ps(_mm512_loadu_ps(vp.add(i + 48)), _mm512_loadu_ps(bp.add(i + 48)))));
                i += 64;
            }
            while i + 16 <= n {
                _mm512_storeu_ps(vp.add(i), tanh_vec(_mm512_add_ps(_mm512_loadu_ps(vp.add(i)), _mm512_loadu_ps(bp.add(i)))));
                i += 16;
            }
            while i < n {
                *vp.add(i) = tanh_scalar(*vp.add(i) + *bp.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx2,fma")]
    pub unsafe fn glu_bias_row(o: &mut [f32], a: &[f32], g: &[f32], ba: &[f32], bg: &[f32]) {
        unsafe {
            let n = o.len();
            let (op, ap, gp, bap, bgp) = (o.as_mut_ptr(), a.as_ptr(), g.as_ptr(), ba.as_ptr(), bg.as_ptr());
            let mut i = 0;
            while i + 32 <= n {
                let a0 = _mm512_add_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bap.add(i)));
                let g0 = _mm512_add_ps(_mm512_loadu_ps(gp.add(i)), _mm512_loadu_ps(bgp.add(i)));
                let a1 = _mm512_add_ps(_mm512_loadu_ps(ap.add(i + 16)), _mm512_loadu_ps(bap.add(i + 16)));
                let g1 = _mm512_add_ps(_mm512_loadu_ps(gp.add(i + 16)), _mm512_loadu_ps(bgp.add(i + 16)));
                _mm512_storeu_ps(op.add(i), _mm512_mul_ps(a0, sigmoid_vec(g0)));
                _mm512_storeu_ps(op.add(i + 16), _mm512_mul_ps(a1, sigmoid_vec(g1)));
                i += 32;
            }
            while i + 16 <= n {
                let a0 = _mm512_add_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bap.add(i)));
                let g0 = _mm512_add_ps(_mm512_loadu_ps(gp.add(i)), _mm512_loadu_ps(bgp.add(i)));
                _mm512_storeu_ps(op.add(i), _mm512_mul_ps(a0, sigmoid_vec(g0)));
                i += 16;
            }
            while i < n {
                *op.add(i) = (*ap.add(i) + *bap.add(i)) * sigmoid_scalar(*gp.add(i) + *bgp.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx2,fma")]
    pub unsafe fn rms_norm_row(x: &[f32], o: &mut [f32], scale: f32, gamma: &[f32]) {
        unsafe {
            let n = x.len();
            let (xp, op, gp) = (x.as_ptr(), o.as_mut_ptr(), gamma.as_ptr());
            let mut s0 = _mm512_setzero_pd();
            let mut s1 = s0;
            let mut i = 0;
            while i + 16 <= n {
                let d0 = _mm512_cvtps_pd(_mm256_loadu_ps(xp.add(i)));
                let d1 = _mm512_cvtps_pd(_mm256_loadu_ps(xp.add(i + 8)));
                s0 = _mm512_fmadd_pd(d0, d0, s0);
                s1 = _mm512_fmadd_pd(d1, d1, s1);
                i += 16;
            }
            let sv = _mm512_add_pd(s0, s1);
            let mut lanes = [0.0f64; 8];
            _mm512_storeu_pd(lanes.as_mut_ptr(), sv);
            let mut ss: f64 = lanes.iter().sum();
            while i < n {
                let v = *xp.add(i) as f64;
                ss += v * v;
                i += 1;
            }
            let factor = (1.0 / (ss.sqrt() as f32).max(1e-12)) * scale;
            let vf = _mm512_set1_ps(factor);
            let mut j = 0;
            while j + 64 <= n {
                _mm512_storeu_ps(op.add(j), _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(j)), vf), _mm512_loadu_ps(gp.add(j))));
                _mm512_storeu_ps(op.add(j + 16), _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(j + 16)), vf), _mm512_loadu_ps(gp.add(j + 16))));
                _mm512_storeu_ps(op.add(j + 32), _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(j + 32)), vf), _mm512_loadu_ps(gp.add(j + 32))));
                _mm512_storeu_ps(op.add(j + 48), _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(j + 48)), vf), _mm512_loadu_ps(gp.add(j + 48))));
                j += 64;
            }
            while j + 16 <= n {
                _mm512_storeu_ps(op.add(j), _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(j)), vf), _mm512_loadu_ps(gp.add(j))));
                j += 16;
            }
            while j < n {
                *op.add(j) = *xp.add(j) * factor * *gp.add(j);
                j += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public dispatched entry points
// ---------------------------------------------------------------------------

/// Fused exp(scale * row - max) in place (zeroing below e^-40), returning 1 / sum.
#[inline]
pub fn softmax_unnorm(row: &mut [f32], scale: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { neon::softmax_unnorm(row, scale) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ops::avx512() {
            return unsafe { avx512::softmax_unnorm(row, scale) };
        }
        if crate::ops::avx2_fma() {
            return unsafe { avx2::softmax_unnorm(row, scale) };
        }
    }
    #[allow(unreachable_code)]
    softmax_unnorm_scalar(row, scale)
}

/// Full softmax(scale * row) in place.
#[inline]
pub fn softmax_row(row: &mut [f32], scale: f32) {
    let inv = softmax_unnorm(row, scale);
    scale_slice(row, inv);
}

#[inline]
pub fn scale_copy(src: &[f32], dst: &mut [f32], s: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::scale_copy(src, dst, s) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ops::avx512() {
            unsafe { avx512::scale_copy(src, dst, s) };
            return;
        }
        if crate::ops::avx2_fma() {
            unsafe { avx2::scale_copy(src, dst, s) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for (d, &v) in dst.iter_mut().zip(src) {
        *d = v * s;
    }
}

#[inline]
pub fn scale_slice(row: &mut [f32], s: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::scale_slice(row, s) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ops::avx512() {
            unsafe { avx512::scale_slice(row, s) };
            return;
        }
        if crate::ops::avx2_fma() {
            unsafe { avx2::scale_slice(row, s) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for v in row.iter_mut() {
        *v *= s;
    }
}

#[inline]
pub fn gelu_slice(x: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::gelu_slice(x) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ops::avx512() {
            unsafe { avx512::gelu_slice(x) };
            return;
        }
        if crate::ops::avx2_fma() {
            unsafe { avx2::gelu_slice(x) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for v in x.iter_mut() {
        *v = gelu_scalar(*v);
    }
}

#[inline]
pub fn bias_gelu_row(v: &mut [f32], b: &[f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::bias_gelu_row(v, b) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ops::avx512() {
            unsafe { avx512::bias_gelu_row(v, b) };
            return;
        }
        if crate::ops::avx2_fma() {
            unsafe { avx2::bias_gelu_row(v, b) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for i in 0..v.len() {
        v[i] = gelu_scalar(v[i] + b[i]);
    }
}

#[inline]
pub fn bias_gelu_slice(v: &mut [f32], b: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::bias_gelu_slice(v, b) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ops::avx512() {
            unsafe { avx512::bias_gelu_slice(v, b) };
            return;
        }
        if crate::ops::avx2_fma() {
            unsafe { avx2::bias_gelu_slice(v, b) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for x in v.iter_mut() {
        *x = gelu_scalar(*x + b);
    }
}

#[inline]
pub fn bias_tanh_row(v: &mut [f32], b: &[f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::bias_tanh_row(v, b) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ops::avx512() {
            unsafe { avx512::bias_tanh_row(v, b) };
            return;
        }
        if crate::ops::avx2_fma() {
            unsafe { avx2::bias_tanh_row(v, b) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for i in 0..v.len() {
        v[i] = tanh_scalar(v[i] + b[i]);
    }
}

#[inline]
pub fn glu_bias_row(o: &mut [f32], a: &[f32], g: &[f32], ba: &[f32], bg: &[f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::glu_bias_row(o, a, g, ba, bg) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ops::avx512() {
            unsafe { avx512::glu_bias_row(o, a, g, ba, bg) };
            return;
        }
        if crate::ops::avx2_fma() {
            unsafe { avx2::glu_bias_row(o, a, g, ba, bg) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for i in 0..o.len() {
        o[i] = (a[i] + ba[i]) * sigmoid_scalar(g[i] + bg[i]);
    }
}

#[inline]
pub fn rms_norm_row(x: &[f32], o: &mut [f32], scale: f32, gamma: &[f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::rms_norm_row(x, o, scale, gamma) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ops::avx512() {
            unsafe { avx512::rms_norm_row(x, o, scale, gamma) };
            return;
        }
        if crate::ops::avx2_fma() {
            unsafe { avx2::rms_norm_row(x, o, scale, gamma) };
            return;
        }
    }
    #[allow(unreachable_code)]
    {
        let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
        let factor = (1.0 / (ss.sqrt() as f32).max(1e-12)) * scale;
        for i in 0..x.len() {
            o[i] = x[i] * factor * gamma[i];
        }
    }
}

#[inline]
pub fn rope_row(x: &mut [f32], c: &[f32], s: &[f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::rope_row(x, c, s) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ops::avx2_fma() {
            let dim_head = 2 * c.len();
            for head in x.chunks_exact_mut(dim_head) {
                // Safe in-place: each 8-float block reads and writes the same 8 floats.
                let mut tmp = [0.0f32; 128];
                if dim_head <= tmp.len() {
                    unsafe { avx2::rope_copy_head(head, &mut tmp[..dim_head], c, s) };
                    head.copy_from_slice(&tmp[..dim_head]);
                } else {
                    for ((pr, &ci), &si) in head.chunks_exact_mut(2).zip(c).zip(s) {
                        let (a, b) = (pr[0], pr[1]);
                        pr[0] = a * ci - b * si;
                        pr[1] = b * ci + a * si;
                    }
                }
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    {
        let dim_head = 2 * c.len();
        for head in x.chunks_exact_mut(dim_head) {
            for ((pr, &ci), &si) in head.chunks_exact_mut(2).zip(c).zip(s) {
                let (a, b) = (pr[0], pr[1]);
                pr[0] = a * ci - b * si;
                pr[1] = b * ci + a * si;
            }
        }
    }
}

/// Rotate one head from `src` into `dst` (for fused RoPE + head-contiguous packing).
#[inline]
pub fn rope_copy_head(src: &[f32], dst: &mut [f32], c: &[f32], s: &[f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::rope_copy_head(src, dst, c, s) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ops::avx2_fma() {
            unsafe { avx2::rope_copy_head(src, dst, c, s) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for (((sp, dp), &ci), &si) in src.chunks_exact(2).zip(dst.chunks_exact_mut(2)).zip(c).zip(s) {
        let (a, b) = (sp[0], sp[1]);
        dp[0] = a * ci - b * si;
        dp[1] = b * ci + a * si;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_gelu_matches_f64_erfc() {
        let mut xs: Vec<f32> = (-12000..=12000).map(|i| i as f32 * 0.001).collect();
        let orig = xs.clone();
        gelu_slice(&mut xs);
        let mut worst = 0.0f64;
        for (&x, &y) in orig.iter().zip(&xs) {
            let xd = x as f64;
            let ref_g = 0.5 * xd * libm::erfc(-xd / std::f64::consts::SQRT_2);
            let rel = (y as f64 - ref_g).abs() / ref_g.abs().max(1e-4);
            worst = worst.max(rel);
        }
        assert!(worst < 2.5e-6, "simd gelu worst rel err {worst}");
    }

    #[test]
    fn simd_tanh_matches_f64() {
        let mut xs: Vec<f32> = (-20000..=20000).map(|i| i as f32 * 0.001).collect();
        let b = vec![0.0f32; xs.len()];
        let orig = xs.clone();
        bias_tanh_row(&mut xs, &b);
        let mut worst = 0.0f64;
        for (&x, &y) in orig.iter().zip(&xs) {
            let ref_t = (x as f64).tanh();
            let rel = (y as f64 - ref_t).abs() / ref_t.abs().max(1e-30);
            worst = worst.max(rel);
        }
        assert!(worst < 3e-6, "simd tanh worst rel err {worst}");
    }

    #[test]
    fn simd_softmax_matches_f64() {
        let orig: Vec<f32> = (0..1723).map(|i| ((i * 7919) % 1000) as f32 * 0.8 - 400.0).collect();
        let scale = 0.125f32;
        let mut row = orig.clone();
        let inv = softmax_unnorm(&mut row, scale);
        for v in &mut row {
            *v *= inv;
        }
        let mx = orig.iter().map(|&v| v as f64 * scale as f64).fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = orig.iter().map(|&v| (v as f64 * scale as f64 - mx).exp()).collect();
        let sum: f64 = exps.iter().sum();
        let max_err = row.iter().zip(&exps).map(|(&a, &b)| (a as f64 - b / sum).abs()).fold(0.0f64, f64::max);
        assert!(max_err < 1e-6, "simd softmax max err {max_err}");
    }

    #[test]
    fn simd_rms_and_rope_match_scalar() {
        let x: Vec<f32> = (0..384).map(|i| ((i * 37) % 97) as f32 * 0.03 - 1.4).collect();
        let g: Vec<f32> = (0..384).map(|i| 0.5 + (i % 13) as f32 * 0.1).collect();
        let mut o = vec![0.0f32; 384];
        rms_norm_row(&x, &mut o, (384.0f64).sqrt() as f32, &g);
        let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
        let inv = (1.0 / (ss.sqrt() as f32).max(1e-12)) * (384.0f64).sqrt() as f32;
        let err = x.iter().zip(&g).zip(&o).map(|((&xi, &gi), &oi)| (xi * inv * gi - oi).abs()).fold(0.0f32, f32::max);
        assert!(err < 1e-6, "rms err {err}");

        let c: Vec<f32> = (0..32).map(|i| (i as f32 * 0.13).cos()).collect();
        let s: Vec<f32> = (0..32).map(|i| (i as f32 * 0.13).sin()).collect();
        let mut r = x[..64].to_vec();
        let mut dst = vec![0.0f32; 64];
        rope_copy_head(&r, &mut dst, &c, &s);
        rope_row(&mut r, &c, &s);
        for i in 0..32 {
            let ref0 = x[2 * i] * c[i] - x[2 * i + 1] * s[i];
            let ref1 = x[2 * i + 1] * c[i] + x[2 * i] * s[i];
            assert!((r[2 * i] - ref0).abs() < 1e-6);
            assert!((r[2 * i + 1] - ref1).abs() < 1e-6);
            assert!((dst[2 * i] - ref0).abs() < 1e-6);
            assert!((dst[2 * i + 1] - ref1).abs() < 1e-6);
        }
    }
}
