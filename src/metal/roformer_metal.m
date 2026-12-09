#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const kRoformerMSLC = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant float LOG2E = 1.4426950408889634f;

// Vectorized f32 <-> f16 conversions (4 elements per thread)
kernel void f32_to_f16(
    device const float4 *src [[buffer(0)]],
    device half4 *dst [[buffer(1)]],
    constant uint &n4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n4) dst[gid] = half4(src[gid]);
}

kernel void f16_to_f32(
    device const half4 *src [[buffer(0)]],
    device float4 *dst [[buffer(1)]],
    constant uint &n4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n4) dst[gid] = float4(src[gid]);
}

// Vectorized RMSNorm per row in FP32 accumulation (dim is a multiple of 4: 256 or 384).
// One threadgroup of 64 threads per row (2 simdgroups, each thread processes 1-2 float4s).
kernel void rms_norm_f16(
    device const half4 *x [[buffer(0)]],
    device half4 *o [[buffer(1)]],
    device const float4 *gamma [[buffer(2)]],
    constant uint &dim4 [[buffer(3)]],
    constant float &scale [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    ulong base = (ulong)row * dim4;
    device const half4 *xr = x + base;
    device half4 *orow = o + base;
    float ss = 0.0f;
    for (uint c = tid; c < dim4; c += tg_size) {
        float4 v = float4(xr[c]);
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    threadgroup float partial[4];
    if (simd_lane == 0) partial[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint n_sg = (tg_size + 31) >> 5;
        float total = 0.0f;
        for (uint i = 0; i < n_sg; ++i) total += partial[i];
        partial[0] = scale / max(sqrt(total), 1e-12f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float fac = partial[0];
    for (uint c = tid; c < dim4; c += tg_size) {
        orow[c] = half4(float4(xr[c]) * fac * gamma[c]);
    }
}

// Fused residual add x += o and RMSNorm(x) -> h (vectorized half4).
kernel void add_and_rms_norm_f16(
    device half4 *x [[buffer(0)]],
    device const half4 *o [[buffer(1)]],
    device half4 *h [[buffer(2)]],
    device const float4 *gamma [[buffer(3)]],
    constant uint &dim4 [[buffer(4)]],
    constant float &scale [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    ulong base = (ulong)row * dim4;
    device half4 *xr = x + base;
    device const half4 *orow = o + base;
    device half4 *hrow = h + base;
    float ss = 0.0f;
    for (uint c = tid; c < dim4; c += tg_size) {
        float4 v = float4(xr[c]) + float4(orow[c]);
        xr[c] = half4(v);
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    threadgroup float partial[4];
    if (simd_lane == 0) partial[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint n_sg = (tg_size + 31) >> 5;
        float total = 0.0f;
        for (uint i = 0; i < n_sg; ++i) total += partial[i];
        partial[0] = scale / max(sqrt(total), 1e-12f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float fac = partial[0];
    for (uint c = tid; c < dim4; c += tg_size) {
        hrow[c] = half4(float4(xr[c]) * fac * gamma[c]);
    }
}

// 2D modulo-free vectorized residual add with bias: x[r, c] += o[r, c] + b[c].
// Grid: (dim4, n_rows)
kernel void residual_bias_f16(
    device half4 *x [[buffer(0)]],
    device const half4 *o [[buffer(1)]],
    device const float4 *b [[buffer(2)]],
    constant uint &dim4 [[buffer(3)]],
    constant uint &n_rows [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x < dim4 && gid.y < n_rows) {
        ulong idx = (ulong)gid.y * dim4 + gid.x;
        x[idx] = half4(float4(x[idx]) + float4(o[idx]) + b[gid.x]);
    }
}

kernel void residual_bias_and_outnorm_f16(
    device half4 *x [[buffer(0)]],
    device const half4 *o [[buffer(1)]],
    device const float4 *b [[buffer(2)]],
    device const float4 *gamma [[buffer(3)]],
    constant uint &dim4 [[buffer(4)]],
    constant float &scale [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    ulong base = (ulong)row * dim4;
    device half4 *xr = x + base;
    device const half4 *orow = o + base;
    float ss = 0.0f;
    for (uint c = tid; c < dim4; c += tg_size) {
        float4 v = float4(xr[c]) + float4(orow[c]) + b[c];
        xr[c] = half4(v);
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    threadgroup float partial[4];
    if (simd_lane == 0) partial[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint n_sg = (tg_size + 31) >> 5;
        float total = 0.0f;
        for (uint i = 0; i < n_sg; ++i) total += partial[i];
        partial[0] = scale / max(sqrt(total), 1e-12f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float fac = partial[0];
    for (uint c = tid; c < dim4; c += tg_size) {
        xr[c] = half4(float4(xr[c]) * fac * gamma[c]);
    }
}

// Fast exact-erf GELU using hardware fast::exp2 and base-2 NR coefficients.
inline float gelu_exact(float x) {
    float u = -x * 0.7071067811865475f;
    float z = abs(u);
    float t = 1.0f / fma(0.5f, z, 1.0f);
    float t2 = t * t;
    float t4 = t2 * t2;
    float t8 = t4 * t4;
    float q0 = fma(1.4427292f, t, -1.8257482f);
    float q1 = fma(0.13963005f, t, 0.5397006f);
    float q2 = fma(0.40232158f, t, -0.26875687f);
    float q3 = fma(2.1474745f, t, -1.6377531f);
    float q4 = fma(0.2465173f, t, -1.1861149f);
    float poly = fma(t8, q4, fma(t4, fma(t2, q3, q2), fma(t2, q1, q0)));
    float e = fma(-z * z, LOG2E, poly);
    float ans = (e < -126.0f) ? 0.0f : t * fast::exp2(e);
    float erfc_v = (u >= 0.0f) ? ans : (2.0f - ans);
    return 0.5f * x * erfc_v;
}

// 2D modulo-free vectorized bias + GELU. Grid: (hidden4, n_rows)
kernel void bias_gelu_f16(
    device half4 *f [[buffer(0)]],
    device const float4 *b [[buffer(1)]],
    constant uint &hidden4 [[buffer(2)]],
    constant uint &n_rows [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x < hidden4 && gid.y < n_rows) {
        ulong idx = (ulong)gid.y * hidden4 + gid.x;
        float4 v = float4(f[idx]) + b[gid.x];
        f[idx] = half4(gelu_exact(v.x), gelu_exact(v.y), gelu_exact(v.z), gelu_exact(v.w));
    }
}

// 3D modulo-free in-place RoPE on Q and K columns of `big` (nseq * seq_len, wq).
// Grid: (heads * half_dh, seq_len, nseq)
kernel void rope_qkv_f16(
    device half *big [[buffer(0)]],
    device const float *cos_tab [[buffer(1)]],
    device const float *sin_tab [[buffer(2)]],
    constant uint &seq_len [[buffer(3)]],
    constant uint &wq [[buffer(4)]],
    constant uint &inner [[buffer(5)]],
    constant uint &half_dh [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint idx = gid.x;     // head * half_dh + pair
    uint p = gid.y;       // 0..seq_len-1
    uint seq = gid.z;     // 0..nseq-1
    uint pair = idx & (half_dh - 1); // half_dh == 32 (power of 2)
    float c = cos_tab[p * half_dh + pair];
    float s = sin_tab[p * half_dh + pair];
    ulong row_off = ((ulong)seq * seq_len + p) * wq;

    ulong q_off = row_off + 2 * idx;
    half2 qv = *(device const half2 *)(big + q_off);
    float qa = float(qv.x), qb = float(qv.y);
    *(device half2 *)(big + q_off) = half2(qa * c - qb * s, qb * c + qa * s);

    ulong k_off = row_off + inner + 2 * idx;
    half2 kv = *(device const half2 *)(big + k_off);
    float ka = float(kv.x), kb = float(kv.y);
    *(device half2 *)(big + k_off) = half2(ka * c - kb * s, kb * c + ka * s);
}

// Hardware simdgroup_matrix FlashAttention for dim_head == 64!
// Uses Apple Silicon 8x8 matrix multiply units (simdgroup_half8x8 / simdgroup_float8x8)
// for BOTH QK^T and PV, tile-level online softmax (rescaling O once per 32 keys),
// vectorized half4 threadgroup loads, fused per-head sigmoid gate, and optional local window.
// Threadgroup: 128 threads = 4 simdgroups (each handles 8 query rows -> Br = 32, Bc = 32).
// Grid: (ceil(seq_len / 32), heads, nseq)
kernel void flash_attn_dh64_f16(
    device const half *big [[buffer(0)]],
    device const float *b_gates [[buffer(1)]],
    device half *ao [[buffer(2)]],
    constant uint &seq_len [[buffer(3)]],
    constant uint &wq [[buffer(4)]],
    constant uint &inner [[buffer(5)]],
    constant uint &window [[buffer(6)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    constexpr uint BR = 32;
    constexpr uint BC = 32;
    const uint q_block = tg_id.x * BR;
    const uint hd = tg_id.y;
    const uint seq = tg_id.z;

    const ulong seq_base = (ulong)seq * seq_len;
    const ulong q_col = hd * 64;
    const ulong k_col = inner + hd * 64;
    const ulong v_col = 2 * inner + hd * 64;

    // Threadgroup scratch (14.0 KB total <= 16 KB: allows 2 threadgroups/core on Apple Silicon!)
    constexpr uint K_STRIDE = 64;
    threadgroup half K_tile[BC][K_STRIDE];
    threadgroup half V_tile[BC][K_STRIDE];
    threadgroup float S_tile[BR][BC];
    threadgroup half P_tile[BR][BC];
    threadgroup uint sg_rescale[4];
    // Load Q into K_tile temporarily (before K loop!) to save 4 KB threadgroup memory!
    {
        uint load_row = tid >> 2;        // 0..31
        uint load_d4 = (tid & 3) * 4;    // 0, 4, 8, 12 (each half4 -> 16 halfs)
        uint q_r = q_block + load_row;
        device const half4 *qp = (device const half4 *)(big + (seq_base + min(q_r, seq_len - 1)) * wq + q_col);
        threadgroup half4 *qt = (threadgroup half4 *)(&K_tile[load_row][0]);
        if (q_r < seq_len) {
            qt[load_d4 + 0] = qp[load_d4 + 0];
            qt[load_d4 + 1] = qp[load_d4 + 1];
            qt[load_d4 + 2] = qp[load_d4 + 2];
            qt[load_d4 + 3] = qp[load_d4 + 3];
        } else {
            qt[load_d4 + 0] = half4(0);
            qt[load_d4 + 1] = half4(0);
            qt[load_d4 + 2] = half4(0);
            qt[load_d4 + 3] = half4(0);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each simdgroup loads its 8x64 slice of Q into 8 simdgroup_half8x8 register tiles!
    simdgroup_half8x8 q_mat[8];
    uint sg_row0 = simd_id * 8;
    for (uint d = 0; d < 8; ++d) {
        simdgroup_load(q_mat[d], &K_tile[sg_row0][d * 8], K_STRIDE);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Zero O accumulators (8 simdgroup_float8x8 = 8x64 in FP32!)
    simdgroup_float8x8 o_mat[8];
    for (uint d = 0; d < 8; ++d) {
        o_mat[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    // Per-row softmax state: within each simdgroup (32 threads), 4 threads cooperate on each of 8 rows
    const uint r_local = simd_lane >> 2;  // 0..7 within simdgroup
    const uint l4 = simd_lane & 3;        // 0..3 within row
    const uint r_tg = sg_row0 + r_local;  // 0..31 within threadgroup
    float m_i = -1e30f;
    float l_i = 0.0f;
    const float sm_log2 = 0.125f * LOG2E; // (1 / sqrt(64)) * log2(e)

    const uint k_lo = (window > 0 && q_block > window) ? (q_block - window) : 0;
    const uint k_hi = (window > 0) ? min(seq_len, q_block + BR + window) : seq_len;

    for (uint k0 = k_lo; k0 < k_hi; k0 += BC) {
        const uint tile_len = min(BC, k_hi - k0);
        // Vectorized half4 cooperative load of K_tile and V_tile (32 x 64)
        {
            uint load_row = tid >> 2;
            uint load_d4 = (tid & 3) * 4;
            threadgroup half4 *kt = (threadgroup half4 *)(&K_tile[load_row][0]);
            threadgroup half4 *vt = (threadgroup half4 *)(&V_tile[load_row][0]);
            if (load_row < tile_len) {
                ulong row_off = (seq_base + k0 + load_row) * wq;
                device const half4 *kp = (device const half4 *)(big + row_off + k_col);
                device const half4 *vp = (device const half4 *)(big + row_off + v_col);
                kt[load_d4 + 0] = kp[load_d4 + 0];
                kt[load_d4 + 1] = kp[load_d4 + 1];
                kt[load_d4 + 2] = kp[load_d4 + 2];
                kt[load_d4 + 3] = kp[load_d4 + 3];
                vt[load_d4 + 0] = vp[load_d4 + 0];
                vt[load_d4 + 1] = vp[load_d4 + 1];
                vt[load_d4 + 2] = vp[load_d4 + 2];
                vt[load_d4 + 3] = vp[load_d4 + 3];
            } else {
                kt[load_d4 + 0] = half4(0); kt[load_d4 + 1] = half4(0);
                kt[load_d4 + 2] = half4(0); kt[load_d4 + 3] = half4(0);
                vt[load_d4 + 0] = half4(0); vt[load_d4 + 1] = half4(0);
                vt[load_d4 + 2] = half4(0); vt[load_d4 + 3] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. S = Q (8x64) @ K^T (64x32) using hardware 8x8 matrix multiply units!
        simdgroup_float8x8 s_mat[4];
        for (uint c = 0; c < 4; ++c) {
            s_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint d = 0; d < 8; ++d) {
            for (uint c = 0; c < 4; ++c) {
                simdgroup_half8x8 k_mat;
                simdgroup_load(k_mat, &K_tile[c * 8][d * 8], K_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_mat[c], q_mat[d], k_mat, s_mat[c]);
            }
        }
        for (uint c = 0; c < 4; ++c) {
            simdgroup_store(s_mat[c], &S_tile[sg_row0][c * 8], BC);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Tile-level online softmax: 4 threads per row, each handles 8 of 32 columns!
        uint c0 = l4 * 8;
        float sv[8];
        float loc_max = -1e30f;
        for (uint j = 0; j < 8; ++j) {
            float v = (c0 + j < tile_len) ? (S_tile[r_tg][c0 + j] * sm_log2) : -1e30f;
            sv[j] = v;
            loc_max = max(loc_max, v);
        }
        loc_max = max(loc_max, simd_shuffle_xor(loc_max, 1));
        loc_max = max(loc_max, simd_shuffle_xor(loc_max, 2));

        float m_new = max(m_i, loc_max);
        float alpha = (k0 > k_lo) ? fast::exp2(max(m_i - m_new, -126.0f)) : 0.0f;
        float loc_sum = 0.0f;
        for (uint j = 0; j < 8; ++j) {
            float diff = sv[j] - m_new;
            float p = (c0 + j < tile_len && diff > -58.0f) ? fast::exp2(diff) : 0.0f;
            P_tile[r_tg][c0 + j] = half(p);
            loc_sum += p;
        }
        loc_sum += simd_shuffle_xor(loc_sum, 1);
        loc_sum += simd_shuffle_xor(loc_sum, 2);
        l_i = l_i * alpha + loc_sum;
        m_i = m_new;

        // Rescale O once per 32-key tile, only if any row in the threadgroup updated its max!
        // Reuses S_tile (32x32) in two 32-col halves so threadgroup memory stays <= 14 KB (2x occupancy).
        if (k0 > k_lo) {
            bool my_need = simd_any(alpha != 1.0f);
            if (simd_lane == 0) sg_rescale[simd_id] = my_need ? 1u : 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((sg_rescale[0] | sg_rescale[1] | sg_rescale[2] | sg_rescale[3]) != 0u) {
                threadgroup float4 *orow = (threadgroup float4 *)(&S_tile[r_tg][0]);
                uint d4 = l4 * 2;
                for (uint h = 0; h < 2; ++h) {
                    uint db = h * 4;
                    for (uint d = 0; d < 4; ++d) {
                        simdgroup_store(o_mat[db + d], &S_tile[sg_row0][d * 8], 32);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    orow[d4 + 0] *= alpha;
                    orow[d4 + 1] *= alpha;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint d = 0; d < 4; ++d) {
                        simdgroup_load(o_mat[db + d], &S_tile[sg_row0][d * 8], 32);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. O += P (8x32) @ V (32x64) using hardware 8x8 matrix multiply units!
        for (uint c = 0; c < 4; ++c) {
            simdgroup_half8x8 p_mat;
            simdgroup_load(p_mat, &P_tile[sg_row0][c * 8], BC);
            for (uint d = 0; d < 8; ++d) {
                simdgroup_half8x8 v_mat;
                simdgroup_load(v_mat, &V_tile[c * 8][d * 8], K_STRIDE);
                simdgroup_multiply_accumulate(o_mat[d], p_mat, v_mat, o_mat[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store O through S_tile in two 32-col halves, apply fused (1/l_i) * sigmoid(gate + b_gate), write half4 to ao!
    uint q_pos = q_block + r_tg;
    float scale = 0.0f;
    if (q_pos < seq_len) {
        float g_raw = float(big[(seq_base + q_pos) * wq + 3 * inner + hd]) + b_gates[hd];
        float gate = 1.0f / (1.0f + fast::exp2(-g_raw * LOG2E));
        scale = gate / max(l_i, 1e-30f);
    }
    threadgroup const float4 *osrc = (threadgroup const float4 *)(&S_tile[r_tg][0]);
    device half4 *odst = (device half4 *)(ao + (seq_base + min(q_pos, seq_len - 1)) * inner + q_col);
    uint d4 = l4 * 2;
    for (uint h = 0; h < 2; ++h) {
        uint db = h * 4;
        for (uint d = 0; d < 4; ++d) {
            simdgroup_store(o_mat[db + d], &S_tile[sg_row0][d * 8], 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q_pos < seq_len) {
            odst[h * 8 + d4 + 0] = half4(osrc[d4 + 0] * scale);
            odst[h * 8 + d4 + 1] = half4(osrc[d4 + 1] * scale);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Vectorized transpose (A, B, D) -> (B, A, D) in half4. Grid: (D/4, B, A)
kernel void transpose_abd_f16(
    device const half4 *src [[buffer(0)]],
    device half4 *dst [[buffer(1)]],
    constant uint &A [[buffer(2)]],
    constant uint &B [[buffer(3)]],
    constant uint &D4 [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint b = gid.y;
    uint a = gid.z;
    if (d < D4 && b < B && a < A) {
        dst[((ulong)b * A + a) * D4 + d] = src[((ulong)a * B + b) * D4 + d];
    }
}

// High-throughput 64x64x32 hardware simdgroup_matrix FP16 GEMM: C (M, N) = A (M, K) @ B (N, K)^T
// K must be a multiple of 32 (all RoFormer layers: 256, 384, 512, 1024, 1536), N multiple of 4.
// mode 0: C = acc
// mode 1: C = GELU(acc + bias)           (fused W1 + b1 + GELU)
// mode 2: C += acc + bias                (fused W2 + residual add + b2)
// Threadgroup: 128 threads = 4 simdgroups (2x2 grid of 32x32 tiles), 12 KB threadgroup RAM (2x occupancy).
// Grid: (ceil(N / 64), ceil(M / 64), 1)
kernel void gemm_f16_nt(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device half *C [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    constant uint &M [[buffer(4)]],
    constant uint &N [[buffer(5)]],
    constant uint &K [[buffer(6)]],
    constant uint &mode [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint n0 = tg_id.x * 64;
    const uint m0 = tg_id.y * 64;

    constexpr uint S_STRIDE = 32;
    threadgroup half As[64][S_STRIDE];
    threadgroup half Bs[64][S_STRIDE];
    threadgroup float Cs[4][8][32];

    const uint sg_m = (simd_id >> 1) * 32;
    const uint sg_n = (simd_id & 1) * 32;

    simdgroup_float8x8 acc[4][4];
    for (uint im = 0; im < 4; ++im) {
        for (uint in = 0; in < 4; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint lr = tid >> 1;          // 0..63
    const uint lc4 = (tid & 1) * 4;    // 0 or 4 (half4 units -> 16 halfs per thread)
    const uint a_row = m0 + lr;
    const uint b_row = n0 + lr;
    const bool a_ok = a_row < M;
    const bool b_ok = b_row < N;
    const ulong a_base = (ulong)min(a_row, M - 1) * K;
    const ulong b_base = (ulong)min(b_row, N - 1) * K;

    for (uint k0 = 0; k0 < K; k0 += 32) {
        threadgroup half4 *at = (threadgroup half4 *)(&As[lr][0]);
        threadgroup half4 *bt = (threadgroup half4 *)(&Bs[lr][0]);
        if (a_ok) {
            device const half4 *ap = (device const half4 *)(A + a_base + k0);
            at[lc4 + 0] = ap[lc4 + 0];
            at[lc4 + 1] = ap[lc4 + 1];
            at[lc4 + 2] = ap[lc4 + 2];
            at[lc4 + 3] = ap[lc4 + 3];
        } else {
            at[lc4 + 0] = half4(0); at[lc4 + 1] = half4(0);
            at[lc4 + 2] = half4(0); at[lc4 + 3] = half4(0);
        }
        if (b_ok) {
            device const half4 *bp = (device const half4 *)(B + b_base + k0);
            bt[lc4 + 0] = bp[lc4 + 0];
            bt[lc4 + 1] = bp[lc4 + 1];
            bt[lc4 + 2] = bp[lc4 + 2];
            bt[lc4 + 3] = bp[lc4 + 3];
        } else {
            bt[lc4 + 0] = half4(0); bt[lc4 + 1] = half4(0);
            bt[lc4 + 2] = half4(0); bt[lc4 + 3] = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 am[4];
            simdgroup_half8x8 bm[4];
            for (uint im = 0; im < 4; ++im) {
                simdgroup_load(am[im], &As[sg_m + im * 8][kk], S_STRIDE);
            }
            for (uint in = 0; in < 4; ++in) {
                simdgroup_load(bm[in], &Bs[sg_n + in * 8][kk], S_STRIDE, ulong2(0, 0), true);
            }
            for (uint im = 0; im < 4; ++im) {
                for (uint in = 0; in < 4; ++in) {
                    simdgroup_multiply_accumulate(acc[im][in], am[im], bm[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: 4 passes of 8x32 per simdgroup through Cs[simd_id], coalesced half4 stores.
    const uint er = simd_lane >> 2;   // 0..7
    const uint ec4 = (simd_lane & 3) * 2; // 0, 2, 4, 6 (half4 units -> 8 elems per lane)
    const uint gc_col = n0 + sg_n + ec4 * 4;
    for (uint im = 0; im < 4; ++im) {
        for (uint in = 0; in < 4; ++in) {
            simdgroup_store(acc[im][in], &Cs[simd_id][0][in * 8], 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gr = m0 + sg_m + im * 8 + er;
        if (gr < M && gc_col < N) {
            threadgroup const float4 *src4 = (threadgroup const float4 *)(&Cs[simd_id][er][0]);
            device half4 *dst4 = (device half4 *)(C + (ulong)gr * N + gc_col);
            float4 v0 = src4[ec4 + 0];
            float4 v1 = src4[ec4 + 1];
            if (mode == 0u) {
                dst4[0] = half4(v0);
                if (gc_col + 4 < N) dst4[1] = half4(v1);
            } else if (mode == 1u) {
                device const float4 *b4 = (device const float4 *)(bias + gc_col);
                float4 x0 = v0 + b4[0];
                dst4[0] = half4(gelu_exact(x0.x), gelu_exact(x0.y), gelu_exact(x0.z), gelu_exact(x0.w));
                if (gc_col + 4 < N) {
                    float4 x1 = v1 + b4[1];
                    dst4[1] = half4(gelu_exact(x1.x), gelu_exact(x1.y), gelu_exact(x1.z), gelu_exact(x1.w));
                }
            } else {
                device const float4 *b4 = (device const float4 *)(bias + gc_col);
                dst4[0] = half4(float4(dst4[0]) + v0 + b4[0]);
                if (gc_col + 4 < N) {
                    dst4[1] = half4(float4(dst4[1]) + v1 + b4[1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
)MSL";

typedef struct {
    id<MTLBuffer> attn_norm; // f32 (dim)
    id<MTLBuffer> w_qkvg;    // f16 (wq, dim)
    id<MTLBuffer> b_gates;   // f32 (heads)
    id<MTLBuffer> w_out;     // f16 (dim, inner)
    id<MTLBuffer> ff_norm;   // f32 (dim)
    id<MTLBuffer> w1;        // f16 (hidden, dim)
    id<MTLBuffer> b1;        // f32 (hidden)
    id<MTLBuffer> w2;        // f16 (dim, hidden)
    id<MTLBuffer> b2;        // f32 (dim)
    id<MTLBuffer> out_norm;  // optional f32 (dim)
} MetalBlock;

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> p_f32_to_f16;
    id<MTLComputePipelineState> p_f16_to_f32;
    id<MTLComputePipelineState> p_rms_norm;
    id<MTLComputePipelineState> p_add_rms_norm;
    id<MTLComputePipelineState> p_res_bias;
    id<MTLComputePipelineState> p_res_bias_norm;
    id<MTLComputePipelineState> p_bias_gelu;
    id<MTLComputePipelineState> p_rope;
    id<MTLComputePipelineState> p_flash_attn;
    id<MTLComputePipelineState> p_transpose;
    id<MTLComputePipelineState> p_gemm;

    uint32_t depth;
    uint32_t dim;
    uint32_t heads;
    uint32_t dim_head;
    uint32_t hidden;
    uint32_t nb;
    uint32_t has_out_norm;
    uint32_t has_final_norm;

    MetalBlock *time_blocks;
    MetalBlock *freq_blocks;
    id<MTLBuffer> final_norm;

    uint32_t cur_frames;
    id<MTLBuffer> buf_io_f32;
    id<MTLBuffer> buf_x;
    id<MTLBuffer> buf_xt;
    id<MTLBuffer> buf_h;
    id<MTLBuffer> buf_big;
    id<MTLBuffer> buf_ao;
    id<MTLBuffer> buf_o;
    id<MTLBuffer> buf_cos_t;
    id<MTLBuffer> buf_sin_t;
    id<MTLBuffer> buf_cos_f;
    id<MTLBuffer> buf_sin_f;
} MetalRoformer;

static id<MTLBuffer> make_f32_buf(id<MTLDevice> dev, const float *data, size_t count) {
    return [dev newBufferWithBytes:data length:count * sizeof(float) options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_f16_buf(id<MTLDevice> dev, const float *data, size_t count) {
    id<MTLBuffer> buf = [dev newBufferWithLength:count * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    __fp16 *dst = (__fp16 *)buf.contents;
    for (size_t i = 0; i < count; ++i) {
        dst[i] = (__fp16)data[i];
    }
    return buf;
}

static id<MTLBuffer> make_f16_buf_padded(id<MTLDevice> dev, const float *data, size_t count, size_t padded_count) {
    id<MTLBuffer> buf = [dev newBufferWithLength:padded_count * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    __fp16 *dst = (__fp16 *)buf.contents;
    for (size_t i = 0; i < count; ++i) {
        dst[i] = (__fp16)data[i];
    }
    for (size_t i = count; i < padded_count; ++i) {
        dst[i] = (__fp16)0.0f;
    }
    return buf;
}

static inline uint32_t align32(uint32_t x) {
    return (x + 31u) & ~31u;
}
static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "metal: missing shader function %s\n", name.UTF8String);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "metal: pipeline %s failed: %s\n", name.UTF8String, err.localizedDescription.UTF8String);
    }
    return pso;
}

extern "C" void *metal_roformer_create(
    uint32_t depth, uint32_t dim, uint32_t heads, uint32_t dim_head,
    uint32_t hidden, uint32_t nb, uint32_t has_out_norm, uint32_t has_final_norm,
    const float *final_norm_ptr)
{
    @autoreleasepool {
        if (dim_head != 64 || (dim % 4) != 0 || (hidden % 4) != 0) return NULL;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;
        NSError *err = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.fastMathEnabled = YES;
        NSString *src = [NSString stringWithUTF8String:kRoformerMSLC];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "metal: shader compile failed: %s\n", err.localizedDescription.UTF8String);
            return NULL;
        }
        MetalRoformer *ctx = (MetalRoformer *)calloc(1, sizeof(MetalRoformer));
        ctx->device = dev;
        ctx->queue = [dev newCommandQueue];
        ctx->p_f32_to_f16 = make_pso(dev, lib, @"f32_to_f16");
        ctx->p_f16_to_f32 = make_pso(dev, lib, @"f16_to_f32");
        ctx->p_rms_norm = make_pso(dev, lib, @"rms_norm_f16");
        ctx->p_add_rms_norm = make_pso(dev, lib, @"add_and_rms_norm_f16");
        ctx->p_res_bias = make_pso(dev, lib, @"residual_bias_f16");
        ctx->p_res_bias_norm = make_pso(dev, lib, @"residual_bias_and_outnorm_f16");
        ctx->p_bias_gelu = make_pso(dev, lib, @"bias_gelu_f16");
        ctx->p_rope = make_pso(dev, lib, @"rope_qkv_f16");
        ctx->p_flash_attn = make_pso(dev, lib, @"flash_attn_dh64_f16");
        ctx->p_transpose = make_pso(dev, lib, @"transpose_abd_f16");
        ctx->p_gemm = make_pso(dev, lib, @"gemm_f16_nt");
        if (!ctx->p_flash_attn || !ctx->p_rms_norm || !ctx->p_bias_gelu || !ctx->p_gemm) {
            free(ctx);
            return NULL;
        }
        ctx->depth = depth;
        ctx->dim = dim;
        ctx->heads = heads;
        ctx->dim_head = dim_head;
        ctx->hidden = hidden;
        ctx->nb = nb;
        ctx->has_out_norm = has_out_norm;
        ctx->has_final_norm = has_final_norm;
        ctx->time_blocks = (MetalBlock *)calloc(depth, sizeof(MetalBlock));
        ctx->freq_blocks = (MetalBlock *)calloc(depth, sizeof(MetalBlock));
        if (has_final_norm && final_norm_ptr) {
            ctx->final_norm = make_f32_buf(dev, final_norm_ptr, dim);
        }
        return (void *)ctx;
    }
}

extern "C" void metal_roformer_set_block(
    void *handle, uint32_t layer, uint32_t is_freq,
    const float *attn_norm, const float *w_qkvg, const float *b_gates,
    const float *w_out, const float *ff_norm, const float *w1, const float *b1,
    const float *w2, const float *b2, const float *out_norm)
{
    @autoreleasepool {
        MetalRoformer *ctx = (MetalRoformer *)handle;
        MetalBlock *b = is_freq ? &ctx->freq_blocks[layer] : &ctx->time_blocks[layer];
        uint32_t dim = ctx->dim;
        uint32_t inner = ctx->heads * ctx->dim_head;
        uint32_t wq = 3 * inner + ctx->heads;
        uint32_t wq_pad = align32(wq);
        uint32_t hidden = ctx->hidden;
        id<MTLDevice> dev = ctx->device;
        b->attn_norm = make_f32_buf(dev, attn_norm, dim);
        b->w_qkvg = make_f16_buf_padded(dev, w_qkvg, (size_t)wq * dim, (size_t)wq_pad * dim);
        b->b_gates = make_f32_buf(dev, b_gates, ctx->heads);
        b->w_out = make_f16_buf(dev, w_out, (size_t)dim * inner);
        b->ff_norm = make_f32_buf(dev, ff_norm, dim);
        b->w1 = make_f16_buf(dev, w1, (size_t)hidden * dim);
        b->b1 = make_f32_buf(dev, b1, hidden);
        b->w2 = make_f16_buf(dev, w2, (size_t)dim * hidden);
        b->b2 = make_f32_buf(dev, b2, dim);
        if (out_norm) {
            b->out_norm = make_f32_buf(dev, out_norm, dim);
        }
    }
}

static void ensure_scratch(
    MetalRoformer *ctx, uint32_t frames,
    const float *cos_t, const float *sin_t,
    const float *cos_f, const float *sin_f)
{
    uint32_t half_dh = ctx->dim_head / 2;
    if (ctx->cur_frames == frames) return;
    ctx->cur_frames = frames;
    uint32_t N = ctx->nb * frames;
    uint32_t dim = ctx->dim;
    uint32_t inner = ctx->heads * ctx->dim_head;
    uint32_t wq = align32(3 * inner + ctx->heads);
    uint32_t big_cols = wq > ctx->hidden ? wq : ctx->hidden;
    id<MTLDevice> dev = ctx->device;

    ctx->buf_io_f32 = [dev newBufferWithLength:(size_t)N * dim * sizeof(float) options:MTLResourceStorageModeShared];
    ctx->buf_x  = [dev newBufferWithLength:(size_t)N * dim * sizeof(uint16_t) options:MTLResourceStorageModePrivate];
    ctx->buf_xt = [dev newBufferWithLength:(size_t)N * dim * sizeof(uint16_t) options:MTLResourceStorageModePrivate];
    ctx->buf_h  = [dev newBufferWithLength:(size_t)N * dim * sizeof(uint16_t) options:MTLResourceStorageModePrivate];
    ctx->buf_big = [dev newBufferWithLength:(size_t)N * big_cols * sizeof(uint16_t) options:MTLResourceStorageModePrivate];
    ctx->buf_ao = [dev newBufferWithLength:(size_t)N * inner * sizeof(uint16_t) options:MTLResourceStorageModePrivate];
    ctx->buf_o  = [dev newBufferWithLength:(size_t)N * dim * sizeof(uint16_t) options:MTLResourceStorageModePrivate];

    ctx->buf_cos_t = make_f32_buf(dev, cos_t, (size_t)frames * half_dh);
    ctx->buf_sin_t = make_f32_buf(dev, sin_t, (size_t)frames * half_dh);
    ctx->buf_cos_f = make_f32_buf(dev, cos_f, (size_t)ctx->nb * half_dh);
    ctx->buf_sin_f = make_f32_buf(dev, sin_f, (size_t)ctx->nb * half_dh);
}

static void dispatch_gemm(
    MetalRoformer *ctx, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> A, id<MTLBuffer> B, id<MTLBuffer> C, id<MTLBuffer> bias,
    uint32_t M, uint32_t N, uint32_t K, uint32_t mode)
{
    [enc setComputePipelineState:ctx->p_gemm];
    [enc setBuffer:A offset:0 atIndex:0];
    [enc setBuffer:B offset:0 atIndex:1];
    [enc setBuffer:C offset:0 atIndex:2];
    [enc setBuffer:(bias ? bias : A) offset:0 atIndex:3];
    [enc setBytes:&M length:sizeof(M) atIndex:4];
    [enc setBytes:&N length:sizeof(N) atIndex:5];
    [enc setBytes:&K length:sizeof(K) atIndex:6];
    [enc setBytes:&mode length:sizeof(mode) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encode_block(
    MetalRoformer *ctx, id<MTLCommandBuffer> cb, MetalBlock *blk,
    id<MTLBuffer> buf_x, uint32_t nseq, uint32_t seq_len,
    id<MTLBuffer> buf_cos, id<MTLBuffer> buf_sin, uint32_t window)
{
    uint32_t N = nseq * seq_len;
    uint32_t dim = ctx->dim;
    uint32_t dim4 = dim >> 2;
    uint32_t heads = ctx->heads;
    uint32_t inner = heads * ctx->dim_head;
    uint32_t wq = align32(3 * inner + heads);
    uint32_t half_dh = ctx->dim_head / 2;
    float scale = sqrtf((float)dim);

    // Entire transformer block in ONE single MTLComputeCommandEncoder (zero MPS handoff overhead!)
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // 1. RMSNorm(x) -> h
    [enc setComputePipelineState:ctx->p_rms_norm];
    [enc setBuffer:buf_x offset:0 atIndex:0];
    [enc setBuffer:ctx->buf_h offset:0 atIndex:1];
    [enc setBuffer:blk->attn_norm offset:0 atIndex:2];
    [enc setBytes:&dim4 length:sizeof(dim4) atIndex:3];
    [enc setBytes:&scale length:sizeof(scale) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // 2. big = h @ W_qkvg^T (custom 64x64 simdgroup_matrix FP16 GEMM)
    dispatch_gemm(ctx, enc, ctx->buf_h, blk->w_qkvg, ctx->buf_big, nil, N, wq, dim, 0);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // 3. RoPE on Q, K
    [enc setComputePipelineState:ctx->p_rope];
    [enc setBuffer:ctx->buf_big offset:0 atIndex:0];
    [enc setBuffer:buf_cos offset:0 atIndex:1];
    [enc setBuffer:buf_sin offset:0 atIndex:2];
    [enc setBytes:&seq_len length:sizeof(seq_len) atIndex:3];
    [enc setBytes:&wq length:sizeof(wq) atIndex:4];
    [enc setBytes:&inner length:sizeof(inner) atIndex:5];
    [enc setBytes:&half_dh length:sizeof(half_dh) atIndex:6];
    uint32_t pairs = heads * half_dh;
    [enc dispatchThreads:MTLSizeMake(pairs, seq_len, nseq) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // 4. simdgroup_matrix FlashAttention + fused gate -> ao
    [enc setComputePipelineState:ctx->p_flash_attn];
    [enc setBuffer:ctx->buf_big offset:0 atIndex:0];
    [enc setBuffer:blk->b_gates offset:0 atIndex:1];
    [enc setBuffer:ctx->buf_ao offset:0 atIndex:2];
    [enc setBytes:&seq_len length:sizeof(seq_len) atIndex:3];
    [enc setBytes:&wq length:sizeof(wq) atIndex:4];
    [enc setBytes:&inner length:sizeof(inner) atIndex:5];
    [enc setBytes:&window length:sizeof(window) atIndex:6];
    uint32_t q_blocks = (seq_len + 31) / 32;
    [enc dispatchThreadgroups:MTLSizeMake(q_blocks, heads, nseq) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // 5. o = ao @ W_out^T
    dispatch_gemm(ctx, enc, ctx->buf_ao, blk->w_out, ctx->buf_o, nil, N, dim, inner, 0);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // 6. Fused x += o and h = RMSNorm(x, ff_norm)
    [enc setComputePipelineState:ctx->p_add_rms_norm];
    [enc setBuffer:buf_x offset:0 atIndex:0];
    [enc setBuffer:ctx->buf_o offset:0 atIndex:1];
    [enc setBuffer:ctx->buf_h offset:0 atIndex:2];
    [enc setBuffer:blk->ff_norm offset:0 atIndex:3];
    [enc setBytes:&dim4 length:sizeof(dim4) atIndex:4];
    [enc setBytes:&scale length:sizeof(scale) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // 7+8. FUSED f = GELU(h @ W1^T + b1) (eliminates bias_gelu kernel + DRAM roundtrip!)
    dispatch_gemm(ctx, enc, ctx->buf_h, blk->w1, ctx->buf_big, blk->b1, N, ctx->hidden, dim, 1);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // 9+10. If no out_norm (Mega): FUSED x += f @ W2^T + b2 (eliminates buf_o write+read!)
    //       If out_norm (Kim): o = f @ W2^T, then fused residual_bias_and_outnorm_f16.
    if (ctx->has_out_norm && blk->out_norm) {
        dispatch_gemm(ctx, enc, ctx->buf_big, blk->w2, ctx->buf_o, nil, N, dim, ctx->hidden, 0);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:ctx->p_res_bias_norm];
        [enc setBuffer:buf_x offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_o offset:0 atIndex:1];
        [enc setBuffer:blk->b2 offset:0 atIndex:2];
        [enc setBuffer:blk->out_norm offset:0 atIndex:3];
        [enc setBytes:&dim4 length:sizeof(dim4) atIndex:4];
        [enc setBytes:&scale length:sizeof(scale) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
        dispatch_gemm(ctx, enc, ctx->buf_big, blk->w2, buf_x, blk->b2, N, dim, ctx->hidden, 2);
    }
    [enc endEncoding];
}

static void profile_layer0(
    MetalRoformer *ctx, uint32_t frames, uint32_t time_window)
{
    uint32_t nb = ctx->nb, dim = ctx->dim, dim4 = dim >> 2, N = nb * frames;
    uint32_t heads = ctx->heads, inner = heads * ctx->dim_head, wq = align32(3 * inner + heads);
    uint32_t hidden4 = ctx->hidden >> 2, half_dh = ctx->dim_head / 2;
    float scale = sqrtf((float)dim);
    auto run_timed = [&](const char *label, void (^work)(id<MTLCommandBuffer>)) -> double {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        work(cb);
        [cb commit];
        [cb waitUntilCompleted];
        double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        fprintf(stderr, "  metal_prof %-24s %7.2f ms\n", label, ms);
        return ms;
    };
    auto prof_block = [&](const char *tag, MetalBlock *blk, id<MTLBuffer> bx, uint32_t nseq, uint32_t seq_len, id<MTLBuffer> bcos, id<MTLBuffer> bsin, uint32_t win) {
        double tot = 0;
        fprintf(stderr, "metal_prof [%s nseq=%u seq_len=%u win=%u]:\n", tag, nseq, seq_len, win);
        tot += run_timed("rms_norm", ^(id<MTLCommandBuffer> cb) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx->p_rms_norm];
            [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:ctx->buf_h offset:0 atIndex:1]; [enc setBuffer:blk->attn_norm offset:0 atIndex:2];
            [enc setBytes:&dim4 length:4 atIndex:3]; [enc setBytes:&scale length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
        });
        tot += run_timed("gemm_qkvg", ^(id<MTLCommandBuffer> cb) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            dispatch_gemm(ctx, enc, ctx->buf_h, blk->w_qkvg, ctx->buf_big, nil, N, wq, dim, 0);
            [enc endEncoding];
        });
        tot += run_timed("rope", ^(id<MTLCommandBuffer> cb) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx->p_rope];
            [enc setBuffer:ctx->buf_big offset:0 atIndex:0]; [enc setBuffer:bcos offset:0 atIndex:1]; [enc setBuffer:bsin offset:0 atIndex:2];
            [enc setBytes:&seq_len length:4 atIndex:3]; [enc setBytes:&wq length:4 atIndex:4]; [enc setBytes:&inner length:4 atIndex:5]; [enc setBytes:&half_dh length:4 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(heads * half_dh, seq_len, nseq) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [enc endEncoding];
        });
        tot += run_timed("flash_attn", ^(id<MTLCommandBuffer> cb) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx->p_flash_attn];
            [enc setBuffer:ctx->buf_big offset:0 atIndex:0]; [enc setBuffer:blk->b_gates offset:0 atIndex:1]; [enc setBuffer:ctx->buf_ao offset:0 atIndex:2];
            [enc setBytes:&seq_len length:4 atIndex:3]; [enc setBytes:&wq length:4 atIndex:4]; [enc setBytes:&inner length:4 atIndex:5]; [enc setBytes:&win length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((seq_len + 31) / 32, heads, nseq) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        });
        tot += run_timed("gemm_out", ^(id<MTLCommandBuffer> cb) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            dispatch_gemm(ctx, enc, ctx->buf_ao, blk->w_out, ctx->buf_o, nil, N, dim, inner, 0);
            [enc endEncoding];
        });
        tot += run_timed("add_rms_norm", ^(id<MTLCommandBuffer> cb) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx->p_add_rms_norm];
            [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:ctx->buf_o offset:0 atIndex:1]; [enc setBuffer:ctx->buf_h offset:0 atIndex:2]; [enc setBuffer:blk->ff_norm offset:0 atIndex:3];
            [enc setBytes:&dim4 length:4 atIndex:4]; [enc setBytes:&scale length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
        });
        tot += run_timed("gemm_w1+gelu", ^(id<MTLCommandBuffer> cb) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            dispatch_gemm(ctx, enc, ctx->buf_h, blk->w1, ctx->buf_big, blk->b1, N, ctx->hidden, dim, 1);
            [enc endEncoding];
        });
        tot += run_timed("gemm_w2+res", ^(id<MTLCommandBuffer> cb) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            dispatch_gemm(ctx, enc, ctx->buf_big, blk->w2, bx, blk->b2, N, dim, ctx->hidden, 2);
            [enc endEncoding];
        });
        fprintf(stderr, "  metal_prof %-24s %7.2f ms\n", "BLOCK TOTAL", tot);
    };
    prof_block("time", &ctx->time_blocks[0], ctx->buf_x, nb, frames, ctx->buf_cos_t, ctx->buf_sin_t, time_window);
    run_timed("transpose b->f", ^(id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->p_transpose];
        [enc setBuffer:ctx->buf_x offset:0 atIndex:0]; [enc setBuffer:ctx->buf_xt offset:0 atIndex:1];
        [enc setBytes:&nb length:4 atIndex:2]; [enc setBytes:&frames length:4 atIndex:3]; [enc setBytes:&dim4 length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(dim4, frames, nb) threadsPerThreadgroup:MTLSizeMake(16, 8, 2)];
        [enc endEncoding];
    });
    prof_block("freq", &ctx->freq_blocks[0], ctx->buf_xt, frames, nb, ctx->buf_cos_f, ctx->buf_sin_f, 0);
}

extern "C" int metal_roformer_run_stack(
    void *handle, float *x_io, uint32_t frames,
    const float *cos_t, const float *sin_t,
    const float *cos_f, const float *sin_f,
    uint32_t time_window)
{
    @autoreleasepool {
        MetalRoformer *ctx = (MetalRoformer *)handle;
        ensure_scratch(ctx, frames, cos_t, sin_t, cos_f, sin_f);
        static int do_prof = -1;
        if (do_prof < 0) do_prof = (getenv("METAL_PROFILE") != NULL) ? 1 : 0;
        if (do_prof == 1) {
            do_prof = 2; // print once
            profile_layer0(ctx, frames, time_window);
        }
        uint32_t nb = ctx->nb;
        uint32_t dim = ctx->dim;
        uint32_t dim4 = dim >> 2;
        uint32_t N = nb * frames;
        uint32_t total4 = N * dim4;

        memcpy(ctx->buf_io_f32.contents, x_io, (size_t)N * dim * sizeof(float));

        // Submit one command buffer per layer onto the serial command queue so each buffer
        // executes in ~0.3-0.6s (preventing macOS GPU hang watchdog timeouts on long runs)
        // while keeping the GPU pipeline saturated with zero bubbles between layers.
        NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:ctx->depth + 1];

        for (uint32_t i = 0; i < ctx->depth; ++i) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (i == 0) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx->p_f32_to_f16];
                [enc setBuffer:ctx->buf_io_f32 offset:0 atIndex:0];
                [enc setBuffer:ctx->buf_x offset:0 atIndex:1];
                [enc setBytes:&total4 length:sizeof(total4) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(total4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
            encode_block(ctx, cb, &ctx->time_blocks[i], ctx->buf_x, nb, frames, ctx->buf_cos_t, ctx->buf_sin_t, time_window);
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx->p_transpose];
                [enc setBuffer:ctx->buf_x offset:0 atIndex:0];
                [enc setBuffer:ctx->buf_xt offset:0 atIndex:1];
                [enc setBytes:&nb length:sizeof(nb) atIndex:2];
                [enc setBytes:&frames length:sizeof(frames) atIndex:3];
                [enc setBytes:&dim4 length:sizeof(dim4) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(dim4, frames, nb) threadsPerThreadgroup:MTLSizeMake(16, 8, 2)];
                [enc endEncoding];
            }
            encode_block(ctx, cb, &ctx->freq_blocks[i], ctx->buf_xt, frames, nb, ctx->buf_cos_f, ctx->buf_sin_f, 0);
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx->p_transpose];
                [enc setBuffer:ctx->buf_xt offset:0 atIndex:0];
                [enc setBuffer:ctx->buf_x offset:0 atIndex:1];
                [enc setBytes:&frames length:sizeof(frames) atIndex:2];
                [enc setBytes:&nb length:sizeof(nb) atIndex:3];
                [enc setBytes:&dim4 length:sizeof(dim4) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(dim4, nb, frames) threadsPerThreadgroup:MTLSizeMake(16, 8, 2)];
                [enc endEncoding];
            }
            if (i + 1 == ctx->depth) {
                if (ctx->has_final_norm && ctx->final_norm) {
                    float scale = sqrtf((float)dim);
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ctx->p_rms_norm];
                    [enc setBuffer:ctx->buf_x offset:0 atIndex:0];
                    [enc setBuffer:ctx->buf_h offset:0 atIndex:1];
                    [enc setBuffer:ctx->final_norm offset:0 atIndex:2];
                    [enc setBytes:&dim4 length:sizeof(dim4) atIndex:3];
                    [enc setBytes:&scale length:sizeof(scale) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:ctx->p_f16_to_f32];
                    [enc setBuffer:ctx->buf_h offset:0 atIndex:0];
                    [enc setBuffer:ctx->buf_io_f32 offset:0 atIndex:1];
                    [enc setBytes:&total4 length:sizeof(total4) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(total4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                } else {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ctx->p_f16_to_f32];
                    [enc setBuffer:ctx->buf_x offset:0 atIndex:0];
                    [enc setBuffer:ctx->buf_io_f32 offset:0 atIndex:1];
                    [enc setBytes:&total4 length:sizeof(total4) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(total4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
            }
            [cb commit];
            [cbs addObject:cb];
        }

        id<MTLCommandBuffer> last = cbs.lastObject;
        [last waitUntilCompleted];
        for (id<MTLCommandBuffer> cb in cbs) {
            if (cb.status != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "metal: command buffer failed (status %lu): %s\n",
                        (unsigned long)cb.status,
                        cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
                return -1;
            }
        }
        const float *outp = (const float *)ctx->buf_io_f32.contents;
        size_t total_elems = (size_t)N * dim;
        for (size_t k = 0; k < total_elems; ++k) {
            if (!isfinite(outp[k])) {
                fprintf(stderr, "metal: non-finite output detected at elem %zu, falling back to CPU\n", k);
                return -1;
            }
        }
        memcpy(x_io, outp, total_elems * sizeof(float));
        return 0;
    }
}

extern "C" void metal_roformer_destroy(void *handle) {
    if (!handle) return;
    @autoreleasepool {
        MetalRoformer *ctx = (MetalRoformer *)handle;
        for (uint32_t i = 0; i < ctx->depth; ++i) {
            ctx->time_blocks[i] = (MetalBlock){0};
            ctx->freq_blocks[i] = (MetalBlock){0};
        }
        free(ctx->time_blocks);
        free(ctx->freq_blocks);
        *ctx = (MetalRoformer){0};
        free(ctx);
    }
}
