#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static const char *const kRoformerMSLC = R"MSL(
#include <metal_stdlib>
using namespace metal;

// Convert f32 <-> f16 buffers
kernel void f32_to_f16(
    device const float *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) dst[gid] = half(src[gid]);
}

kernel void f16_to_f32(
    device const half *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) dst[gid] = float(src[gid]);
}

// RMSNorm per row in FP32 accumulation (avoids FP16 overflow on Kim Mel-RoFormer):
// o[r, c] = half(float(x[r, c]) * inv_norm * scale * float(gamma[c]))
// One threadgroup of 128 threads per row (dim <= 512).
kernel void rms_norm_f16(
    device const half *x [[buffer(0)]],
    device half *o [[buffer(1)]],
    device const float *gamma [[buffer(2)]],
    constant uint &dim [[buffer(3)]],
    constant float &scale [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    device const half *xr = x + (ulong)row * dim;
    device half *orow = o + (ulong)row * dim;
    float ss = 0.0f;
    for (uint c = tid; c < dim; c += tg_size) {
        float v = float(xr[c]);
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float partial[8];
    if (simd_lane == 0) partial[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31) / 32;
    float total = 0.0f;
    if (tid == 0) {
        for (uint i = 0; i < n_sg; ++i) total += partial[i];
        float norm = max(sqrt(total), 1e-12f);
        partial[0] = scale / norm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float fac = partial[0];
    for (uint c = tid; c < dim; c += tg_size) {
        orow[c] = half(float(xr[c]) * fac * gamma[c]);
    }
}

// Fused residual add x += o and RMSNorm(x) -> h.
kernel void add_and_rms_norm_f16(
    device half *x [[buffer(0)]],
    device const half *o [[buffer(1)]],
    device half *h [[buffer(2)]],
    device const float *gamma [[buffer(3)]],
    constant uint &dim [[buffer(4)]],
    constant float &scale [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    ulong base = (ulong)row * dim;
    device half *xr = x + base;
    device const half *orow = o + base;
    device half *hrow = h + base;
    float ss = 0.0f;
    for (uint c = tid; c < dim; c += tg_size) {
        float v = float(xr[c]) + float(orow[c]);
        xr[c] = half(v);
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float partial[8];
    if (simd_lane == 0) partial[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31) / 32;
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < n_sg; ++i) total += partial[i];
        float norm = max(sqrt(total), 1e-12f);
        partial[0] = scale / norm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float fac = partial[0];
    for (uint c = tid; c < dim; c += tg_size) {
        hrow[c] = half(float(xr[c]) * fac * gamma[c]);
    }
}

// Residual add with bias: x[r, c] += o[r, c] + b[c], optionally followed by RMSNorm in place.
kernel void residual_bias_f16(
    device half *x [[buffer(0)]],
    device const half *o [[buffer(1)]],
    device const float *b [[buffer(2)]],
    constant uint &dim [[buffer(3)]],
    constant uint &n_rows [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    ulong total = (ulong)n_rows * dim;
    if ((ulong)gid < total) {
        uint c = gid % dim;
        x[gid] = half(float(x[gid]) + float(o[gid]) + b[c]);
    }
}

kernel void residual_bias_and_outnorm_f16(
    device half *x [[buffer(0)]],
    device const half *o [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device const float *gamma [[buffer(3)]],
    constant uint &dim [[buffer(4)]],
    constant float &scale [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    ulong base = (ulong)row * dim;
    device half *xr = x + base;
    device const half *orow = o + base;
    float ss = 0.0f;
    for (uint c = tid; c < dim; c += tg_size) {
        float v = float(xr[c]) + float(orow[c]) + b[c];
        xr[c] = half(v);
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float partial[8];
    if (simd_lane == 0) partial[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31) / 32;
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < n_sg; ++i) total += partial[i];
        float norm = max(sqrt(total), 1e-12f);
        partial[0] = scale / norm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float fac = partial[0];
    for (uint c = tid; c < dim; c += tg_size) {
        xr[c] = half(float(xr[c]) * fac * gamma[c]);
    }
}

// Exact-erf GELU(f + b) in FP32, stored to FP16.
inline float gelu_exact(float x) {
    float u = -x * 0.7071067811865475f;
    float z = abs(u);
    float t = 1.0f / (0.5f * z + 1.0f);
    float p = fma(t, 0.17087277f, -0.82215223f);
    p = fma(t, p, 1.48851587f);
    p = fma(t, p, -1.13520398f);
    p = fma(t, p, 0.27886807f);
    p = fma(t, p, -0.18628806f);
    p = fma(t, p, 0.09678418f);
    p = fma(t, p, 0.37409196f);
    p = fma(t, p, 1.0000237f);
    float poly = fma(t, p, -1.2655122f);
    float e = fma(-z, z, poly);
    float ans = (e < -87.0f) ? 0.0f : t * exp(e);
    float erfc_v = (u >= 0.0f) ? ans : (2.0f - ans);
    return 0.5f * x * erfc_v;
}

kernel void bias_gelu_f16(
    device half *f [[buffer(0)]],
    device const float *b [[buffer(1)]],
    constant uint &hidden [[buffer(2)]],
    constant uint &n_rows [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong total = (ulong)n_rows * hidden;
    if ((ulong)gid < total) {
        uint c = gid % hidden;
        f[gid] = half(gelu_exact(float(f[gid]) + b[c]));
    }
}

// In-place RoPE on Q and K columns of `big` (n, wq), where Q is [0..inner) and K is [inner..2*inner).
// Grid: (n_rows, heads * half_dh)
kernel void rope_qkv_f16(
    device half *big [[buffer(0)]],
    device const float *cos_tab [[buffer(1)]],
    device const float *sin_tab [[buffer(2)]],
    constant uint &seq_len [[buffer(3)]],
    constant uint &wq [[buffer(4)]],
    constant uint &inner [[buffer(5)]],
    constant uint &half_dh [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint r = gid.x;
    uint idx = gid.y; // head * half_dh + pair
    uint pair = idx % half_dh;
    uint p = r % seq_len;
    float c = cos_tab[p * half_dh + pair];
    float s = sin_tab[p * half_dh + pair];
    ulong row_off = (ulong)r * wq;
    // Q
    ulong q_off = row_off + 2 * idx;
    float qa = float(big[q_off]);
    float qb = float(big[q_off + 1]);
    big[q_off]     = half(qa * c - qb * s);
    big[q_off + 1] = half(qb * c + qa * s);
    // K
    ulong k_off = row_off + inner + 2 * idx;
    float ka = float(big[k_off]);
    float kb = float(big[k_off + 1]);
    big[k_off]     = half(ka * c - kb * s);
    big[k_off + 1] = half(kb * c + ka * s);
}

// FlashAttention for dim_head == 64 with fused per-head sigmoid gate and optional local window!
// Layout of `big`: (nseq * seq_len, wq) where wq = 3 * inner + heads, inner = heads * 64.
// Output `ao`: (nseq * seq_len, inner).
// Threadgroup: 128 threads = 32 query rows * 4 threads/row (each thread holds 16 elements of d=64).
// Grid: (ceil(seq_len / 32), heads, nseq)
kernel void flash_attn_dh64_f16(
    device const half *big [[buffer(0)]],
    device const float *b_gates [[buffer(1)]],
    device half *ao [[buffer(2)]],
    constant uint &seq_len [[buffer(3)]],
    constant uint &wq [[buffer(4)]],
    constant uint &inner [[buffer(5)]],
    constant uint &window [[buffer(6)]], // 0 = full attention
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr uint BR = 32;
    constexpr uint BC = 32;
    uint q_block = tg_id.x * BR;
    uint hd = tg_id.y;
    uint seq = tg_id.z;

    uint row_local = tid >> 2;     // 0..31
    uint lane4 = tid & 3;          // 0..3
    uint q_pos = q_block + row_local;
    uint d0 = lane4 * 16;

    ulong seq_base = (ulong)seq * seq_len;
    ulong q_col = hd * 64;
    ulong k_col = inner + hd * 64;
    ulong v_col = 2 * inner + hd * 64;

    // Load Q slice (16 floats) into registers
    float4 q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (q_pos < seq_len) {
        device const half *qp = big + (seq_base + q_pos) * wq + q_col + d0;
        q0 = float4(qp[0],  qp[1],  qp[2],  qp[3]);
        q1 = float4(qp[4],  qp[5],  qp[6],  qp[7]);
        q2 = float4(qp[8],  qp[9],  qp[10], qp[11]);
        q3 = float4(qp[12], qp[13], qp[14], qp[15]);
    }

    float4 o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_i = -1e30f;
    float l_i = 0.0f;
    const float sm_scale = 0.125f; // 1 / sqrt(64)

    uint k_lo = (window > 0 && q_block > window) ? (q_block - window) : 0;
    uint k_hi = (window > 0) ? min(seq_len, q_block + BR + window) : seq_len;

    threadgroup half K_tile[BC][64];
    threadgroup half V_tile[BC][64];

    for (uint k0 = k_lo; k0 < k_hi; k0 += BC) {
        uint tile_len = min(BC, k_hi - k0);
        // Cooperative load: 128 threads load 32 rows * 64 halfs (each thread loads 16 halfs = 4x half4)
        uint load_row = tid >> 2;
        uint load_d = (tid & 3) * 16;
        if (load_row < tile_len) {
            ulong row_off = (seq_base + k0 + load_row) * wq;
            device const half *kp = big + row_off + k_col + load_d;
            device const half *vp = big + row_off + v_col + load_d;
            for (uint c = 0; c < 16; ++c) {
                K_tile[load_row][load_d + c] = kp[c];
                V_tile[load_row][load_d + c] = vp[c];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_pos < seq_len) {
            for (uint j = 0; j < tile_len; ++j) {
                threadgroup const half *kt = &K_tile[j][d0];
                float4 k0v = float4(kt[0],  kt[1],  kt[2],  kt[3]);
                float4 k1v = float4(kt[4],  kt[5],  kt[6],  kt[7]);
                float4 k2v = float4(kt[8],  kt[9],  kt[10], kt[11]);
                float4 k3v = float4(kt[12], kt[13], kt[14], kt[15]);
                float part = dot(q0, k0v) + dot(q1, k1v) + dot(q2, k2v) + dot(q3, k3v);
                part += simd_shuffle_xor(part, 1);
                part += simd_shuffle_xor(part, 2);
                float score = part * sm_scale;

                float m_new = max(m_i, score);
                float alpha = (m_i > -1e29f) ? exp(m_i - m_new) : 0.0f;
                float p = exp(score - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;

                threadgroup const half *vt = &V_tile[j][d0];
                float4 v0v = float4(vt[0],  vt[1],  vt[2],  vt[3]);
                float4 v1v = float4(vt[4],  vt[5],  vt[6],  vt[7]);
                float4 v2v = float4(vt[8],  vt[9],  vt[10], vt[11]);
                float4 v3v = float4(vt[12], vt[13], vt[14], vt[15]);
                o0 = o0 * alpha + p * v0v;
                o1 = o1 * alpha + p * v1v;
                o2 = o2 * alpha + p * v2v;
                o3 = o3 * alpha + p * v3v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_pos < seq_len) {
        float g_raw = float(big[(seq_base + q_pos) * wq + 3 * inner + hd]) + b_gates[hd];
        float gate = 1.0f / (1.0f + exp(-g_raw));
        float scale = gate / max(l_i, 1e-30f);
        o0 *= scale; o1 *= scale; o2 *= scale; o3 *= scale;
        device half *op = ao + (seq_base + q_pos) * inner + q_col + d0;
        op[0]  = half(o0.x); op[1]  = half(o0.y); op[2]  = half(o0.z); op[3]  = half(o0.w);
        op[4]  = half(o1.x); op[5]  = half(o1.y); op[6]  = half(o1.z); op[7]  = half(o1.w);
        op[8]  = half(o2.x); op[9]  = half(o2.y); op[10] = half(o2.z); op[11] = half(o2.w);
        op[12] = half(o3.x); op[13] = half(o3.y); op[14] = half(o3.z); op[15] = half(o3.w);
    }
}

// Transpose (A, B, D) -> (B, A, D) in half. Grid: (D, B, A)
kernel void transpose_abd_f16(
    device const half *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant uint &A [[buffer(2)]],
    constant uint &B [[buffer(3)]],
    constant uint &D [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint b = gid.y;
    uint a = gid.z;
    if (d < D && b < B && a < A) {
        dst[((ulong)b * A + a) * D + d] = src[((ulong)a * B + b) * D + d];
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
    id<MTLBuffer> final_norm; // optional f32 (dim)

    // Scratch buffers (resized on demand for current `frames`)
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

    // Cached MPSMatrixMultiplication kernels for current `N = nb * frames`
    MPSMatrixMultiplication *mm_qkvg;
    MPSMatrixMultiplication *mm_out;
    MPSMatrixMultiplication *mm_w1;
    MPSMatrixMultiplication *mm_w2;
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
        if (dim_head != 64) return NULL;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;
        NSError *err = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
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
        if (!ctx->p_flash_attn || !ctx->p_rms_norm || !ctx->p_bias_gelu) {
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
        uint32_t hidden = ctx->hidden;
        id<MTLDevice> dev = ctx->device;
        b->attn_norm = make_f32_buf(dev, attn_norm, dim);
        b->w_qkvg = make_f16_buf(dev, w_qkvg, (size_t)wq * dim);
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
    uint32_t wq = 3 * inner + ctx->heads;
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

    ctx->mm_qkvg = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:N resultColumns:wq interiorColumns:dim alpha:1.0 beta:0.0];
    ctx->mm_out  = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:N resultColumns:dim interiorColumns:inner alpha:1.0 beta:0.0];
    ctx->mm_w1   = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:N resultColumns:ctx->hidden interiorColumns:dim alpha:1.0 beta:0.0];
    ctx->mm_w2   = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:N resultColumns:dim interiorColumns:ctx->hidden alpha:1.0 beta:0.0];
}

static void encode_block(
    MetalRoformer *ctx, id<MTLCommandBuffer> cb, MetalBlock *blk,
    id<MTLBuffer> buf_x, uint32_t nseq, uint32_t seq_len,
    id<MTLBuffer> buf_cos, id<MTLBuffer> buf_sin, uint32_t window)
{
    uint32_t N = nseq * seq_len;
    uint32_t dim = ctx->dim;
    uint32_t heads = ctx->heads;
    uint32_t inner = heads * ctx->dim_head;
    uint32_t wq = 3 * inner + heads;
    uint32_t hidden = ctx->hidden;
    uint32_t half_dh = ctx->dim_head / 2;
    float scale = sqrtf((float)dim);

    // 1. RMSNorm(x) -> h
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->p_rms_norm];
        [enc setBuffer:buf_x offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_h offset:0 atIndex:1];
        [enc setBuffer:blk->attn_norm offset:0 atIndex:2];
        [enc setBytes:&dim length:sizeof(dim) atIndex:3];
        [enc setBytes:&scale length:sizeof(scale) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }

    // 2. big = h @ W_qkvg^T
    {
        MPSMatrix *mH = [[MPSMatrix alloc] initWithBuffer:ctx->buf_h descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:N columns:dim rowBytes:dim * 2 dataType:MPSDataTypeFloat16]];
        MPSMatrix *mW = [[MPSMatrix alloc] initWithBuffer:blk->w_qkvg descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:wq columns:dim rowBytes:dim * 2 dataType:MPSDataTypeFloat16]];
        MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:ctx->buf_big descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:N columns:wq rowBytes:wq * 2 dataType:MPSDataTypeFloat16]];
        [ctx->mm_qkvg encodeToCommandBuffer:cb leftMatrix:mH rightMatrix:mW resultMatrix:mB];
    }

    // 3. RoPE on Q, K inside `big` + 4. FlashAttention + fused gate -> `ao`
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->p_rope];
        [enc setBuffer:ctx->buf_big offset:0 atIndex:0];
        [enc setBuffer:buf_cos offset:0 atIndex:1];
        [enc setBuffer:buf_sin offset:0 atIndex:2];
        [enc setBytes:&seq_len length:sizeof(seq_len) atIndex:3];
        [enc setBytes:&wq length:sizeof(wq) atIndex:4];
        [enc setBytes:&inner length:sizeof(inner) atIndex:5];
        [enc setBytes:&half_dh length:sizeof(half_dh) atIndex:6];
        uint32_t pairs = heads * half_dh;
        [enc dispatchThreads:MTLSizeMake(N, pairs, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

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
        [enc endEncoding];
    }

    // 5. o = ao @ W_out^T
    {
        MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:ctx->buf_ao descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:N columns:inner rowBytes:inner * 2 dataType:MPSDataTypeFloat16]];
        MPSMatrix *mW = [[MPSMatrix alloc] initWithBuffer:blk->w_out descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:dim columns:inner rowBytes:inner * 2 dataType:MPSDataTypeFloat16]];
        MPSMatrix *mO = [[MPSMatrix alloc] initWithBuffer:ctx->buf_o descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:N columns:dim rowBytes:dim * 2 dataType:MPSDataTypeFloat16]];
        [ctx->mm_out encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mW resultMatrix:mO];
    }

    // 6. Fused x += o and h = RMSNorm(x, ff_norm)
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->p_add_rms_norm];
        [enc setBuffer:buf_x offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_o offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_h offset:0 atIndex:2];
        [enc setBuffer:blk->ff_norm offset:0 atIndex:3];
        [enc setBytes:&dim length:sizeof(dim) atIndex:4];
        [enc setBytes:&scale length:sizeof(scale) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }

    // 7. f = h @ W1^T (reuses buf_big)
    {
        MPSMatrix *mH = [[MPSMatrix alloc] initWithBuffer:ctx->buf_h descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:N columns:dim rowBytes:dim * 2 dataType:MPSDataTypeFloat16]];
        MPSMatrix *mW = [[MPSMatrix alloc] initWithBuffer:blk->w1 descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:hidden columns:dim rowBytes:dim * 2 dataType:MPSDataTypeFloat16]];
        MPSMatrix *mF = [[MPSMatrix alloc] initWithBuffer:ctx->buf_big descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:N columns:hidden rowBytes:hidden * 2 dataType:MPSDataTypeFloat16]];
        [ctx->mm_w1 encodeToCommandBuffer:cb leftMatrix:mH rightMatrix:mW resultMatrix:mF];
    }

    // 8. bias + GELU on f
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->p_bias_gelu];
        [enc setBuffer:ctx->buf_big offset:0 atIndex:0];
        [enc setBuffer:blk->b1 offset:0 atIndex:1];
        [enc setBytes:&hidden length:sizeof(hidden) atIndex:2];
        [enc setBytes:&N length:sizeof(N) atIndex:3];
        uint32_t total = N * hidden;
        [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }

    // 9. o = f @ W2^T
    {
        MPSMatrix *mF = [[MPSMatrix alloc] initWithBuffer:ctx->buf_big descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:N columns:hidden rowBytes:hidden * 2 dataType:MPSDataTypeFloat16]];
        MPSMatrix *mW = [[MPSMatrix alloc] initWithBuffer:blk->w2 descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:dim columns:hidden rowBytes:hidden * 2 dataType:MPSDataTypeFloat16]];
        MPSMatrix *mO = [[MPSMatrix alloc] initWithBuffer:ctx->buf_o descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:N columns:dim rowBytes:dim * 2 dataType:MPSDataTypeFloat16]];
        [ctx->mm_w2 encodeToCommandBuffer:cb leftMatrix:mF rightMatrix:mW resultMatrix:mO];
    }

    // 10. x += o + b2 (+ optional out_norm)
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (ctx->has_out_norm && blk->out_norm) {
            [enc setComputePipelineState:ctx->p_res_bias_norm];
            [enc setBuffer:buf_x offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_o offset:0 atIndex:1];
            [enc setBuffer:blk->b2 offset:0 atIndex:2];
            [enc setBuffer:blk->out_norm offset:0 atIndex:3];
            [enc setBytes:&dim length:sizeof(dim) atIndex:4];
            [enc setBytes:&scale length:sizeof(scale) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:ctx->p_res_bias];
            [enc setBuffer:buf_x offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_o offset:0 atIndex:1];
            [enc setBuffer:blk->b2 offset:0 atIndex:2];
            [enc setBytes:&dim length:sizeof(dim) atIndex:3];
            [enc setBytes:&N length:sizeof(N) atIndex:4];
            uint32_t total = N * dim;
            [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
    }
}

extern "C" void metal_roformer_run_stack(
    void *handle, float *x_io, uint32_t frames,
    const float *cos_t, const float *sin_t,
    const float *cos_f, const float *sin_f,
    uint32_t time_window)
{
    @autoreleasepool {
        MetalRoformer *ctx = (MetalRoformer *)handle;
        ensure_scratch(ctx, frames, cos_t, sin_t, cos_f, sin_f);
        uint32_t nb = ctx->nb;
        uint32_t dim = ctx->dim;
        uint32_t N = nb * frames;
        uint32_t total = N * dim;

        memcpy(ctx->buf_io_f32.contents, x_io, (size_t)total * sizeof(float));

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        // Upload f32 -> f16
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx->p_f32_to_f16];
            [enc setBuffer:ctx->buf_io_f32 offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_x offset:0 atIndex:1];
            [enc setBytes:&total length:sizeof(total) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }

        for (uint32_t i = 0; i < ctx->depth; ++i) {
            // Time transformer on buf_x: (nb, frames, dim)
            encode_block(ctx, cb, &ctx->time_blocks[i], ctx->buf_x, nb, frames, ctx->buf_cos_t, ctx->buf_sin_t, time_window);
            // Transpose (nb, frames, dim) -> (frames, nb, dim) into buf_xt
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx->p_transpose];
                [enc setBuffer:ctx->buf_x offset:0 atIndex:0];
                [enc setBuffer:ctx->buf_xt offset:0 atIndex:1];
                [enc setBytes:&nb length:sizeof(nb) atIndex:2];
                [enc setBytes:&frames length:sizeof(frames) atIndex:3];
                [enc setBytes:&dim length:sizeof(dim) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(dim, frames, nb) threadsPerThreadgroup:MTLSizeMake(16, 8, 2)];
                [enc endEncoding];
            }
            // Freq transformer on buf_xt: (frames, nb, dim)
            encode_block(ctx, cb, &ctx->freq_blocks[i], ctx->buf_xt, frames, nb, ctx->buf_cos_f, ctx->buf_sin_f, 0);
            // Transpose (frames, nb, dim) -> (nb, frames, dim) back into buf_x
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx->p_transpose];
                [enc setBuffer:ctx->buf_xt offset:0 atIndex:0];
                [enc setBuffer:ctx->buf_x offset:0 atIndex:1];
                [enc setBytes:&frames length:sizeof(frames) atIndex:2];
                [enc setBytes:&nb length:sizeof(nb) atIndex:3];
                [enc setBytes:&dim length:sizeof(dim) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(dim, nb, frames) threadsPerThreadgroup:MTLSizeMake(16, 8, 2)];
                [enc endEncoding];
            }
        }

        // Optional final_norm (BS-RoFormer / Mega)
        if (ctx->has_final_norm && ctx->final_norm) {
            float scale = sqrtf((float)dim);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx->p_rms_norm];
            [enc setBuffer:ctx->buf_x offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_h offset:0 atIndex:1];
            [enc setBuffer:ctx->final_norm offset:0 atIndex:2];
            [enc setBytes:&dim length:sizeof(dim) atIndex:3];
            [enc setBytes:&scale length:sizeof(scale) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:ctx->p_f16_to_f32];
            [enc setBuffer:ctx->buf_h offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_io_f32 offset:0 atIndex:1];
            [enc setBytes:&total length:sizeof(total) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        } else {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx->p_f16_to_f32];
            [enc setBuffer:ctx->buf_x offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_io_f32 offset:0 atIndex:1];
            [enc setBytes:&total length:sizeof(total) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }

        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            fprintf(stderr, "metal: command buffer error: %s\n", cb.error.localizedDescription.UTF8String);
        }
        memcpy(x_io, ctx->buf_io_f32.contents, (size_t)total * sizeof(float));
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
