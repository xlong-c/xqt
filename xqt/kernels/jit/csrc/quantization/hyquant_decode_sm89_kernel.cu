/*
 * Native SM89 HyQuant Fused Split-K Decode Attention Kernel.
 *
 * Implements ultra-fast hybrid-precision decode attention for Ada Lovelace (SM89):
 * 1. INT4 Split-K Tensor Core (WMMA) Kernel v2: 64 threads / 2 warps per block,
 *    each warp owns a 16-token slice of a 32-token tile and stages its own K/V in
 *    shared memory (no cross-warp barriers in the hot loop).  Q lives in register
 *    fragments.  Shared memory ~19.25 KB -> 2 blocks/SM for latency hiding.
 * 2. BF16 Split-K Tensor Core (WMMA) Kernel v2: same tile pipeline.
 * 3. Reduce Kernel: Fast online softmax reduction across all splits with exact parity.
 *
 * For GQA groups wider than 16 query heads (not expressible in one WMMA M=16 tile)
 * the launcher falls back to the legacy SIMT kernels kept at the bottom of this file.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <mma.h>
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>

using namespace nvcuda;
using namespace cute;

namespace {

constexpr int kWarpSize = 32;

// Fast PTX-based 4-bit signed integer extraction and sign extension
__device__ __forceinline__ void unpack_int4_byte(uint8_t byte_val, float& v_low, float& v_high) {
    int32_t val = static_cast<int32_t>(byte_val);
    int32_t s_low, s_high;
    asm("bfe.s32 %0, %1, 0, 4;" : "=r"(s_low) : "r"(val));
    asm("bfe.s32 %0, %1, 4, 4;" : "=r"(s_high) : "r"(val));
    v_low = static_cast<float>(s_low);
    v_high = static_cast<float>(s_high);
}

// Warp-level all-reduce summation using butterfly shuffle
__device__ __forceinline__ float warp_allreduce_sum(float val) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

// Warp-level all-reduce maximum using butterfly shuffle
__device__ __forceinline__ float warp_allreduce_max(float val) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

/// Asynchronous copy 16 bytes via PTX
__device__ __forceinline__ void asm_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void asm_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}

template <int N>
__device__ __forceinline__ void asm_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ float unpack_low_s4(uint8_t b) {
    int32_t s;
    asm("bfe.s32 %0, %1, 0, 4;" : "=r"(s) : "r"((int32_t)b));
    return static_cast<float>(s);
}

__device__ __forceinline__ float unpack_high_s4(uint8_t b) {
    int32_t s;
    asm("bfe.s32 %0, %1, 4, 4;" : "=r"(s) : "r"((int32_t)b));
    return static_cast<float>(s);
}

__device__ __forceinline__ float unpack_u16_low_byte0(uint16_t w) {
    int32_t s;
    asm("bfe.s32 %0, %1, 0, 4;" : "=r"(s) : "r"((int32_t)w));
    return static_cast<float>(s);
}

__device__ __forceinline__ float unpack_u16_low_byte1(uint16_t w) {
    int32_t s;
    asm("bfe.s32 %0, %1, 8, 4;" : "=r"(s) : "r"((int32_t)w));
    return static_cast<float>(s);
}

__device__ __forceinline__ float unpack_u16_high_byte0(uint16_t w) {
    int32_t s;
    asm("bfe.s32 %0, %1, 4, 4;" : "=r"(s) : "r"((int32_t)w));
    return static_cast<float>(s);
}

__device__ __forceinline__ float unpack_u16_high_byte1(uint16_t w) {
    int32_t s;
    asm("bfe.s32 %0, %1, 12, 4;" : "=r"(s) : "r"((int32_t)w));
    return static_cast<float>(s);
}

struct alignas(16) Tile64Packed {
    uint8_t k[64][64];   // 4096 bytes
    uint8_t v[64][64];   // 4096 bytes
    float k_scale[64];   // 256 bytes
    float v_scale[64];   // 256 bytes
};                       // 8704 bytes

} // namespace

// ============================================================================
// Kernel 1a: INT4 Split-K Tensor-Core Partial Attention (CuTe Tile-64 v3)
// Grid: (num_kv_heads, num_splits_int4), Block: (128, 1, 1) -> 4 warps
// 3-stage async pipeline, zero-smem-staging for unpacked weights, stride-72 P.
// ============================================================================
__global__ void hyquant_splitk_tc_int4_kernel(
    const __nv_bfloat16* __restrict__ Q,         // [num_q_heads, 128]
    const uint8_t* __restrict__ K_packed,        // [num_kv_heads, max_len, 64]
    const uint8_t* __restrict__ V_packed,        // [num_kv_heads, max_len, 64]
    const float* __restrict__ K_scale,           // [num_kv_heads, max_len]
    const float* __restrict__ V_scale,           // [num_kv_heads, max_len]
    float* __restrict__ part_max,                // [num_q_heads, total_splits]
    float* __restrict__ part_sum,                // [num_q_heads, total_splits]
    float* __restrict__ part_acc,                // [num_q_heads, total_splits, 128]
    float sm_scale,
    int N_quant,
    int num_q_heads,
    int num_kv_heads,
    int kv_stride_packed,                        // max_len * 64
    int kv_stride_scale,                         // max_len
    int total_splits,
    int tokens_per_split
) {
    const int kv_head = blockIdx.x;
    const int split_id = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane = tid % 32;

    const int kv_group = num_q_heads / num_kv_heads;
    const int q_head_base = kv_head * kv_group;

    // 3-stage async pipeline: 3 * 8704 = 26112 bytes (~25.5 KB)
    constexpr int STAGES = 3;
    __shared__ Tile64Packed smem_stages[STAGES];

    // sP_mem: 16 query heads x 72 tokens (padded) x 2 bytes = 2304 bytes
    __shared__ __align__(16) __nv_bfloat16 sP_mem[16 * 72];

    // Warp max buffer: 4 warps x 16 query heads = 256 bytes
    __shared__ __align__(16) float s_warp_max[4][16];
    __shared__ __align__(16) float s_final_sum[4][16];

    // Temporary staging buffer for Q fragments during initial load (reused sP_mem)
    __nv_bfloat16* s_q_temp = sP_mem;

    // Thread-local running state
    int r_low = lane / 4;
    int r_high = lane / 4 + 8;

    float running_max_low = -1e30f;
    float running_max_high = -1e30f;
    float running_sum_low = 0.0f;
    float running_sum_high = 0.0f;

    // Set up CuTe MMA
    using MMA = MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>;
    auto tiled_mma = make_tiled_mma(MMA{});
    auto thr_mma = tiled_mma.get_slice(lane);

    // Q lives in register fragments: 8 steps of K=16
    auto sA_ref = make_tensor(make_smem_ptr((__nv_bfloat16*)nullptr), make_layout(Shape<_16, _16>{}, Stride<_128, _1>{}));
    auto tCsA_ref = thr_mma.partition_A(sA_ref);
    decltype(thr_mma.make_fragment_A(tCsA_ref)) q_frags[8];

    // Vectorized 128-bit Q load directly into smem_stages scratch (2 float4 steps, 1 syncthreads)
    float4* s_q_scratch = reinterpret_cast<float4*>(smem_stages);
    const float4* q_gmem = reinterpret_cast<const float4*>(Q + q_head_base * 128);

    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        int idx4 = step * 128 + tid; // 0..255
        int r = idx4 / 16;           // 0..15 (row in Q tile)
        int c4 = idx4 % 16;          // 0..15 (16 float4 = 128 bf16)
        s_q_scratch[idx4] = (r < kv_group) ? q_gmem[r * 16 + c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();

    __nv_bfloat16* s_q_ptr = reinterpret_cast<__nv_bfloat16*>(s_q_scratch);
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        auto sQ_tile = make_tensor(make_smem_ptr(s_q_ptr + ks * 16), make_layout(Shape<_16, _16>{}, Stride<_128, _1>{}));
        auto tCsQ = thr_mma.partition_A(sQ_tile);
        copy(tCsQ, q_frags[ks]);
    }
    __syncthreads(); // Release smem_stages for pipeline

    // Prepare PV accumulator (32 channels per warp)
    auto sOut_ref = make_tensor(make_smem_ptr((float*)nullptr), make_layout(Shape<_16, _8>{}, Stride<_128, _1>{}));
    auto tCsOut_ref = thr_mma.partition_C(sOut_ref);

    Tensor tCrOut0 = thr_mma.make_fragment_C(tCsOut_ref);
    Tensor tCrOut1 = thr_mma.make_fragment_C(tCsOut_ref);
    Tensor tCrOut2 = thr_mma.make_fragment_C(tCsOut_ref);
    Tensor tCrOut3 = thr_mma.make_fragment_C(tCsOut_ref);
    clear(tCrOut0);
    clear(tCrOut1);
    clear(tCrOut2);
    clear(tCrOut3);

    // Global memory pointers
    const int start_token = split_id * tokens_per_split;
    const int end_token = min(start_token + tokens_per_split, N_quant);

    const uint8_t* k_base = K_packed + kv_head * kv_stride_packed;
    const uint8_t* v_base = V_packed + kv_head * kv_stride_packed;
    const float* ks_base = K_scale + kv_head * kv_stride_scale;
    const float* vs_base = V_scale + kv_head * kv_stride_scale;
    auto issue_tile64_load = [&](int stage_idx, int t_start) {
        Tile64Packed* s = &smem_stages[stage_idx];
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int chunk_idx = step * 128 + tid;
            int tok = chunk_idx >> 2;
            int chunk = (chunk_idx & 3) * 16;
            int abs_tok = t_start + tok;
            if (abs_tok < end_token) {
                asm_cp_async_16(&s->k[tok][chunk], k_base + abs_tok * 64 + chunk);
                asm_cp_async_16(&s->v[tok][chunk], v_base + abs_tok * 64 + chunk);
            }
        }
        if (tid < 64) {
            int abs_tok = t_start + tid;
            s->k_scale[tid] = (abs_tok < end_token) ? ks_base[abs_tok] : 0.0f;
            s->v_scale[tid] = (abs_tok < end_token) ? vs_base[abs_tok] : 0.0f;
        }
        asm_cp_async_commit();
    };

    int stage_load_idx = 0;
    int cur_tile_token = start_token;

    // Prime the pipeline with STAGES - 1 loads
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (cur_tile_token < end_token) {
            issue_tile64_load(stage_load_idx, cur_tile_token);
            cur_tile_token += 64;
            stage_load_idx = (stage_load_idx + 1) % STAGES;
        } else {
            asm_cp_async_commit();
        }
    }

    // Fragment registers for K:
    auto sB0_ref = make_tensor(make_smem_ptr((__nv_bfloat16*)nullptr), make_layout(Shape<_8, _16>{}, Stride<_1, _128>{}));
    auto tCsB0_ref = thr_mma.partition_B(sB0_ref);
    auto tCrK0 = thr_mma.make_fragment_B(tCsB0_ref);
    auto tCrK1 = thr_mma.make_fragment_B(tCsB0_ref);

    // Fragments for S accumulator:
    auto sS_ref = make_tensor(make_smem_ptr((float*)nullptr), make_layout(Shape<_16, _8>{}, Stride<_16, _1>{}));
    auto tCsS_ref = thr_mma.partition_C(sS_ref);
    Tensor tCrS0 = thr_mma.make_fragment_C(tCsS_ref);
    Tensor tCrS1 = thr_mma.make_fragment_C(tCsS_ref);

    int stage_compute_idx = 0;
    for (int tile_start = start_token; tile_start < end_token; tile_start += 64) {
        if (cur_tile_token < end_token) {
            issue_tile64_load(stage_load_idx, cur_tile_token);
            cur_tile_token += 64;
            stage_load_idx = (stage_load_idx + 1) % STAGES;
        } else {
            asm_cp_async_commit();
        }

        asm_cp_async_wait<STAGES - 1>();
        __syncthreads(); // Barrier 1: ensure packed data is in smem

        Tile64Packed* s = &smem_stages[stage_compute_idx];
        stage_compute_idx = (stage_compute_idx + 1) % STAGES;

        // 1. QK MMA via DIRECT REGISTER UNPACK (NO SMEM ROUNDTRIP FOR K!)
        clear(tCrS0);
        clear(tCrS1);

        int tok_base = 16 * warp_id;
        int tok0 = tok_base + lane / 4;
        int tok1 = tok_base + 8 + lane / 4;
        int c0 = 2 * (lane % 4);

        float ks0 = (tile_start + tok0 < end_token) ? s->k_scale[tok0] : 0.0f;
        float ks1 = (tile_start + tok1 < end_token) ? s->k_scale[tok1] : 0.0f;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int byte_off = (ks < 4) ? (ks * 16 + c0) : ((ks - 4) * 16 + c0);

            uint16_t w0_0 = *reinterpret_cast<const uint16_t*>(&s->k[tok0][byte_off]);
            uint16_t w0_8 = *reinterpret_cast<const uint16_t*>(&s->k[tok0][byte_off + 8]);

            uint16_t w1_0 = *reinterpret_cast<const uint16_t*>(&s->k[tok1][byte_off]);
            uint16_t w1_8 = *reinterpret_cast<const uint16_t*>(&s->k[tok1][byte_off + 8]);

            if (ks < 4) {
                tCrK0(0) = cutlass::bfloat16_t(unpack_u16_low_byte0(w0_0) * ks0);
                tCrK0(1) = cutlass::bfloat16_t(unpack_u16_low_byte1(w0_0) * ks0);
                tCrK0(2) = cutlass::bfloat16_t(unpack_u16_low_byte0(w0_8) * ks0);
                tCrK0(3) = cutlass::bfloat16_t(unpack_u16_low_byte1(w0_8) * ks0);

                tCrK1(0) = cutlass::bfloat16_t(unpack_u16_low_byte0(w1_0) * ks1);
                tCrK1(1) = cutlass::bfloat16_t(unpack_u16_low_byte1(w1_0) * ks1);
                tCrK1(2) = cutlass::bfloat16_t(unpack_u16_low_byte0(w1_8) * ks1);
                tCrK1(3) = cutlass::bfloat16_t(unpack_u16_low_byte1(w1_8) * ks1);
            } else {
                tCrK0(0) = cutlass::bfloat16_t(unpack_u16_high_byte0(w0_0) * ks0);
                tCrK0(1) = cutlass::bfloat16_t(unpack_u16_high_byte1(w0_0) * ks0);
                tCrK0(2) = cutlass::bfloat16_t(unpack_u16_high_byte0(w0_8) * ks0);
                tCrK0(3) = cutlass::bfloat16_t(unpack_u16_high_byte1(w0_8) * ks0);

                tCrK1(0) = cutlass::bfloat16_t(unpack_u16_high_byte0(w1_0) * ks1);
                tCrK1(1) = cutlass::bfloat16_t(unpack_u16_high_byte1(w1_0) * ks1);
                tCrK1(2) = cutlass::bfloat16_t(unpack_u16_high_byte0(w1_8) * ks1);
                tCrK1(3) = cutlass::bfloat16_t(unpack_u16_high_byte1(w1_8) * ks1);
            }

            gemm(tiled_mma, q_frags[ks], tCrK0, tCrS0);
            gemm(tiled_mma, q_frags[ks], tCrK1, tCrS1);
        }

        // 2. Local Softmax in Warp warp_id
        int t0 = tok_base + 2 * (lane % 4) + 0;
        int t1 = tok_base + 2 * (lane % 4) + 1;
        int t2 = tok_base + 8 + 2 * (lane % 4) + 0;
        int t3 = tok_base + 8 + 2 * (lane % 4) + 1;

        float s_low_0 = (tile_start + t0 < end_token) ? tCrS0(0) * sm_scale : -1e30f;
        float s_low_1 = (tile_start + t1 < end_token) ? tCrS0(1) * sm_scale : -1e30f;
        float s_low_2 = (tile_start + t2 < end_token) ? tCrS1(0) * sm_scale : -1e30f;
        float s_low_3 = (tile_start + t3 < end_token) ? tCrS1(1) * sm_scale : -1e30f;

        float s_high_0 = (tile_start + t0 < end_token) ? tCrS0(2) * sm_scale : -1e30f;
        float s_high_1 = (tile_start + t1 < end_token) ? tCrS0(3) * sm_scale : -1e30f;
        float s_high_2 = (tile_start + t2 < end_token) ? tCrS1(2) * sm_scale : -1e30f;
        float s_high_3 = (tile_start + t3 < end_token) ? tCrS1(3) * sm_scale : -1e30f;

        float my_max_low = fmaxf(fmaxf(s_low_0, s_low_1), fmaxf(s_low_2, s_low_3));
        float my_max_high = fmaxf(fmaxf(s_high_0, s_high_1), fmaxf(s_high_2, s_high_3));

        #pragma unroll
        for (int mask = 2; mask >= 1; mask /= 2) {
            my_max_low = fmaxf(my_max_low, __shfl_xor_sync(0xffffffff, my_max_low, mask));
            my_max_high = fmaxf(my_max_high, __shfl_xor_sync(0xffffffff, my_max_high, mask));
        }

        if (lane % 4 == 0) {
            s_warp_max[warp_id][r_low] = my_max_low;
            s_warp_max[warp_id][r_high] = my_max_high;
        }
        __syncthreads(); // Barrier 2: all warps wrote their max

        // 3. All threads read cross-warp global max in parallel
        float g_tile_max_low = fmaxf(fmaxf(s_warp_max[0][r_low], s_warp_max[1][r_low]), fmaxf(s_warp_max[2][r_low], s_warp_max[3][r_low]));
        float g_tile_max_high = fmaxf(fmaxf(s_warp_max[0][r_high], s_warp_max[1][r_high]), fmaxf(s_warp_max[2][r_high], s_warp_max[3][r_high]));

        float new_max_low = fmaxf(running_max_low, g_tile_max_low);
        float new_max_high = fmaxf(running_max_high, g_tile_max_high);

        float rsc_low = __expf(running_max_low - new_max_low);
        float rsc_high = __expf(running_max_high - new_max_high);

        running_max_low = new_max_low;
        running_max_high = new_max_high;

        // 4. Exponentiate to P and write to sP_mem [16][64]
        float p_low_0 = (tile_start + t0 < end_token) ? __expf(s_low_0 - new_max_low) : 0.0f;
        float p_low_1 = (tile_start + t1 < end_token) ? __expf(s_low_1 - new_max_low) : 0.0f;
        float p_low_2 = (tile_start + t2 < end_token) ? __expf(s_low_2 - new_max_low) : 0.0f;
        float p_low_3 = (tile_start + t3 < end_token) ? __expf(s_low_3 - new_max_low) : 0.0f;

        float p_high_0 = (tile_start + t0 < end_token) ? __expf(s_high_0 - new_max_high) : 0.0f;
        float p_high_1 = (tile_start + t1 < end_token) ? __expf(s_high_1 - new_max_high) : 0.0f;
        float p_high_2 = (tile_start + t2 < end_token) ? __expf(s_high_2 - new_max_high) : 0.0f;
        float p_high_3 = (tile_start + t3 < end_token) ? __expf(s_high_3 - new_max_high) : 0.0f;

        sP_mem[r_low * 72 + t0] = __float2bfloat16(p_low_0);
        sP_mem[r_low * 72 + t1] = __float2bfloat16(p_low_1);
        sP_mem[r_low * 72 + t2] = __float2bfloat16(p_low_2);
        sP_mem[r_low * 72 + t3] = __float2bfloat16(p_low_3);

        sP_mem[r_high * 72 + t0] = __float2bfloat16(p_high_0);
        sP_mem[r_high * 72 + t1] = __float2bfloat16(p_high_1);
        sP_mem[r_high * 72 + t2] = __float2bfloat16(p_high_2);
        sP_mem[r_high * 72 + t3] = __float2bfloat16(p_high_3);

        // Accumulate running sum directly in thread registers
        float my_sum_low = p_low_0 + p_low_1 + p_low_2 + p_low_3;
        float my_sum_high = p_high_0 + p_high_1 + p_high_2 + p_high_3;

        #pragma unroll
        for (int mask = 2; mask >= 1; mask /= 2) {
            my_sum_low += __shfl_xor_sync(0xffffffff, my_sum_low, mask);
            my_sum_high += __shfl_xor_sync(0xffffffff, my_sum_high, mask);
        }

        if (lane % 4 == 0) {
            running_sum_low = running_sum_low * rsc_low + my_sum_low;
            running_sum_high = running_sum_high * rsc_high + my_sum_high;
        }

        // Rescale previous PV accumulators
        tCrOut0(0) *= rsc_low; tCrOut0(1) *= rsc_low; tCrOut0(2) *= rsc_high; tCrOut0(3) *= rsc_high;
        tCrOut1(0) *= rsc_low; tCrOut1(1) *= rsc_low; tCrOut1(2) *= rsc_high; tCrOut1(3) *= rsc_high;
        tCrOut2(0) *= rsc_low; tCrOut2(1) *= rsc_low; tCrOut2(2) *= rsc_high; tCrOut2(3) *= rsc_high;
        tCrOut3(0) *= rsc_low; tCrOut3(1) *= rsc_low; tCrOut3(2) *= rsc_high; tCrOut3(3) *= rsc_high;

        __syncthreads(); // Barrier 3: ensure P is visible to all warps for PV MMA

        // 5. PV MMA via DIRECT REGISTER UNPACK (NO SMEM ROUNDTRIP FOR V!)
        const bool is_high_nibble = (warp_id >= 2);
        const int pv_byte_base = 32 * (warp_id & 1);
        int ch_thread = lane / 4; // 0..7

        auto tCrV = thr_mma.make_fragment_B(tCsB0_ref);

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            auto sP_tile = make_tensor(make_smem_ptr(sP_mem + ks * 16), make_layout(Shape<_16, _16>{}, Stride<_72, _1>{}));
            auto tCsP = thr_mma.partition_A(sP_tile);
            auto tCrP = thr_mma.make_fragment_A(tCsP);
            copy(tCsP, tCrP);

            int vt0 = ks * 16 + 2 * (lane % 4) + 0;
            int vt1 = ks * 16 + 2 * (lane % 4) + 1;
            int vt2 = ks * 16 + 2 * (lane % 4) + 8;
            int vt3 = ks * 16 + 2 * (lane % 4) + 9;

            float vs0 = (tile_start + vt0 < end_token) ? s->v_scale[vt0] : 0.0f;
            float vs1 = (tile_start + vt1 < end_token) ? s->v_scale[vt1] : 0.0f;
            float vs2 = (tile_start + vt2 < end_token) ? s->v_scale[vt2] : 0.0f;
            float vs3 = (tile_start + vt3 < end_token) ? s->v_scale[vt3] : 0.0f;

            #pragma unroll
            for (int sc = 0; sc < 4; ++sc) {
                int byte_idx = pv_byte_base + sc * 8 + ch_thread;

                uint8_t vb0 = s->v[vt0][byte_idx];
                uint8_t vb1 = s->v[vt1][byte_idx];
                uint8_t vb2 = s->v[vt2][byte_idx];
                uint8_t vb3 = s->v[vt3][byte_idx];

                if (!is_high_nibble) {
                    tCrV(0) = cutlass::bfloat16_t(unpack_low_s4(vb0) * vs0);
                    tCrV(1) = cutlass::bfloat16_t(unpack_low_s4(vb1) * vs1);
                    tCrV(2) = cutlass::bfloat16_t(unpack_low_s4(vb2) * vs2);
                    tCrV(3) = cutlass::bfloat16_t(unpack_low_s4(vb3) * vs3);
                } else {
                    tCrV(0) = cutlass::bfloat16_t(unpack_high_s4(vb0) * vs0);
                    tCrV(1) = cutlass::bfloat16_t(unpack_high_s4(vb1) * vs1);
                    tCrV(2) = cutlass::bfloat16_t(unpack_high_s4(vb2) * vs2);
                    tCrV(3) = cutlass::bfloat16_t(unpack_high_s4(vb3) * vs3);
                }

                if (sc == 0) gemm(tiled_mma, tCrP, tCrV, tCrOut0);
                else if (sc == 1) gemm(tiled_mma, tCrP, tCrV, tCrOut1);
                else if (sc == 2) gemm(tiled_mma, tCrP, tCrV, tCrOut2);
                else if (sc == 3) gemm(tiled_mma, tCrP, tCrV, tCrOut3);
            }
        }
    }

    // 6. Final reduction of running_sum across the 4 warps
    if (lane % 4 == 0) {
        s_final_sum[warp_id][r_low] = running_sum_low;
        s_final_sum[warp_id][r_high] = running_sum_high;
    }
    if (warp_id == 0 && (lane % 4 == 0)) {
        s_warp_max[0][r_low] = running_max_low;
        s_warp_max[0][r_high] = running_max_high;
    }
    __syncthreads();

    if (warp_id == 0 && lane < kv_group) {
        int qh = q_head_base + lane;
        part_max[qh * total_splits + split_id] = s_warp_max[0][lane];
        part_sum[qh * total_splits + split_id] = s_final_sum[0][lane] + s_final_sum[1][lane] + s_final_sum[2][lane] + s_final_sum[3][lane];
    }

    // Each warp writes its 32 channels of part_acc:
    int warp_base_ch = 32 * warp_id;
    auto gStride = make_stride(total_splits * 128, _1{});
    auto gOut0 = make_tensor(make_gmem_ptr(part_acc + (q_head_base * total_splits + split_id) * 128 + warp_base_ch + 0), make_layout(Shape<_16, _8>{}, gStride));
    auto gOut1 = make_tensor(make_gmem_ptr(part_acc + (q_head_base * total_splits + split_id) * 128 + warp_base_ch + 8), make_layout(Shape<_16, _8>{}, gStride));
    auto gOut2 = make_tensor(make_gmem_ptr(part_acc + (q_head_base * total_splits + split_id) * 128 + warp_base_ch + 16), make_layout(Shape<_16, _8>{}, gStride));
    auto gOut3 = make_tensor(make_gmem_ptr(part_acc + (q_head_base * total_splits + split_id) * 128 + warp_base_ch + 24), make_layout(Shape<_16, _8>{}, gStride));

    auto tCgOut0 = thr_mma.partition_C(gOut0);
    auto tCgOut1 = thr_mma.partition_C(gOut1);
    auto tCgOut2 = thr_mma.partition_C(gOut2);
    auto tCgOut3 = thr_mma.partition_C(gOut3);

    if (r_low < kv_group) {
        tCgOut0(0) = tCrOut0(0); tCgOut0(1) = tCrOut0(1);
        tCgOut1(0) = tCrOut1(0); tCgOut1(1) = tCrOut1(1);
        tCgOut2(0) = tCrOut2(0); tCgOut2(1) = tCrOut2(1);
        tCgOut3(0) = tCrOut3(0); tCgOut3(1) = tCrOut3(1);
    }
    if (r_high < kv_group) {
        tCgOut0(2) = tCrOut0(2); tCgOut0(3) = tCrOut0(3);
        tCgOut1(2) = tCrOut1(2); tCgOut1(3) = tCrOut1(3);
        tCgOut2(2) = tCrOut2(2); tCgOut2(3) = tCrOut2(3);
        tCgOut3(2) = tCrOut3(2); tCgOut3(3) = tCrOut3(3);
    }
}

// ============================================================================
// Kernel 1b: BF16 Split-K Tensor-Core Partial Attention (CuTe Tile-64)
// Grid: (num_kv_heads, num_splits_bf16), Block: (128, 1, 1) -> 4 warps
// Vectorized 128-bit cp.async loading, zero-bank-conflict smem, CuTe MMA.
// ============================================================================
__global__ void hyquant_splitk_tc_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q,         // [num_q_heads, 128]
    const __nv_bfloat16* __restrict__ K_bf16,    // [num_kv_heads, N_bf16, 128]
    const __nv_bfloat16* __restrict__ V_bf16,    // [num_kv_heads, N_bf16, 128]
    float* __restrict__ part_max,                // [num_q_heads, total_splits]
    float* __restrict__ part_sum,                // [num_q_heads, total_splits]
    float* __restrict__ part_acc,                // [num_q_heads, total_splits, 128]
    float sm_scale,
    int N_bf16,
    int num_q_heads,
    int num_kv_heads,
    int total_splits,
    int split_offset,                            // offset into total_splits
    int tokens_per_split
) {
    const int kv_head = blockIdx.x;
    const int split_local = blockIdx.y;
    const int split_id = split_offset + split_local;
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane = tid % 32;

    const int kv_group = num_q_heads / num_kv_heads;
    const int q_head_base = kv_head * kv_group;

    // Shared memory:
    // Padded row stride = 136 elements (272 bytes) to eliminate bank conflicts
    __shared__ __align__(16) __nv_bfloat16 sK[64 * 136];
    __shared__ __align__(16) __nv_bfloat16 sV[64 * 136];

    // sP_mem: 16 query heads x 72 tokens (stride 72) x 2 bytes = 2304 bytes
    __shared__ __align__(16) __nv_bfloat16 sP_mem[16 * 72];

    // Warp max buffer: 4 warps x 16 query heads
    __shared__ __align__(16) float s_warp_max[4][16];
    __shared__ __align__(16) float s_final_sum[4][16];

    __nv_bfloat16* s_q_temp = sP_mem;

    int r_low = lane / 4;
    int r_high = lane / 4 + 8;

    float running_max_low = -1e30f;
    float running_max_high = -1e30f;
    float running_sum_low = 0.0f;
    float running_sum_high = 0.0f;

    // Set up CuTe MMA
    using MMA = MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>;
    auto tiled_mma = make_tiled_mma(MMA{});
    auto thr_mma = tiled_mma.get_slice(lane);

    // Q lives in register fragments: 8 steps of K=16
    auto sA_ref = make_tensor(make_smem_ptr((__nv_bfloat16*)nullptr), make_layout(Shape<_16, _16>{}, Stride<_128, _1>{}));
    auto tCsA_ref = thr_mma.partition_A(sA_ref);
    decltype(thr_mma.make_fragment_A(tCsA_ref)) q_frags[8];

    // Vectorized 128-bit Q load directly into sK scratch (2 float4 steps, 1 syncthreads)
    float4* s_q_scratch = reinterpret_cast<float4*>(sK);
    const float4* q_gmem = reinterpret_cast<const float4*>(Q + q_head_base * 128);

    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        int idx4 = step * 128 + tid; // 0..255
        int r = idx4 / 16;           // 0..15 (row in Q tile)
        int c4 = idx4 % 16;          // 0..15 (16 float4 = 128 bf16)
        s_q_scratch[idx4] = (r < kv_group) ? q_gmem[r * 16 + c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();

    __nv_bfloat16* s_q_ptr = reinterpret_cast<__nv_bfloat16*>(s_q_scratch);
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        auto sQ_tile = make_tensor(make_smem_ptr(s_q_ptr + ks * 16), make_layout(Shape<_16, _16>{}, Stride<_128, _1>{}));
        auto tCsQ = thr_mma.partition_A(sQ_tile);
        copy(tCsQ, q_frags[ks]);
    }
    __syncthreads(); // Release sK for pipeline

    // Prepare PV accumulator (32 channels per warp)
    auto sOut_ref = make_tensor(make_smem_ptr((float*)nullptr), make_layout(Shape<_16, _8>{}, Stride<_128, _1>{}));
    auto tCsOut_ref = thr_mma.partition_C(sOut_ref);

    Tensor tCrOut0 = thr_mma.make_fragment_C(tCsOut_ref);
    Tensor tCrOut1 = thr_mma.make_fragment_C(tCsOut_ref);
    Tensor tCrOut2 = thr_mma.make_fragment_C(tCsOut_ref);
    Tensor tCrOut3 = thr_mma.make_fragment_C(tCsOut_ref);
    clear(tCrOut0);
    clear(tCrOut1);
    clear(tCrOut2);
    clear(tCrOut3);

    // Global memory pointers
    const int start_token = split_local * tokens_per_split;
    const int end_token = min(start_token + tokens_per_split, N_bf16);

    const __nv_bfloat16* k_base = K_bf16 + kv_head * N_bf16 * 128;
    const __nv_bfloat16* v_base = V_bf16 + kv_head * N_bf16 * 128;

    auto sS_ref = make_tensor(make_smem_ptr((float*)nullptr), make_layout(Shape<_16, _8>{}, Stride<_16, _1>{}));
    auto tCsS_ref = thr_mma.partition_C(sS_ref);
    Tensor tCrS0 = thr_mma.make_fragment_C(tCsS_ref);
    Tensor tCrS1 = thr_mma.make_fragment_C(tCsS_ref);

    for (int tile_start = start_token; tile_start < end_token; tile_start += 64) {
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int chunk_idx = step * 128 + tid;
            int tok = chunk_idx >> 4;           // 0..63
            int c_chunk = (chunk_idx & 15) * 8; // 0, 8, ..., 120 elements (16 bytes)
            int abs_tok = tile_start + tok;

            if (abs_tok < end_token) {
                asm_cp_async_16(&sK[tok * 136 + c_chunk], k_base + abs_tok * 128 + c_chunk);
                asm_cp_async_16(&sV[tok * 136 + c_chunk], v_base + abs_tok * 128 + c_chunk);
            } else {
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    sK[tok * 136 + c_chunk + b] = __float2bfloat16(0.0f);
                    sV[tok * 136 + c_chunk + b] = __float2bfloat16(0.0f);
                }
            }
        }
        asm_cp_async_commit();
        asm_cp_async_wait<0>();
        __syncthreads();

        // 1. QK MMA
        clear(tCrS0);
        clear(tCrS1);

        int tok_base = 16 * warp_id;
        int tok0 = tok_base + 0;
        int tok1 = tok_base + 8;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            auto sK0_tile = make_tensor(make_smem_ptr(&sK[tok0 * 136 + ks * 16]), make_layout(Shape<_8, _16>{}, Stride<_136, _1>{}));
            auto tCsK0 = thr_mma.partition_B(sK0_tile);
            auto tCrK0 = thr_mma.make_fragment_B(tCsK0);
            copy(tCsK0, tCrK0);

            auto sK1_tile = make_tensor(make_smem_ptr(&sK[tok1 * 136 + ks * 16]), make_layout(Shape<_8, _16>{}, Stride<_136, _1>{}));
            auto tCsK1 = thr_mma.partition_B(sK1_tile);
            auto tCrK1 = thr_mma.make_fragment_B(tCsK1);
            copy(tCsK1, tCrK1);

            gemm(tiled_mma, q_frags[ks], tCrK0, tCrS0);
            gemm(tiled_mma, q_frags[ks], tCrK1, tCrS1);
        }

        // 2. Local Softmax in Warp warp_id
        int t0 = tok_base + 2 * (lane % 4) + 0;
        int t1 = tok_base + 2 * (lane % 4) + 1;
        int t2 = tok_base + 8 + 2 * (lane % 4) + 0;
        int t3 = tok_base + 8 + 2 * (lane % 4) + 1;

        float s_low_0 = (tile_start + t0 < end_token) ? tCrS0(0) * sm_scale : -1e30f;
        float s_low_1 = (tile_start + t1 < end_token) ? tCrS0(1) * sm_scale : -1e30f;
        float s_low_2 = (tile_start + t2 < end_token) ? tCrS1(0) * sm_scale : -1e30f;
        float s_low_3 = (tile_start + t3 < end_token) ? tCrS1(1) * sm_scale : -1e30f;

        float s_high_0 = (tile_start + t0 < end_token) ? tCrS0(2) * sm_scale : -1e30f;
        float s_high_1 = (tile_start + t1 < end_token) ? tCrS0(3) * sm_scale : -1e30f;
        float s_high_2 = (tile_start + t2 < end_token) ? tCrS1(2) * sm_scale : -1e30f;
        float s_high_3 = (tile_start + t3 < end_token) ? tCrS1(3) * sm_scale : -1e30f;

        float my_max_low = fmaxf(fmaxf(s_low_0, s_low_1), fmaxf(s_low_2, s_low_3));
        float my_max_high = fmaxf(fmaxf(s_high_0, s_high_1), fmaxf(s_high_2, s_high_3));

        #pragma unroll
        for (int mask = 2; mask >= 1; mask /= 2) {
            my_max_low = fmaxf(my_max_low, __shfl_xor_sync(0xffffffff, my_max_low, mask));
            my_max_high = fmaxf(my_max_high, __shfl_xor_sync(0xffffffff, my_max_high, mask));
        }

        if (lane % 4 == 0) {
            s_warp_max[warp_id][r_low] = my_max_low;
            s_warp_max[warp_id][r_high] = my_max_high;
        }
        __syncthreads(); // Barrier 2

        // 3. Cross-warp global max
        float g_tile_max_low = fmaxf(fmaxf(s_warp_max[0][r_low], s_warp_max[1][r_low]), fmaxf(s_warp_max[2][r_low], s_warp_max[3][r_low]));
        float g_tile_max_high = fmaxf(fmaxf(s_warp_max[0][r_high], s_warp_max[1][r_high]), fmaxf(s_warp_max[2][r_high], s_warp_max[3][r_high]));

        float new_max_low = fmaxf(running_max_low, g_tile_max_low);
        float new_max_high = fmaxf(running_max_high, g_tile_max_high);

        float rsc_low = __expf(running_max_low - new_max_low);
        float rsc_high = __expf(running_max_high - new_max_high);

        running_max_low = new_max_low;
        running_max_high = new_max_high;

        // 4. Exponentiate to P and write to sP_mem [16][72]
        float p_low_0 = (tile_start + t0 < end_token) ? __expf(s_low_0 - new_max_low) : 0.0f;
        float p_low_1 = (tile_start + t1 < end_token) ? __expf(s_low_1 - new_max_low) : 0.0f;
        float p_low_2 = (tile_start + t2 < end_token) ? __expf(s_low_2 - new_max_low) : 0.0f;
        float p_low_3 = (tile_start + t3 < end_token) ? __expf(s_low_3 - new_max_low) : 0.0f;

        float p_high_0 = (tile_start + t0 < end_token) ? __expf(s_high_0 - new_max_high) : 0.0f;
        float p_high_1 = (tile_start + t1 < end_token) ? __expf(s_high_1 - new_max_high) : 0.0f;
        float p_high_2 = (tile_start + t2 < end_token) ? __expf(s_high_2 - new_max_high) : 0.0f;
        float p_high_3 = (tile_start + t3 < end_token) ? __expf(s_high_3 - new_max_high) : 0.0f;

        sP_mem[r_low * 72 + t0] = __float2bfloat16(p_low_0);
        sP_mem[r_low * 72 + t1] = __float2bfloat16(p_low_1);
        sP_mem[r_low * 72 + t2] = __float2bfloat16(p_low_2);
        sP_mem[r_low * 72 + t3] = __float2bfloat16(p_low_3);

        sP_mem[r_high * 72 + t0] = __float2bfloat16(p_high_0);
        sP_mem[r_high * 72 + t1] = __float2bfloat16(p_high_1);
        sP_mem[r_high * 72 + t2] = __float2bfloat16(p_high_2);
        sP_mem[r_high * 72 + t3] = __float2bfloat16(p_high_3);

        float my_sum_low = p_low_0 + p_low_1 + p_low_2 + p_low_3;
        float my_sum_high = p_high_0 + p_high_1 + p_high_2 + p_high_3;

        #pragma unroll
        for (int mask = 2; mask >= 1; mask /= 2) {
            my_sum_low += __shfl_xor_sync(0xffffffff, my_sum_low, mask);
            my_sum_high += __shfl_xor_sync(0xffffffff, my_sum_high, mask);
        }

        if (lane % 4 == 0) {
            running_sum_low = running_sum_low * rsc_low + my_sum_low;
            running_sum_high = running_sum_high * rsc_high + my_sum_high;
        }

        // Rescale previous PV accumulators
        tCrOut0(0) *= rsc_low; tCrOut0(1) *= rsc_low; tCrOut0(2) *= rsc_high; tCrOut0(3) *= rsc_high;
        tCrOut1(0) *= rsc_low; tCrOut1(1) *= rsc_low; tCrOut1(2) *= rsc_high; tCrOut1(3) *= rsc_high;
        tCrOut2(0) *= rsc_low; tCrOut2(1) *= rsc_low; tCrOut2(2) *= rsc_high; tCrOut2(3) *= rsc_high;
        tCrOut3(0) *= rsc_low; tCrOut3(1) *= rsc_low; tCrOut3(2) *= rsc_high; tCrOut3(3) *= rsc_high;

        __syncthreads(); // Barrier 3

        // 5. PV MMA
        int warp_base_ch = 32 * warp_id;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            auto sP_tile = make_tensor(make_smem_ptr(sP_mem + ks * 16), make_layout(Shape<_16, _16>{}, Stride<_72, _1>{}));
            auto tCsP = thr_mma.partition_A(sP_tile);
            auto tCrP = thr_mma.make_fragment_A(tCsP);
            copy(tCsP, tCrP);

            #pragma unroll
            for (int sc = 0; sc < 4; ++sc) {
                int ch_base = warp_base_ch + sc * 8;
                auto sV_tile = make_tensor(make_smem_ptr(&sV[ks * 16 * 136 + ch_base]), make_layout(Shape<_8, _16>{}, Stride<_1, _136>{}));
                auto tCsV = thr_mma.partition_B(sV_tile);
                auto tCrV = thr_mma.make_fragment_B(tCsV);
                copy(tCsV, tCrV);

                if (sc == 0) gemm(tiled_mma, tCrP, tCrV, tCrOut0);
                else if (sc == 1) gemm(tiled_mma, tCrP, tCrV, tCrOut1);
                else if (sc == 2) gemm(tiled_mma, tCrP, tCrV, tCrOut2);
                else if (sc == 3) gemm(tiled_mma, tCrP, tCrV, tCrOut3);
            }
        }
    }

    // 6. Final reduction of running_sum across warps
    if (lane % 4 == 0) {
        s_final_sum[warp_id][r_low] = running_sum_low;
        s_final_sum[warp_id][r_high] = running_sum_high;
    }
    if (warp_id == 0 && (lane % 4 == 0)) {
        s_warp_max[0][r_low] = running_max_low;
        s_warp_max[0][r_high] = running_max_high;
    }
    __syncthreads();

    if (warp_id == 0 && lane < kv_group) {
        int qh = q_head_base + lane;
        part_max[qh * total_splits + split_id] = s_warp_max[0][lane];
        part_sum[qh * total_splits + split_id] = s_final_sum[0][lane] + s_final_sum[1][lane] + s_final_sum[2][lane] + s_final_sum[3][lane];
    }

    // Each warp writes its 32 channels of part_acc:
    int warp_base_ch = 32 * warp_id;
    auto gStride = make_stride(total_splits * 128, _1{});
    auto gOut0 = make_tensor(make_gmem_ptr(part_acc + (q_head_base * total_splits + split_id) * 128 + warp_base_ch + 0), make_layout(Shape<_16, _8>{}, gStride));
    auto gOut1 = make_tensor(make_gmem_ptr(part_acc + (q_head_base * total_splits + split_id) * 128 + warp_base_ch + 8), make_layout(Shape<_16, _8>{}, gStride));
    auto gOut2 = make_tensor(make_gmem_ptr(part_acc + (q_head_base * total_splits + split_id) * 128 + warp_base_ch + 16), make_layout(Shape<_16, _8>{}, gStride));
    auto gOut3 = make_tensor(make_gmem_ptr(part_acc + (q_head_base * total_splits + split_id) * 128 + warp_base_ch + 24), make_layout(Shape<_16, _8>{}, gStride));

    auto tCgOut0 = thr_mma.partition_C(gOut0);
    auto tCgOut1 = thr_mma.partition_C(gOut1);
    auto tCgOut2 = thr_mma.partition_C(gOut2);
    auto tCgOut3 = thr_mma.partition_C(gOut3);

    if (r_low < kv_group) {
        tCgOut0(0) = tCrOut0(0); tCgOut0(1) = tCrOut0(1);
        tCgOut1(0) = tCrOut1(0); tCgOut1(1) = tCrOut1(1);
        tCgOut2(0) = tCrOut2(0); tCgOut2(1) = tCrOut2(1);
        tCgOut3(0) = tCrOut3(0); tCgOut3(1) = tCrOut3(1);
    }
    if (r_high < kv_group) {
        tCgOut0(2) = tCrOut0(2); tCgOut0(3) = tCrOut0(3);
        tCgOut1(2) = tCrOut1(2); tCgOut1(3) = tCrOut1(3);
        tCgOut2(2) = tCrOut2(2); tCgOut2(3) = tCrOut2(3);
        tCgOut3(2) = tCrOut3(2); tCgOut3(3) = tCrOut3(3);
    }
}

// ============================================================================
// Initialize split slots that are not written when one cache segment is empty.
// Reduce treats -inf as an inactive segment; sum/acc must be zero as well.
__global__ void hyquant_init_max_kernel(float* part_max, int total_entries) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_entries) {
        part_max[idx] = -3.402823466e+38F;
    }
}

// Kernel 2: Reduce Kernel across all splits (Vectorized 4-Warp float4)
// Grid: (num_q_heads, 1, 1), Block: (128, 1, 1) -> 4 warps per query head
// 128-bit vectorized float4 loading, parallel split reduction across warps
// ============================================================================
__global__ void hyquant_reduce_kernel(
    const float* __restrict__ part_max,          // [num_q_heads, total_splits]
    const float* __restrict__ part_sum,          // [num_q_heads, total_splits]
    const float* __restrict__ part_acc,          // [num_q_heads, total_splits, 128]
    __nv_bfloat16* __restrict__ Out,             // [num_q_heads, 128]
    int num_q_heads,
    int total_splits
) {
    const int q_head = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane = tid % 32;

    __shared__ float s_global_max;
    __shared__ float s_inv_sum;
    __shared__ float s_warp_max[4];
    __shared__ float s_warp_sum[4];
    __shared__ float4 s_acc_merge[4][32];

    // 1. Find global max in parallel across all 128 threads
    float local_max = -1e30f;
    for (int s = tid; s < total_splits; s += 128) {
        local_max = fmaxf(local_max, part_max[q_head * total_splits + s]);
    }
    local_max = warp_allreduce_max(local_max);
    if (lane == 0) {
        s_warp_max[warp_id] = local_max;
    }
    __syncthreads();

    if (tid == 0) {
        float g_max = fmaxf(fmaxf(s_warp_max[0], s_warp_max[1]), fmaxf(s_warp_max[2], s_warp_max[3]));
        s_global_max = g_max;
    }
    __syncthreads();
    float global_max = s_global_max;

    // 2. Accumulate normalized sum across all 128 threads
    float local_sum = 0.0f;
    for (int s = tid; s < total_splits; s += 128) {
        float m = part_max[q_head * total_splits + s];
        float l = part_sum[q_head * total_splits + s];
        if (m > -1e20f) {
            local_sum += l * __expf(m - global_max);
        }
    }
    local_sum = warp_allreduce_sum(local_sum);
    if (lane == 0) {
        s_warp_sum[warp_id] = local_sum;
    }
    __syncthreads();

    if (tid == 0) {
        float g_sum = s_warp_sum[0] + s_warp_sum[1] + s_warp_sum[2] + s_warp_sum[3];
        s_inv_sum = (g_sum > 1e-12f) ? (1.0f / g_sum) : 0.0f;
    }
    __syncthreads();
    float inv_sum = s_inv_sum;

    // 3. Each thread handles 4 channels: c_base = lane * 4
    // 4 warps parallelize across splits: warp_id processes splits with stride 4
    int c_base = lane * 4;
    float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int s = warp_id; s < total_splits; s += 4) {
        float m = part_max[q_head * total_splits + s];
        if (m > -1e20f) {
            float weight = __expf(m - global_max);
            const float* p_acc_split = part_acc + (q_head * total_splits + s) * 128 + c_base;
            float4 in_vec = *reinterpret_cast<const float4*>(p_acc_split);
            acc.x += weight * in_vec.x;
            acc.y += weight * in_vec.y;
            acc.z += weight * in_vec.z;
            acc.w += weight * in_vec.w;
        }
    }

    s_acc_merge[warp_id][lane] = acc;
    __syncthreads();

    // 4. Warp 0 sums the 4 warps and writes final BF16 output
    if (warp_id == 0) {
        float4 a0 = s_acc_merge[0][lane];
        float4 a1 = s_acc_merge[1][lane];
        float4 a2 = s_acc_merge[2][lane];
        float4 a3 = s_acc_merge[3][lane];

        float tot_x = (a0.x + a1.x + a2.x + a3.x) * inv_sum;
        float tot_y = (a0.y + a1.y + a2.y + a3.y) * inv_sum;
        float tot_z = (a0.z + a1.z + a2.z + a3.z) * inv_sum;
        float tot_w = (a0.w + a1.w + a2.w + a3.w) * inv_sum;

        __nv_bfloat16* out_ptr = Out + q_head * 128 + c_base;
        out_ptr[0] = __float2bfloat16(tot_x);
        out_ptr[1] = __float2bfloat16(tot_y);
        out_ptr[2] = __float2bfloat16(tot_z);
        out_ptr[3] = __float2bfloat16(tot_w);
    }
}

// ============================================================================
// Kernel 3 (fallback): Legacy SIMT INT4 Split-K Partial Attention
// Grid: (num_q_heads, num_splits_int4), Block: (128, 1, 1)
// ============================================================================
__global__ void hyquant_splitk_int4_kernel(
    const __nv_bfloat16* __restrict__ Q,         // [num_q_heads, 128]
    const uint8_t* __restrict__ K_packed,        // [num_kv_heads, max_len, 64]
    const uint8_t* __restrict__ V_packed,        // [num_kv_heads, max_len, 64]
    const float* __restrict__ K_scale,           // [num_kv_heads, max_len]
    const float* __restrict__ V_scale,           // [num_kv_heads, max_len]
    float* __restrict__ part_max,                // [num_q_heads, total_splits]
    float* __restrict__ part_sum,                // [num_q_heads, total_splits]
    float* __restrict__ part_acc,                // [num_q_heads, total_splits, 128]
    float sm_scale,
    int N_quant,
    int num_q_heads,
    int num_kv_heads,
    int kv_stride_packed,                        // max_len * 64
    int kv_stride_scale,                         // max_len
    int total_splits,
    int tokens_per_split
) {
    const int q_head = blockIdx.x;
    const int split_id = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane = tid % 32;

    const int kv_group = num_q_heads / num_kv_heads;
    const int kv_head = q_head / kv_group;

    const int start_token = split_id * tokens_per_split;
    const int end_token = min(start_token + tokens_per_split, N_quant);

    const int c0 = lane;
    const int c1 = lane + 32;
    const int c2 = lane + 64;
    const int c3 = lane + 96;

    const __nv_bfloat16* q_head_ptr = Q + q_head * 128;
    const float q0 = __bfloat162float(q_head_ptr[c0]);
    const float q1 = __bfloat162float(q_head_ptr[c1]);
    const float q2 = __bfloat162float(q_head_ptr[c2]);
    const float q3 = __bfloat162float(q_head_ptr[c3]);

    float running_max = -1e30f;
    float running_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    const uint8_t* k_base = K_packed + kv_head * kv_stride_packed;
    const uint8_t* v_base = V_packed + kv_head * kv_stride_packed;
    const float* ks_base = K_scale + kv_head * kv_stride_scale;
    const float* vs_base = V_scale + kv_head * kv_stride_scale;

    for (int t = start_token + warp_id; t < end_token; t += 4) {
        const uint8_t* k_tok_ptr = k_base + t * 64;
        uint8_t byte_k0 = k_tok_ptr[lane];
        uint8_t byte_k1 = k_tok_ptr[lane + 32];
        float ks = ks_base[t];

        float k0, k2, k1_val, k3;
        unpack_int4_byte(byte_k0, k0, k2);
        unpack_int4_byte(byte_k1, k1_val, k3);

        float local_dot = (q0 * k0 + q1 * k1_val + q2 * k2 + q3 * k3) * ks;
        float score = warp_allreduce_sum(local_dot) * sm_scale;

        float new_max = fmaxf(running_max, score);
        if (new_max > running_max) {
            float rescale = __expf(running_max - new_max);
            running_sum *= rescale;
            acc0 *= rescale;
            acc1 *= rescale;
            acc2 *= rescale;
            acc3 *= rescale;
            running_max = new_max;
        }

        float prob = __expf(score - running_max);
        running_sum += prob;

        const uint8_t* v_tok_ptr = v_base + t * 64;
        uint8_t byte_v0 = v_tok_ptr[lane];
        uint8_t byte_v1 = v_tok_ptr[lane + 32];
        float vs = vs_base[t];

        float v0, v2, v1_val, v3;
        unpack_int4_byte(byte_v0, v0, v2);
        unpack_int4_byte(byte_v1, v1_val, v3);

        float p_vs = prob * vs;
        acc0 += p_vs * v0;
        acc1 += p_vs * v1_val;
        acc2 += p_vs * v2;
        acc3 += p_vs * v3;
    }

    __shared__ float smem_max[4];
    __shared__ float smem_sum[4];
    __shared__ float smem_acc0[4][32];
    __shared__ float smem_acc1[4][32];
    __shared__ float smem_acc2[4][32];
    __shared__ float smem_acc3[4][32];

    if (lane == 0) {
        smem_max[warp_id] = running_max;
        smem_sum[warp_id] = running_sum;
    }
    smem_acc0[warp_id][lane] = acc0;
    smem_acc1[warp_id][lane] = acc1;
    smem_acc2[warp_id][lane] = acc2;
    smem_acc3[warp_id][lane] = acc3;
    __syncthreads();

    if (warp_id == 0) {
        float b_max = fmaxf(fmaxf(smem_max[0], smem_max[1]), fmaxf(smem_max[2], smem_max[3]));
        float w0 = (smem_max[0] > -1e20f) ? __expf(smem_max[0] - b_max) : 0.0f;
        float w1 = (smem_max[1] > -1e20f) ? __expf(smem_max[1] - b_max) : 0.0f;
        float w2 = (smem_max[2] > -1e20f) ? __expf(smem_max[2] - b_max) : 0.0f;
        float w3 = (smem_max[3] > -1e20f) ? __expf(smem_max[3] - b_max) : 0.0f;

        float b_sum = smem_sum[0] * w0 + smem_sum[1] * w1 + smem_sum[2] * w2 + smem_sum[3] * w3;

        if (lane == 0) {
            part_max[q_head * total_splits + split_id] = b_max;
            part_sum[q_head * total_splits + split_id] = b_sum;
        }

        float out0 = smem_acc0[0][lane] * w0 + smem_acc0[1][lane] * w1 + smem_acc0[2][lane] * w2 + smem_acc0[3][lane] * w3;
        float out1 = smem_acc1[0][lane] * w0 + smem_acc1[1][lane] * w1 + smem_acc1[2][lane] * w2 + smem_acc1[3][lane] * w3;
        float out2 = smem_acc2[0][lane] * w0 + smem_acc2[1][lane] * w1 + smem_acc2[2][lane] * w2 + smem_acc2[3][lane] * w3;
        float out3 = smem_acc3[0][lane] * w0 + smem_acc3[1][lane] * w1 + smem_acc3[2][lane] * w2 + smem_acc3[3][lane] * w3;

        float* acc_out_ptr = part_acc + (q_head * total_splits + split_id) * 128;
        acc_out_ptr[c0] = out0;
        acc_out_ptr[c1] = out1;
        acc_out_ptr[c2] = out2;
        acc_out_ptr[c3] = out3;
    }
}

// ============================================================================
// Kernel 4 (fallback): Legacy SIMT BF16 Split-K Partial Attention
// Grid: (num_q_heads, num_splits_bf16), Block: (128, 1, 1)
// ============================================================================
__global__ void hyquant_splitk_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q,         // [num_q_heads, 128]
    const __nv_bfloat16* __restrict__ K_bf16,    // [num_kv_heads, N_bf16, 128]
    const __nv_bfloat16* __restrict__ V_bf16,    // [num_kv_heads, N_bf16, 128]
    float* __restrict__ part_max,                // [num_q_heads, total_splits]
    float* __restrict__ part_sum,                // [num_q_heads, total_splits]
    float* __restrict__ part_acc,                // [num_q_heads, total_splits, 128]
    float sm_scale,
    int N_bf16,
    int num_q_heads,
    int num_kv_heads,
    int total_splits,
    int split_offset,                            // offset into total_splits
    int tokens_per_split
) {
    const int q_head = blockIdx.x;
    const int split_local = blockIdx.y;
    const int split_id = split_offset + split_local;
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane = tid % 32;

    const int kv_group = num_q_heads / num_kv_heads;
    const int kv_head = q_head / kv_group;

    const int start_token = split_local * tokens_per_split;
    const int end_token = min(start_token + tokens_per_split, N_bf16);

    const int c0 = lane;
    const int c1 = lane + 32;
    const int c2 = lane + 64;
    const int c3 = lane + 96;

    const __nv_bfloat16* q_head_ptr = Q + q_head * 128;
    const float q0 = __bfloat162float(q_head_ptr[c0]);
    const float q1 = __bfloat162float(q_head_ptr[c1]);
    const float q2 = __bfloat162float(q_head_ptr[c2]);
    const float q3 = __bfloat162float(q_head_ptr[c3]);

    float running_max = -1e30f;
    float running_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    const __nv_bfloat16* k_base = K_bf16 + kv_head * N_bf16 * 128;
    const __nv_bfloat16* v_base = V_bf16 + kv_head * N_bf16 * 128;

    for (int t = start_token + warp_id; t < end_token; t += 4) {
        const __nv_bfloat16* k_tok_ptr = k_base + t * 128;
        float k0 = __bfloat162float(k_tok_ptr[c0]);
        float k1 = __bfloat162float(k_tok_ptr[c1]);
        float k2 = __bfloat162float(k_tok_ptr[c2]);
        float k3 = __bfloat162float(k_tok_ptr[c3]);

        float local_dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
        float score = warp_allreduce_sum(local_dot) * sm_scale;

        float new_max = fmaxf(running_max, score);
        if (new_max > running_max) {
            float rescale = __expf(running_max - new_max);
            running_sum *= rescale;
            acc0 *= rescale;
            acc1 *= rescale;
            acc2 *= rescale;
            acc3 *= rescale;
            running_max = new_max;
        }

        float prob = __expf(score - running_max);
        running_sum += prob;

        const __nv_bfloat16* v_tok_ptr = v_base + t * 128;
        float v0 = __bfloat162float(v_tok_ptr[c0]);
        float v1 = __bfloat162float(v_tok_ptr[c1]);
        float v2 = __bfloat162float(v_tok_ptr[c2]);
        float v3 = __bfloat162float(v_tok_ptr[c3]);

        acc0 += prob * v0;
        acc1 += prob * v1;
        acc2 += prob * v2;
        acc3 += prob * v3;
    }

    __shared__ float smem_max[4];
    __shared__ float smem_sum[4];
    __shared__ float smem_acc0[4][32];
    __shared__ float smem_acc1[4][32];
    __shared__ float smem_acc2[4][32];
    __shared__ float smem_acc3[4][32];

    if (lane == 0) {
        smem_max[warp_id] = running_max;
        smem_sum[warp_id] = running_sum;
    }
    smem_acc0[warp_id][lane] = acc0;
    smem_acc1[warp_id][lane] = acc1;
    smem_acc2[warp_id][lane] = acc2;
    smem_acc3[warp_id][lane] = acc3;
    __syncthreads();

    if (warp_id == 0) {
        float b_max = fmaxf(fmaxf(smem_max[0], smem_max[1]), fmaxf(smem_max[2], smem_max[3]));
        float w0 = (smem_max[0] > -1e20f) ? __expf(smem_max[0] - b_max) : 0.0f;
        float w1 = (smem_max[1] > -1e20f) ? __expf(smem_max[1] - b_max) : 0.0f;
        float w2 = (smem_max[2] > -1e20f) ? __expf(smem_max[2] - b_max) : 0.0f;
        float w3 = (smem_max[3] > -1e20f) ? __expf(smem_max[3] - b_max) : 0.0f;

        float b_sum = smem_sum[0] * w0 + smem_sum[1] * w1 + smem_sum[2] * w2 + smem_sum[3] * w3;

        if (lane == 0) {
            part_max[q_head * total_splits + split_id] = b_max;
            part_sum[q_head * total_splits + split_id] = b_sum;
        }

        float out0 = smem_acc0[0][lane] * w0 + smem_acc0[1][lane] * w1 + smem_acc0[2][lane] * w2 + smem_acc0[3][lane] * w3;
        float out1 = smem_acc1[0][lane] * w0 + smem_acc1[1][lane] * w1 + smem_acc1[2][lane] * w2 + smem_acc1[3][lane] * w3;
        float out2 = smem_acc2[0][lane] * w0 + smem_acc2[1][lane] * w1 + smem_acc2[2][lane] * w2 + smem_acc2[3][lane] * w3;
        float out3 = smem_acc3[0][lane] * w0 + smem_acc3[1][lane] * w1 + smem_acc3[2][lane] * w2 + smem_acc3[3][lane] * w3;

        float* acc_out_ptr = part_acc + (q_head * total_splits + split_id) * 128;
        acc_out_ptr[c0] = out0;
        acc_out_ptr[c1] = out1;
        acc_out_ptr[c2] = out2;
        acc_out_ptr[c3] = out3;
    }
}

extern "C" void hyquant_decode_sm89_forward(
    const void* Q,
    const void* K_packed,
    const void* V_packed,
    const void* K_scale,
    const void* V_scale,
    const void* K_bf16,
    const void* V_bf16,
    void* part_max,
    void* part_sum,
    void* part_acc,
    void* Out,
    float sm_scale,
    int N_quant,
    int N_bf16,
    int num_q_heads,
    int num_kv_heads,
    int max_len,
    int num_splits_int4,
    int num_splits_bf16,
    cudaStream_t stream
) {
    int total_splits = num_splits_int4 + num_splits_bf16;
    int total_entries = num_q_heads * total_splits;
    int int4_tokens_per_split = (num_splits_int4 > 0) ? ((N_quant + num_splits_int4 - 1) / num_splits_int4) : 0;
    int kv_stride_packed = max_len * 64;
    int kv_stride_scale = max_len;
    int kv_group = (num_kv_heads > 0) ? (num_q_heads / num_kv_heads) : 1;
    bool use_tc = (num_q_heads % num_kv_heads == 0) && (kv_group <= 16) && (kv_group >= 1);

    // Every invocation may reuse caller-provided scratchpad storage.  Clear
    // all slots before launching partial kernels so an empty INT4/BF16
    // segment cannot leave stale values for the reducer to consume.
    if (total_entries > 0) {
        dim3 init_grid((total_entries + 255) / 256);
        hyquant_init_max_kernel<<<init_grid, 256, 0, stream>>>(
            reinterpret_cast<float*>(part_max), total_entries);
        cudaMemsetAsync(
            part_sum, 0, static_cast<size_t>(total_entries) * sizeof(float), stream);
        cudaMemsetAsync(
            part_acc,
            0,
            static_cast<size_t>(total_entries) * 128 * sizeof(float),
            stream);
    }

    // Launch INT4 partial kernel
    if (N_quant > 0 && num_splits_int4 > 0) {
        if (use_tc) {
            dim3 grid_tc_int4(num_kv_heads, num_splits_int4);
            hyquant_splitk_tc_int4_kernel<<<grid_tc_int4, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(Q),
                reinterpret_cast<const uint8_t*>(K_packed),
                reinterpret_cast<const uint8_t*>(V_packed),
                reinterpret_cast<const float*>(K_scale),
                reinterpret_cast<const float*>(V_scale),
                reinterpret_cast<float*>(part_max),
                reinterpret_cast<float*>(part_sum),
                reinterpret_cast<float*>(part_acc),
                sm_scale,
                N_quant,
                num_q_heads,
                num_kv_heads,
                kv_stride_packed,
                kv_stride_scale,
                total_splits,
                int4_tokens_per_split
            );
        } else {
            dim3 grid_int4(num_q_heads, num_splits_int4);
            hyquant_splitk_int4_kernel<<<grid_int4, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(Q),
                reinterpret_cast<const uint8_t*>(K_packed),
                reinterpret_cast<const uint8_t*>(V_packed),
                reinterpret_cast<const float*>(K_scale),
                reinterpret_cast<const float*>(V_scale),
                reinterpret_cast<float*>(part_max),
                reinterpret_cast<float*>(part_sum),
                reinterpret_cast<float*>(part_acc),
                sm_scale,
                N_quant,
                num_q_heads,
                num_kv_heads,
                kv_stride_packed,
                kv_stride_scale,
                total_splits,
                int4_tokens_per_split
            );
        }
    }

    // Launch BF16 partial kernel
    if (N_bf16 > 0 && num_splits_bf16 > 0) {
        int bf16_tokens_per_split = (N_bf16 + num_splits_bf16 - 1) / num_splits_bf16;
        if (use_tc) {
            dim3 grid_tc_bf16(num_kv_heads, num_splits_bf16);
            hyquant_splitk_tc_bf16_kernel<<<grid_tc_bf16, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(Q),
                reinterpret_cast<const __nv_bfloat16*>(K_bf16),
                reinterpret_cast<const __nv_bfloat16*>(V_bf16),
                reinterpret_cast<float*>(part_max),
                reinterpret_cast<float*>(part_sum),
                reinterpret_cast<float*>(part_acc),
                sm_scale,
                N_bf16,
                num_q_heads,
                num_kv_heads,
                total_splits,
                num_splits_int4,
                bf16_tokens_per_split
            );
        } else {
            dim3 grid_bf16(num_q_heads, num_splits_bf16);
            hyquant_splitk_bf16_kernel<<<grid_bf16, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(Q),
                reinterpret_cast<const __nv_bfloat16*>(K_bf16),
                reinterpret_cast<const __nv_bfloat16*>(V_bf16),
                reinterpret_cast<float*>(part_max),
                reinterpret_cast<float*>(part_sum),
                reinterpret_cast<float*>(part_acc),
                sm_scale,
                N_bf16,
                num_q_heads,
                num_kv_heads,
                total_splits,
                num_splits_int4,
                bf16_tokens_per_split
            );
        }
    }

    // Launch Reduce kernel (128 threads / 4 warps per query head)
    dim3 grid_reduce(num_q_heads, 1, 1);
    hyquant_reduce_kernel<<<grid_reduce, 128, 0, stream>>>(
        reinterpret_cast<const float*>(part_max),
        reinterpret_cast<const float*>(part_sum),
        reinterpret_cast<const float*>(part_acc),
        reinterpret_cast<__nv_bfloat16*>(Out),
        num_q_heads,
        total_splits
    );
}
