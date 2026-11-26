#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cute/arch/mma_sm80.hpp>
#include <cute/arch/mma_sm89.hpp>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include <cstdint>
#include <cmath>

namespace xqt::sage_sm89 {
namespace {

#ifndef XQT_SAGE_Q_TILE
#define XQT_SAGE_Q_TILE 64
#endif
constexpr int kQueryTile = XQT_SAGE_Q_TILE;
constexpr int kMainThreads = kQueryTile * 2;
#ifndef XQT_SAGE_K_TILE
#define XQT_SAGE_K_TILE 32
#endif
constexpr int kKeyTile = XQT_SAGE_K_TILE;
constexpr int kStages = kKeyTile == 128 ? 1 : 2;
#ifndef XQT_SAGE_PV_HALF
#define XQT_SAGE_PV_HALF 0
#endif
constexpr bool kHalfPV = XQT_SAGE_PV_HALF == 1;
constexpr bool kDirectPV = XQT_SAGE_PV_HALF == 2;
#ifndef XQT_SAGE_PACK_SMEM
#define XQT_SAGE_PACK_SMEM 0
#endif
constexpr bool kPackSmem = XQT_SAGE_PACK_SMEM != 0 && XQT_SAGE_PACK_SMEM != 3;
constexpr bool kWideLoad = XQT_SAGE_PACK_SMEM >= 4;
constexpr bool kDirectP = XQT_SAGE_PACK_SMEM >= 5;
constexpr bool kPrepackKV = XQT_SAGE_PACK_SMEM >= 2;
// FP16 partials are bounded by 256 * (224 / KTile) * KTile = 57344
// after rounding V to a representable E4M3 value.
constexpr float kValueRange = kHalfPV ? 224.f / kKeyTile : 448.f;
#ifndef XQT_SAGE_MIN_CTAS
#define XQT_SAGE_MIN_CTAS 3
#endif
#ifndef XQT_SAGE_K_GROUP
#define XQT_SAGE_K_GROUP 4
#endif
constexpr int kKeyGroup = XQT_SAGE_K_GROUP;
static_assert(kKeyGroup > 0 && kKeyTile % kKeyGroup == 0);
constexpr int kStatsTile = 1024;
constexpr float kLog2e = 1.4426950408889634f;
constexpr unsigned kWarp = 0xffffffffu;

struct Shape {
    int batch, heads, kv_heads, queries, keys, dim;
    int q_pad, k_pad, chunks;
};

inline int round_up(int x, int n) { return (x + n - 1) / n * n; }

// Interleave the K32 sectors across groups of eight rows. Each 16-byte
// asynchronous copy is contiguous and the eight ldmatrix rows hit distinct banks.
template <int Width>
__device__ int swizzled(int row, int col) {
    if constexpr (kPackSmem) {
        // Store a B fragment as two adjacent 8x16-byte ldmatrix matrices.
        return (row / 8) * Width * 8 + (col / 32) * 256 +
               (col & 16) * 8 + (row & 7) * 16 + (col & 15);
    } else {
        int linear = row * Width + col;
        return linear ^ (((linear >> 7) & 7) << 4);
    }
}

__device__ uint32_t shared_address(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ void copy16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                 "r"(shared_address(dst)), "l"(src) : "memory");
}

__device__ void commit_copy() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ void wait_copy() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

struct OperandB { uint32_t low, high; };

template <int Width>
__device__ OperandB load_b(uint32_t base, uint32_t lane_offset, int row, int column) {
    uint32_t tile_offset = swizzled<Width>(row, column);
    uint32_t address = kPackSmem ? (base + lane_offset) + tile_offset : base + (lane_offset ^ tile_offset);
    OperandB out;
    asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
        : "=r"(out.low), "=r"(out.high) : "r"(address));
    return out;
}

struct OperandBPair { OperandB first, second; };

template <int Width>
__device__ OperandBPair load_b_pair(uint32_t base, int lane, int row, int column) {
    uint32_t address = base + lane * 16 + swizzled<Width>(row, column);
    OperandBPair out;
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.first.low), "=r"(out.first.high), "=r"(out.second.low), "=r"(out.second.high)
        : "r"(address));
    return out;
}

template <typename T, int D, bool Center, int Group, bool IsKey>
__global__ void quantize_rows(const T* input, const float* means, int8_t* packed,
                              float* scales, int length, int padded, float multiplier) {
    constexpr int rows_per_block = 4;
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * rows_per_block + threadIdx.x / 32;
    int head = blockIdx.y;
    if (row >= padded) return;
    __shared__ float row_max[rows_per_block];
    float values[D / 32];
    float amax = 0.f;
    #pragma unroll
    for (int i = 0; i < D / 32; ++i) {
        int d = i * 32 + lane;
        float x = 0.f;
        if (row < length) {
            x = static_cast<float>(input[(int64_t(head) * length + row) * D + d]);
            if constexpr (Center) x -= means[int64_t(head) * D + d];
        }
        values[i] = x;
        amax = fmaxf(amax, fabsf(x));
    }
    #pragma unroll
    for (int step = 16; step; step /= 2) amax = fmaxf(amax, __shfl_xor_sync(kWarp, amax, step));
    if constexpr (Group > 1) {
        int warp = threadIdx.x / 32;
        if (lane == 0) row_max[warp] = amax;
        __syncthreads();
        int begin = warp / Group * Group;
        amax = 0.f;
        #pragma unroll
        for (int i = 0; i < Group; ++i) amax = fmaxf(amax, row_max[begin + i]);
    }
    float factor = amax == 0.f ? 0.f : 127.f / amax;
    if (lane == 0 && row % Group == 0) scales[(int64_t(head) * padded + row) / Group] = (amax / 127.f) * multiplier;
    #pragma unroll
    for (int i = 0; i < D / 32; ++i) {
        int64_t base = (int64_t(head) * padded + row) * D;
        int col = i * 32 + lane;
        if constexpr (kPrepackKV && IsKey) {
            base = (int64_t(head) * padded + row / kKeyTile * kKeyTile) * D;
            col = swizzled<D>(row % kKeyTile, col);
        }
        packed[base + col] = static_cast<int8_t>(__float2int_rn(values[i] * factor));
    }
}

// Every warp visits contiguous channels; the warps partition the token axis.
template <typename T, int D, bool Center, int Group>
__global__ void quantize_key_groups(const T* input, const float* means, int8_t* packed,
                                    float* scales, int length, int padded) {
    constexpr int Threads = 256;
    constexpr int Values = Group * D / Threads;
    __shared__ float warp_max[Threads / 32];
    const int begin = blockIdx.x * Group;
    const int head = blockIdx.y;
    float values[Values];
    float maximum = 0.f;
    #pragma unroll
    for (int i = 0; i < Values; ++i) {
        const int offset = i * Threads + threadIdx.x;
        const int row = begin + offset / D;
        const int channel = offset % D;
        float x = 0.f;
        if (row < length) {
            x = float(input[(int64_t(head) * length + row) * D + channel]);
            if constexpr (Center) x -= means[int64_t(head) * D + channel];
        }
        values[i] = x;
        maximum = fmaxf(maximum, fabsf(x));
    }
    #pragma unroll
    for (int step = 16; step > 0; step /= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(kWarp, maximum, step));
    }
    if (threadIdx.x % 32 == 0) warp_max[threadIdx.x / 32] = maximum;
    __syncthreads();
    maximum = 0.f;
    #pragma unroll
    for (int i = 0; i < Threads / 32; ++i) maximum = fmaxf(maximum, warp_max[i]);
    const float factor = maximum > 0.f ? 127.f / maximum : 0.f;
    if (threadIdx.x == 0) scales[int64_t(head) * (padded / Group) + blockIdx.x] = maximum / 127.f;
    #pragma unroll
    for (int i = 0; i < Values; ++i) {
        const int offset = i * Threads + threadIdx.x;
        const int row = begin + offset / D;
        const int channel = offset % D;
        int64_t index = (int64_t(head) * padded + row) * D + channel;
        if constexpr (kPrepackKV) {
            index = (int64_t(head) * padded + row / kKeyTile * kKeyTile) * D
                    + swizzled<D>(row % kKeyTile, channel);
        }
        packed[index] = static_cast<int8_t>(__float2int_rn(values[i] * factor));
    }
}

template <typename T, int D, bool Center>
__global__ void collect_stats(const T* key, const T* value, float* key_sums,
                              float* value_maxima, int length) {
    __shared__ float maxima[8][32];
    __shared__ float sums[8][32];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    int d = blockIdx.x * 32 + lane;
    int head = blockIdx.y;
    int chunk = blockIdx.z;
    float amax = 0.f;
    float sum = 0.f;
    int end = min(length, (chunk + 1) * kStatsTile);
    for (int row = chunk * kStatsTile + warp; row < end; row += 8) {
        int64_t i = (int64_t(head) * length + row) * D + d;
        amax = fmaxf(amax, fabsf(static_cast<float>(value[i])));
        if constexpr (Center) sum += static_cast<float>(key[i]);
    }
    maxima[warp][lane] = amax;
    if constexpr (Center) sums[warp][lane] = sum;
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            amax = fmaxf(amax, maxima[w][lane]);
            if constexpr (Center) sum += sums[w][lane];
        }
        int64_t i = (int64_t(head) * gridDim.z + chunk) * D + d;
        value_maxima[i] = amax;
        if constexpr (Center) key_sums[i] = sum;
    }
}

template <int D, bool Center>
__global__ void finish_stats(const float* key_sums, const float* value_maxima,
                             float* key_mean, float* value_scale, int length, int chunks) {
    __shared__ float maxima[8][32];
    __shared__ float sums[8][32];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    int d = blockIdx.x * 32 + lane;
    float amax = 0.f;
    float sum = 0.f;
    for (int chunk = warp; chunk < chunks; chunk += 8) {
        int64_t i = (int64_t(blockIdx.y) * chunks + chunk) * D + d;
        amax = fmaxf(amax, value_maxima[i]);
        if constexpr (Center) sum += key_sums[i];
    }
    maxima[warp][lane] = amax;
    if constexpr (Center) sums[warp][lane] = sum;
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            amax = fmaxf(amax, maxima[w][lane]);
            if constexpr (Center) sum += sums[w][lane];
        }
        int64_t i = int64_t(blockIdx.y) * D + d;
        value_scale[i] = amax == 0.f ? 1.f : amax / kValueRange;
        if constexpr (Center) key_mean[i] = sum / length;
    }
}

template <typename T, int D>
__global__ void quantize_value(const T* value, const float* scales, int8_t* packed,
                               int length, int padded) {
    __shared__ uint32_t transpose[32][8];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    int row_start = blockIdx.x * 32;
    int d_start = blockIdx.y * 32;
    int head = blockIdx.z;
    int d = d_start + lane;
    float inverse = 1.f / scales[int64_t(head) * D + d];
    uint32_t word = 0;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = row_start + warp * 4 + r;
        float x = row < length ? static_cast<float>(value[(int64_t(head) * length + row) * D + d]) : 0.f;
        word |= uint32_t(__nv_cvt_float_to_fp8(x * inverse, __NV_SATFINITE, __NV_E4M3)) << (8 * r);
    }
    transpose[lane][warp] = word;
    __syncthreads();
    int column = threadIdx.x / 8;
    int slot = threadIdx.x % 8;
    uint32_t* dst;
    if constexpr (kPrepackKV) {
        int64_t base = (int64_t(head) * padded + row_start / kKeyTile * kKeyTile) * D;
        dst = reinterpret_cast<uint32_t*>(packed + base + swizzled<kKeyTile>(d_start + column, row_start % kKeyTile + slot * 4));
    } else {
        dst = reinterpret_cast<uint32_t*>(packed + (int64_t(head) * D + d_start + column) * padded) + row_start / 4 + slot;
    }
    // Match the score accumulator lane layout directly to the P operand.
    // Each byte quartet is two adjacent tokens and two more eight tokens later.
    int first = (slot & 4) * 4 + (slot & 3) * 2;
    uint32_t a = transpose[column][first / 4];
    uint32_t b = transpose[column][first / 4 + 2];
    *dst = __byte_perm(a, b, (first & 2) ? 0x7632 : 0x5410);
}

template <int D>
__device__ void copy_kv(int8_t* shared_k, int8_t* shared_v, const int8_t* k,
                        const int8_t* v, int start, int padded) {
    #pragma unroll
    for (int index = threadIdx.x; index < kKeyTile * D / 16; index += kMainThreads) {
        if constexpr (kPrepackKV) {
            int64_t offset = int64_t(start) * D + index * 16;
            copy16(shared_k + index * 16, k + offset);
            copy16(shared_v + index * 16, v + offset);
        } else {
        int k_row = index / (D / 16);
        int k_col = index % (D / 16) * 16;
        copy16(shared_k + swizzled<D>(k_row, k_col), k + int64_t(start + k_row) * D + k_col);
        int v_row = index / (kKeyTile / 16);
        int v_col = index % (kKeyTile / 16) * 16;
        copy16(shared_v + swizzled<kKeyTile>(v_row, v_col), v + int64_t(v_row) * padded + start + v_col);
        }
    }
    commit_copy();
}

// Both score rows in one register. Two lane pairs form one m16n8k32 A operand.
__device__ uint32_t fp8_pair(float lo, float hi) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
    return out;
}

__device__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ void probability_operand(const uint32_t* pairs, uint32_t (&a)[4]) {
    a[0] = __byte_perm(pairs[0], pairs[1], 0x5410);
    a[1] = __byte_perm(pairs[0], pairs[1], 0x7632);
    a[2] = __byte_perm(pairs[2], pairs[3], 0x5410);
    a[3] = __byte_perm(pairs[2], pairs[3], 0x7632);
}

template <typename T, int D, bool Causal>
__global__ __launch_bounds__(kMainThreads, XQT_SAGE_MIN_CTAS) void sage_attention_main(
        const int8_t* q, const int8_t* k, const int8_t* v, const float* qs,
        const float* ks, const float* vs, T* output, Shape shape) {
    using QkMma = cute::SM80_16x8x32_S32S8S8S32_TN;
    using PvMma = cute::SM89_16x8x32_F32E4M3E4M3F32_TN;
    __shared__ __align__(16) int8_t shared_k[kStages][kKeyTile * D];
    __shared__ __align__(16) int8_t shared_v[kStages][kKeyTile * D];
    int head = blockIdx.y;
    int kv_head = (head / shape.heads) * shape.kv_heads + (head % shape.heads) / (shape.heads / shape.kv_heads);
    int lane = threadIdx.x % 32;
    int tile_q = blockIdx.x * kQueryTile;
    int row0 = tile_q + threadIdx.x / 32 * 16 + lane / 4;
    int row1 = row0 + 8;
    int subgroup = lane & 3;
    q += int64_t(head) * shape.q_pad * D;
    k += int64_t(kv_head) * shape.k_pad * D;
    v += int64_t(kv_head) * shape.k_pad * D;
    qs += int64_t(head) * shape.q_pad;
    ks += int64_t(kv_head) * shape.k_pad / kKeyGroup;
    vs += int64_t(kv_head) * D;
    output += int64_t(head) * shape.queries * D;
    float scale0 = qs[row0], scale1 = qs[row1];
    uint32_t query[D / 32][4];
    #pragma unroll
    for (int d = 0; d < D / 32; ++d) {
        int col = d * 32 + subgroup * 4;
        auto* a = reinterpret_cast<const uint32_t*>(q + int64_t(row0) * D + col);
        auto* b = reinterpret_cast<const uint32_t*>(q + int64_t(row1) * D + col);
        query[d][0] = a[0];
        query[d][1] = b[0];
        query[d][2] = a[4];
        query[d][3] = b[4];
    }
    float result[D / 8][4]{};
    float peak0 = -CUDART_INF_F, peak1 = -CUDART_INF_F;
    float sum0 = 0.f, sum1 = 0.f;
    int limit = Causal ? min(shape.keys, tile_q + kQueryTile) : shape.keys;
    const uint32_t k_lane = swizzled<D>(lane & 7, (lane & 8) * 2);
    const uint32_t v_lane = swizzled<kKeyTile>(lane & 7, (lane & 8) * 2);
    int stage = 0;
    copy_kv<D>(shared_k[stage], shared_v[stage], k, v, 0, shape.k_pad);
    for (int start = 0; start < limit; start += kKeyTile) {
        wait_copy();
        __syncthreads();
        if (kStages == 2 && start + kKeyTile < limit) {
            copy_kv<D>(shared_k[stage ^ 1], shared_v[stage ^ 1], k, v, start + kKeyTile, shape.k_pad);
        }
        uint32_t k_addr = shared_address(shared_k[stage]);
        uint32_t v_addr = shared_address(shared_v[stage]);
        float scores[kKeyTile / 8][4];
        // Interior tiles are all valid. Run elementwise predicates only on the
        // final (ragged) tile or where the causal diagonal intersects this warp.
        const bool mask = start + kKeyTile > shape.keys ||
                          (Causal && start + kKeyTile - 1 > tile_q + threadIdx.x / 32 * 16);
        #pragma unroll
        for (int n = 0; n < kKeyTile / 8; ++n) {
            uint32_t x[4]{};
            if constexpr (kWideLoad) {
                #pragma unroll
                for (int d = 0; d < D / 32; d += 2) {
                    auto b = load_b_pair<D>(k_addr, lane, n * 8, d * 32);
                    const auto& a0 = query[d];
                    const auto& a1 = query[d + 1];
                    QkMma::fma(x[0], x[1], x[2], x[3], a0[0], a0[1], a0[2], a0[3],
                               b.first.low, b.first.high, x[0], x[1], x[2], x[3]);
                    QkMma::fma(x[0], x[1], x[2], x[3], a1[0], a1[1], a1[2], a1[3],
                               b.second.low, b.second.high, x[0], x[1], x[2], x[3]);
                }
            } else {
                #pragma unroll
                for (int d = 0; d < D / 32; ++d) {
                    const auto b = load_b<D>(k_addr, k_lane, n * 8, d * 32);
                    const auto& a = query[d];
                    QkMma::fma(x[0], x[1], x[2], x[3], a[0], a[1], a[2], a[3],
                               b.low, b.high, x[0], x[1], x[2], x[3]);
                }
            }
            int key = start + n * 8 + subgroup * 2;
            int scale_key = kKeyGroup >= 8 ? start + n * 8 : key;
            float sk0 = ks[scale_key / kKeyGroup];
            float sk1 = kKeyGroup == 1 ? ks[key + 1] : sk0;
            scores[n][0] = static_cast<int32_t>(x[0]) * (scale0 * sk0);
            scores[n][1] = static_cast<int32_t>(x[1]) * (scale0 * sk1);
            scores[n][2] = static_cast<int32_t>(x[2]) * (scale1 * sk0);
            scores[n][3] = static_cast<int32_t>(x[3]) * (scale1 * sk1);
        }
        if (mask) {
            #pragma unroll
            for (int n = 0; n < kKeyTile / 8; ++n) {
                int key = start + n * 8 + subgroup * 2;
                if (key >= shape.keys || (Causal && key > row0)) scores[n][0] = -CUDART_INF_F;
                if (key + 1 >= shape.keys || (Causal && key + 1 > row0)) scores[n][1] = -CUDART_INF_F;
                if (key >= shape.keys || (Causal && key > row1)) scores[n][2] = -CUDART_INF_F;
                if (key + 1 >= shape.keys || (Causal && key + 1 > row1)) scores[n][3] = -CUDART_INF_F;
            }
        }
        float max0 = peak0, max1 = peak1;
        #pragma unroll
        for (int n = 0; n < kKeyTile / 8; ++n) {
            max0 = fmaxf(max0, fmaxf(scores[n][0], scores[n][1]));
            max1 = fmaxf(max1, fmaxf(scores[n][2], scores[n][3]));
        }
        max0 = fmaxf(max0, __shfl_xor_sync(kWarp, max0, 1));
        max0 = fmaxf(max0, __shfl_xor_sync(kWarp, max0, 2));
        max1 = fmaxf(max1, __shfl_xor_sync(kWarp, max1, 1));
        max1 = fmaxf(max1, __shfl_xor_sync(kWarp, max1, 2));
        float alpha0 = exp2_approx(peak0 - max0), alpha1 = exp2_approx(peak1 - max1);
        peak0 = max0;
        peak1 = max1;
        sum0 *= alpha0;
        sum1 *= alpha1;
        // Scale P by 256 in log space. The denominator tracks the same scale.
        float pmax0 = max0 - 8.f, pmax1 = max1 - 8.f;
        uint32_t p[kKeyTile / 32][4];
        if constexpr (kDirectP) {
            #pragma unroll
            for (int n = 0; n < kKeyTile / 8; n += 2) {
                float p0 = exp2_approx(scores[n][0] - pmax0), p1 = exp2_approx(scores[n][1] - pmax0);
                float p2 = exp2_approx(scores[n][2] - pmax1), p3 = exp2_approx(scores[n][3] - pmax1);
                float p4 = exp2_approx(scores[n + 1][0] - pmax0), p5 = exp2_approx(scores[n + 1][1] - pmax0);
                float p6 = exp2_approx(scores[n + 1][2] - pmax1), p7 = exp2_approx(scores[n + 1][3] - pmax1);
                sum0 = (sum0 + (p0 + p1)) + (p4 + p5);
                sum1 = (sum1 + (p2 + p3)) + (p6 + p7);
                uint16_t a = fp8_pair(p0, p1), b = fp8_pair(p4, p5);
                uint16_t c = fp8_pair(p2, p3), d = fp8_pair(p6, p7);
                asm("mov.b32 %0, {%1, %2};" : "=r"(p[n / 4][n % 4]) : "h"(a), "h"(b));
                asm("mov.b32 %0, {%1, %2};" : "=r"(p[n / 4][n % 4 + 1]) : "h"(c), "h"(d));
            }
        } else {
            uint32_t probabilities[kKeyTile / 8];
            #pragma unroll
            for (int n = 0; n < kKeyTile / 8; ++n) {
                float p0 = exp2_approx(scores[n][0] - pmax0), p1 = exp2_approx(scores[n][1] - pmax0);
                float p2 = exp2_approx(scores[n][2] - pmax1), p3 = exp2_approx(scores[n][3] - pmax1);
                sum0 += p0 + p1;
                sum1 += p2 + p3;
                probabilities[n] = fp8_pair(p0, p1) | (fp8_pair(p2, p3) << 16);
            }
            #pragma unroll
            for (int i = 0; i < kKeyTile / 32; ++i) probability_operand(probabilities + i * 4, p[i]);
        }
        // Most tiles do not change any row's running maximum. Broadcast the
        // decision once per warp so the fast route can reuse C unchanged.
        if constexpr (kDirectPV) {
            if (__any_sync(kWarp, alpha0 != 1.f || alpha1 != 1.f)) {
                #pragma unroll
                for (int d = 0; d < D / 8; ++d) {
                    result[d][0] *= alpha0;
                    result[d][1] *= alpha0;
                    result[d][2] *= alpha1;
                    result[d][3] *= alpha1;
                }
            }
            #pragma unroll
            for (int d = 0; d < D / 8; ++d) {
                auto& x = result[d];
                #pragma unroll
                for (int i = 0; i < kKeyTile / 32; ++i) {
                    auto b = load_b<kKeyTile>(v_addr, v_lane, d * 8, i * 32);
                    PvMma::fma(x[0], x[1], x[2], x[3], p[i][0], p[i][1], p[i][2], p[i][3],
                               b.low, b.high, x[0], x[1], x[2], x[3]);
                }
            }
        } else {
        #pragma unroll
        for (int d = 0; d < D / 8; ++d) {
            float x0, x1, x2, x3;
            if constexpr (kHalfPV) {
                using HalfMma = cute::SM89_16x8x32_F16E4M3E4M3F16_TN;
                uint32_t lo = 0, hi = 0;
                if constexpr (kWideLoad && kKeyTile % 64 == 0) {
                    #pragma unroll
                    for (int i = 0; i < kKeyTile / 32; i += 2) {
                        auto b = load_b_pair<kKeyTile>(v_addr, lane, d * 8, i * 32);
                        HalfMma::fma(lo, hi, p[i][0], p[i][1], p[i][2], p[i][3], b.first.low, b.first.high, lo, hi);
                        HalfMma::fma(lo, hi, p[i + 1][0], p[i + 1][1], p[i + 1][2], p[i + 1][3],
                                     b.second.low, b.second.high, lo, hi);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < kKeyTile / 32; ++i) {
                        auto b = load_b<kKeyTile>(v_addr, v_lane, d * 8, i * 32);
                        HalfMma::fma(lo, hi, p[i][0], p[i][1], p[i][2], p[i][3], b.low, b.high, lo, hi);
                    }
                }
                float2 a = __half22float2(__half2(__half2_raw{uint16_t(lo), uint16_t(lo >> 16)}));
                float2 b = __half22float2(__half2(__half2_raw{uint16_t(hi), uint16_t(hi >> 16)}));
                x0 = a.x; x1 = a.y; x2 = b.x; x3 = b.y;
            } else {
                x0 = x1 = x2 = x3 = 0.f;
                #pragma unroll
                for (int i = 0; i < kKeyTile / 32; ++i) {
                    auto b = load_b<kKeyTile>(v_addr, v_lane, d * 8, i * 32);
                    PvMma::fma(x0, x1, x2, x3, p[i][0], p[i][1], p[i][2], p[i][3], b.low, b.high, x0, x1, x2, x3);
                }
            }
            result[d][0] = fmaf(result[d][0], alpha0, x0);
            result[d][1] = fmaf(result[d][1], alpha0, x1);
            result[d][2] = fmaf(result[d][2], alpha1, x2);
            result[d][3] = fmaf(result[d][3], alpha1, x3);
        }
        }
        if constexpr (kStages == 2) {
            stage ^= 1;
        } else if (start + kKeyTile < limit) {
            __syncthreads();
            copy_kv<D>(shared_k[0], shared_v[0], k, v, start + kKeyTile, shape.k_pad);
        }
    }
    sum0 += __shfl_xor_sync(kWarp, sum0, 1);
    sum0 += __shfl_xor_sync(kWarp, sum0, 2);
    sum1 += __shfl_xor_sync(kWarp, sum1, 1);
    sum1 += __shfl_xor_sync(kWarp, sum1, 2);
    float norm0 = 1.f / sum0;
    float norm1 = 1.f / sum1;
    #pragma unroll
    for (int d = 0; d < D / 8; ++d) {
        int col = d * 8 + subgroup * 2;
        float s0 = vs[col], s1 = vs[col + 1];
        if (row0 < shape.queries) {
            output[int64_t(row0) * D + col] = T(result[d][0] * norm0 * s0);
            output[int64_t(row0) * D + col + 1] = T(result[d][1] * norm0 * s1);
        }
        if (row1 < shape.queries) {
            output[int64_t(row1) * D + col] = T(result[d][2] * norm1 * s0);
            output[int64_t(row1) * D + col + 1] = T(result[d][3] * norm1 * s1);
        }
    }
}

void check_cuda(cudaError_t status) {
    TVM_FFI_ICHECK(status == cudaSuccess) << "SM89 Sage attention: " << cudaGetErrorString(status);
}

class DeviceGuard {
public:
    explicit DeviceGuard(int device) {
        check_cuda(cudaGetDevice(&previous_));
        changed_ = device != previous_;
        if (changed_) check_cuda(cudaSetDevice(device));
    }
    ~DeviceGuard() { if (changed_) cudaSetDevice(previous_); }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
private:
    int previous_;
    bool changed_;
};

template <typename T, int D, bool Center>
void launch(const T* q, const T* k, const T* v, T* out, int8_t* scratch,
            Shape shape, float scale, bool causal, cudaStream_t stream) {
    int q_heads = shape.batch * shape.heads;
    int kv_heads = shape.batch * shape.kv_heads;
    int64_t q_rows = int64_t(q_heads) * shape.q_pad;
    int64_t k_rows = int64_t(kv_heads) * shape.k_pad;
    int64_t channels = int64_t(kv_heads) * D;
    int8_t* packed_q = scratch;
    int8_t* packed_k = packed_q + q_rows * D;
    int8_t* packed_v = packed_k + k_rows * D;
    auto* qs = reinterpret_cast<float*>(packed_v + k_rows * D);
    float* ks = qs + q_rows;
    float* value_scale = ks + k_rows;
    float* key_mean = value_scale + channels;
    float* value_maxima = key_mean + channels;
    float* key_sums = value_maxima + channels * shape.chunks;
    collect_stats<T, D, Center><<<dim3(D / 32, kv_heads, shape.chunks), 256, 0, stream>>>(
        k, v, key_sums, value_maxima, shape.keys);
    finish_stats<D, Center><<<dim3(D / 32, kv_heads), 256, 0, stream>>>(
        key_sums, value_maxima, key_mean, value_scale, shape.keys, shape.chunks);
    quantize_rows<T, D, false, 1, false><<<dim3(shape.q_pad / 4, q_heads), 128, 0, stream>>>(
        q, nullptr, packed_q, qs, shape.queries, shape.q_pad, scale * kLog2e);
    if constexpr (kKeyGroup > 4) {
        quantize_key_groups<T, D, Center, kKeyGroup><<<dim3(shape.k_pad / kKeyGroup, kv_heads), 256, 0, stream>>>(
            k, key_mean, packed_k, ks, shape.keys, shape.k_pad);
    } else {
        quantize_rows<T, D, Center, kKeyGroup, true><<<dim3(shape.k_pad / 4, kv_heads), 128, 0, stream>>>(
            k, key_mean, packed_k, ks, shape.keys, shape.k_pad, 1.f);
    }
    quantize_value<T, D><<<dim3(shape.k_pad / 32, D / 32, kv_heads), 256, 0, stream>>>(
        v, value_scale, packed_v, shape.keys, shape.k_pad);
    dim3 grid((shape.queries + kQueryTile - 1) / kQueryTile, q_heads);
    if (causal) {
        sage_attention_main<T, D, true><<<grid, kMainThreads, 0, stream>>>(
            packed_q, packed_k, packed_v, qs, ks, value_scale, out, shape);
    } else {
        sage_attention_main<T, D, false><<<grid, kMainThreads, 0, stream>>>(
            packed_q, packed_k, packed_v, qs, ks, value_scale, out, shape);
    }
    check_cuda(cudaGetLastError());
}

using tvm::ffi::TensorView;

bool equal_dtype(DLDataType a, DLDataType b) {
    return a.code == b.code && a.bits == b.bits && a.lanes == b.lanes;
}

void* require_tensor(TensorView tensor, DLDevice device, DLDataType dtype, int ndim, int alignment) {
    TVM_FFI_ICHECK(device.device_type == kDLCUDA && tensor.device().device_type == kDLCUDA &&
                   tensor.device().device_id == device.device_id && tensor.ndim() == ndim &&
                   tensor.is_contiguous() && equal_dtype(tensor.dtype(), dtype))
        << "Invalid SM89 Sage attention tensor";
    auto* data = static_cast<uint8_t*>(tensor.data_ptr()) + tensor.byte_offset();
    TVM_FFI_ICHECK(data && reinterpret_cast<uintptr_t>(data) % alignment == 0)
        << "Invalid SM89 Sage attention pointer";
    return data;
}

void forward_out(TensorView q, TensorView k, TensorView v, TensorView out, TensorView scratch,
                 bool causal, double scale, bool center) {
    const auto device = q.device();
    const auto dtype = q.dtype();
    constexpr DLDataType fp16{kDLFloat, 16, 1}, bf16{kDLBfloat, 16, 1}, u8{kDLUInt, 8, 1};
    const bool is_bf16 = equal_dtype(dtype, bf16);
    TVM_FFI_ICHECK(is_bf16 || equal_dtype(dtype, fp16));
    const void* query = require_tensor(q, device, dtype, 4, 2);
    const void* key = require_tensor(k, device, dtype, 4, 2);
    const void* value = require_tensor(v, device, dtype, 4, 2);
    void* output = require_tensor(out, device, dtype, 4, 2);
    auto* workspace = static_cast<int8_t*>(require_tensor(scratch, device, u8, 1, 16));
    int64_t b = q.size(0), h = q.size(1), kh = k.size(1), m = q.size(2), n = k.size(2), d = q.size(3);
    TVM_FFI_ICHECK(b > 0 && b <= 65535 && h > 0 && h <= 65535 / b && kh > 0 && h % kh == 0 &&
                   m > 0 && m <= (1 << 24) && n > 0 && n <= (1 << 24) && (d == 64 || d == 128))
        << "Unsupported SM89 Sage attention shape";
    TVM_FFI_ICHECK(k.size(0) == b && k.size(3) == d && std::isfinite(float(scale)));
    for (int axis = 0; axis < 4; ++axis) {
        TVM_FFI_ICHECK(q.size(axis) == out.size(axis) && k.size(axis) == v.size(axis));
    }
    Shape shape{int(b), int(h), int(kh), int(m), int(n), int(d), round_up(m, 128),
                round_up(n, 128), (int(n) + kStatsTile - 1) / kStatsTile};
    int64_t bytes = (b * h * shape.q_pad + b * kh * shape.k_pad) * (d + 4) +
                    b * kh * d * (shape.k_pad + 8 * shape.chunks + 8);
    TVM_FFI_ICHECK(scratch.size(0) >= bytes) << "SM89 Sage attention workspace is too small";
    const DeviceGuard guard(device.device_id);
    auto stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device.device_id));
    auto run = [&]<typename T, int D>() {
        auto* q_ptr = static_cast<const T*>(query);
        auto* k_ptr = static_cast<const T*>(key);
        auto* v_ptr = static_cast<const T*>(value);
        auto* out_ptr = static_cast<T*>(output);
        if (center) launch<T, D, true>(q_ptr, k_ptr, v_ptr, out_ptr, workspace, shape, scale, causal, stream);
        else launch<T, D, false>(q_ptr, k_ptr, v_ptr, out_ptr, workspace, shape, scale, causal, stream);
    };
    if (is_bf16) {
        if (d == 128) run.template operator()<__nv_bfloat16, 128>();
        else run.template operator()<__nv_bfloat16, 64>();
    } else {
        if (d == 128) run.template operator()<__half, 128>();
        else run.template operator()<__half, 64>();
    }
}

}  // namespace
TVM_FFI_DLL_EXPORT_TYPED_FUNC(forward_out, forward_out);
}  // namespace xqt::sage_sm89
