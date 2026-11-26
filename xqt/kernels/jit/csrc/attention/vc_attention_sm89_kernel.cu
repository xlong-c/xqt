// SM89 implementation of the published ExpCast E4M3 mapping (arXiv:2609.15810).
#include "vc_attention_sm89_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cfloat>
#include <cstdint>
#include <type_traits>

namespace {

using xqt::vc_attention_sm89::Problem;
using xqt::vc_attention_sm89::ScalarKind;
constexpr int kDim = xqt::vc_attention_sm89::kHeadDim;
constexpr int kTile = 32;
constexpr int kWarps = 4;
constexpr int kThreads = 32 * kWarps;
#ifndef XQT_VC_ATTN_WARPS
#define XQT_VC_ATTN_WARPS 4
#endif
constexpr int kAttentionWarps = XQT_VC_ATTN_WARPS;
static_assert(kAttentionWarps >= 2 && kAttentionWarps <= 8);
constexpr int kAttentionThreads = 32 * kAttentionWarps;
constexpr int kQueryTile = 16 * kAttentionWarps;
constexpr int kTileBytes = kTile * kDim;
constexpr float kLog2E = 1.4426950408889634f;
#ifdef XQT_VC_LOG2_SCORE
constexpr float kScoreToLog2 = 1.f;
constexpr float kQkSoftmaxScale = (1.f / 11.313708499f) * kLog2E;
#else
constexpr float kScoreToLog2 = kLog2E;
constexpr float kQkSoftmaxScale = 1.f / 11.313708499f;
#endif
#ifdef XQT_VC_INT8_QK
constexpr bool kInt8Qk = true;
#else
constexpr bool kInt8Qk = false;
#endif
#ifndef XQT_VC_QK_CHAINS
#define XQT_VC_QK_CHAINS 2
#endif
#ifndef XQT_VC_CHANNEL_V
#define XQT_VC_CHANNEL_V 0
#endif
#ifndef XQT_VC_DIRECT_PV
#define XQT_VC_DIRECT_PV 0
#endif
constexpr bool kChannelV = XQT_VC_CHANNEL_V;
constexpr bool kDirectPv = XQT_VC_DIRECT_PV == 1;
constexpr bool kMixedPv = XQT_VC_DIRECT_PV == 3 || XQT_VC_DIRECT_PV == 4;
constexpr bool kHoistV = XQT_VC_DIRECT_PV != 0;
static_assert(!kHoistV || kChannelV);
#ifndef XQT_VC_PROB_MODE
#define XQT_VC_PROB_MODE 0
#endif
constexpr int kProbMode = XQT_VC_PROB_MODE;
#ifdef XQT_VC_PACKED_SCORE
constexpr bool kPackedScore = true;
#else
constexpr bool kPackedScore = false;
#endif
#ifndef XQT_VC_SKIP_PV_RESCALE
#define XQT_VC_SKIP_PV_RESCALE 0
#endif
#ifndef XQT_VC_PV_GROUP
#define XQT_VC_PV_GROUP 8
#endif
static_assert(XQT_VC_PV_GROUP == 2 || XQT_VC_PV_GROUP == 4 ||
              XQT_VC_PV_GROUP == 8 || XQT_VC_PV_GROUP == 16);
constexpr bool kSkipPvRescale = XQT_VC_SKIP_PV_RESCALE != 0;
#ifndef XQT_VC_ONLINE_K64
#define XQT_VC_ONLINE_K64 0
#endif
constexpr bool kOnlineK64 = XQT_VC_ONLINE_K64 != 0;
constexpr bool kParkK64 = XQT_VC_ONLINE_K64 >= 2;
constexpr bool kVectorParkK64 = XQT_VC_ONLINE_K64 >= 3;
constexpr bool kOverlapK64 = XQT_VC_ONLINE_K64 == 4;
#ifdef XQT_VC_JOIN_K64_PV
constexpr bool kJoinK64Pv = true;
#else
constexpr bool kJoinK64Pv = false;
#endif
#ifndef XQT_VC_K64_V_SCALE
#define XQT_VC_K64_V_SCALE 1
#endif
constexpr int kK64VScale = XQT_VC_K64_V_SCALE;
#ifdef XQT_VC_K64_PV_HALF
constexpr bool kK64PvHalf = true;
#else
constexpr bool kK64PvHalf = false;
#endif
#ifdef XQT_VC_GROUPED_K128_PV
constexpr bool kGroupedK128Pv = true;
#else
constexpr bool kGroupedK128Pv = false;
#endif
static_assert(XQT_VC_ONLINE_K64 >= 0 && XQT_VC_ONLINE_K64 <= 4);
static_assert(!kJoinK64Pv || (XQT_VC_ONLINE_K64 == 1 && XQT_VC_DIRECT_PV == 2));
static_assert(kK64VScale == 1 || (kJoinK64Pv && (kK64VScale == 128 || kK64VScale == 256)));
// Both Horner modes produce E4M3 codes in [0, 120] for nonpositive score deltas.
static_assert(!kK64PvHalf || (kK64VScale >= 128 && (kProbMode == 8 || kProbMode == 9)));
static_assert(!kGroupedK128Pv || (kK64PvHalf && kK64VScale == 256));
#ifdef XQT_VC_INTERLEAVE_K64_LOADS
constexpr bool kInterleaveK64Loads = true;
#else
constexpr bool kInterleaveK64Loads = false;
#endif
static_assert(!kInterleaveK64Loads || (kJoinK64Pv && !kGroupedK128Pv));
#ifdef XQT_VC_TENSOR_DENOMINATOR
constexpr bool kTensorDenominator = true;
#else
constexpr bool kTensorDenominator = false;
#endif
#if defined(XQT_VC_TENSOR_DENOMINATOR) && (defined(XQT_VC_DEN_TREE) || defined(XQT_VC_LATE_DENOMINATOR))
#error "The tensor denominator uses its own complete row reduction"
#endif
#ifdef XQT_VC_K64_FOLD_DENOMINATOR
constexpr bool kK64FoldDenominator = true;
static_assert(kJoinK64Pv && !kTensorDenominator);
#else
constexpr bool kK64FoldDenominator = false;
#endif
#ifdef XQT_VC_REGISTER_PV_PROBABILITY
constexpr bool kRegisterPvProbability = true;
static_assert(kJoinK64Pv);
#else
constexpr bool kRegisterPvProbability = false;
#endif
static_assert(kProbMode >= 0 && kProbMode <= 9);
#ifdef XQT_VC_EXPCAST_ROUND_NORMAL
static_assert(kProbMode == 9 && kRegisterPvProbability);
#ifndef XQT_VC_EXPCAST_PACK4
#error "Normal-range ExpCast rounding requires the four-code packer"
#endif
#endif
static_assert(!kPackedScore || (!kOnlineK64 && kProbMode == 8 && kInt8Qk && kHoistV));
#if defined(XQT_VC_PACKED_SCORE) && (!defined(XQT_VC_LOG2_SCORE) || defined(XQT_VC_PV_SMALL_PROB))
#error "Packed scores require log2 scores and unscaled Horner ExpCast"
#endif
constexpr int kQkChains = XQT_VC_QK_CHAINS;
static_assert(kQkChains == 1 || kQkChains == 2 || kQkChains == 4);

int tiles(int length, int tile_size) { return (length + tile_size - 1) / tile_size; }

#ifndef XQT_VC_TOKEN_Q
#define XQT_VC_TOKEN_Q 0
#endif
constexpr bool kTokenQ = XQT_VC_TOKEN_Q != 0;
#ifndef XQT_VC_TOKEN_K
#define XQT_VC_TOKEN_K 0
#endif
static_assert((XQT_VC_TOKEN_K >= 0 && XQT_VC_TOKEN_K <= 2) ||
              XQT_VC_TOKEN_K == 4 || XQT_VC_TOKEN_K == 8 || XQT_VC_TOKEN_K == 16);
constexpr int kKScaleGroup = XQT_VC_TOKEN_K > 1 ? XQT_VC_TOKEN_K : 1;
constexpr bool kTokenK = XQT_VC_TOKEN_K != 0;
static_assert(!(kTokenQ || kTokenK) || kInt8Qk);
#ifdef XQT_VC_DEFER_Q_SCALE
constexpr bool kDeferQScale = true;
#else
constexpr bool kDeferQScale = false;
#endif
static_assert(!kDeferQScale || (kTokenQ && kTokenK && kProbMode == 8 && !kPackedScore));
#if defined(XQT_VC_DEFER_Q_SCALE) && !defined(XQT_VC_LOG2_SCORE)
#error "Deferred Q scale expects log2 scores"
#endif

#ifndef XQT_VC_KV_SPLITS
#define XQT_VC_KV_SPLITS 1
#endif
constexpr int kKvSplits = XQT_VC_KV_SPLITS;
static_assert(kKvSplits == 1 || kKvSplits == 2 || kKvSplits == 4 ||
              kKvSplits == 8 || kKvSplits == 16 || kKvSplits == 32);
static_assert(kKvSplits == 1 || (kHoistV && !kOnlineK64));

bool use_split_kv(Problem p) {
    return kKvSplits > 1 && p.q_len >= 1024 && p.kv_len >= 1024;
}

struct Workspace {
    uint32_t *q, *k, *v;
    float *q_scale, *k_scale, *v_scale, *v_mean;
    float *v_amax, *v_channel_scale;
    float* split_results;
    size_t bytes;
};

Workspace workspace(uint8_t* ptr, Problem p, bool smooth) {
    const size_t nq = size_t(p.batch) * p.q_heads * tiles(p.q_len, kTile);
    const size_t nk = size_t(p.batch) * p.kv_heads * tiles(p.kv_len, kTile);
    const size_t q_bytes = nq * kTileBytes;
    const size_t k_bytes = nk * kTileBytes;
    const size_t data_bytes = q_bytes + 2 * k_bytes;
    const size_t q_scales = nq * (kTokenQ ? kTile : 1);
    const size_t k_scales = nk * (kTokenK ? kTile / kKScaleGroup : 1);
    const size_t original_scales = q_scales + k_scales + nk + (smooth ? nk * kDim : 0);
    const size_t extra_scales = kChannelV ? (nk + size_t(p.batch) * p.kv_heads) * kDim : 0;
    const size_t split_entries = use_split_kv(p) && !smooth
        ? size_t(kKvSplits) * p.batch * p.q_heads * p.q_len * (kDim + 2) : 0;
    const size_t bytes = data_bytes + (original_scales + extra_scales + split_entries) * sizeof(float);
    if (!ptr) return {.bytes = bytes};
    auto* scales = reinterpret_cast<float*>(ptr + data_bytes);
    return {
        reinterpret_cast<uint32_t*>(ptr),
        reinterpret_cast<uint32_t*>(ptr + q_bytes),
        reinterpret_cast<uint32_t*>(ptr + q_bytes + k_bytes),
        scales, scales + q_scales, scales + q_scales + k_scales, smooth ? scales + q_scales + k_scales + nk : nullptr,
        kChannelV ? scales + original_scales : nullptr,
        kChannelV ? scales + original_scales + nk * kDim : nullptr,
        split_entries ? scales + original_scales + extra_scales : nullptr, bytes,
    };
}

__device__ float fp32(__half x) { return __half2float(x); }
__device__ float fp32(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ T from_float(float x) {
    if constexpr (std::is_same_v<T, __half>) return __float2half_rn(x);
    else return __float2bfloat16_rn(x);
}

__device__ uint32_t pack_e4m3(float a, float b, float c, float d, float inv) {
    uint32_t lo = __nv_cvt_float2_to_fp8x2({a * inv, b * inv}, __NV_SATFINITE, __NV_E4M3);
    uint32_t hi = __nv_cvt_float2_to_fp8x2({c * inv, d * inv}, __NV_SATFINITE, __NV_E4M3);
    return lo | (hi << 16);
}

template <bool Int8 = false>
__device__ float block_amax(float local, float* reduction) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    for (int skip = 16; skip > 0; skip /= 2) {
        local = fmaxf(local, __shfl_xor_sync(0xffffffff, local, skip));
    }
    if (lane == 0) reduction[warp] = local;
    __syncthreads();
    float maximum = 0.f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) maximum = fmaxf(maximum, reduction[w]);
    return fmaxf(maximum / (Int8 ? 127.f : 448.f), 1.e-30f);
}

#ifndef XQT_VC_PAIR_K
#define XQT_VC_PAIR_K 0
#endif
constexpr bool kPairK = XQT_VC_PAIR_K != 0;
#ifdef XQT_VC_MATRIX_K
constexpr bool kMatrixK = true;
#else
constexpr bool kMatrixK = false;
#endif
static_assert(!kMatrixK || (!kPairK && kInt8Qk && kQkChains == 2));
#ifdef XQT_VC_PREPACK_MATRIX_K
constexpr bool kPrepackMatrixK = true;
static_assert(kMatrixK);
#else
constexpr bool kPrepackMatrixK = false;
#endif
#ifdef XQT_VC_WIDE_PAIR_K
constexpr bool kWidePairK = true;
static_assert(kPairK);
#else
constexpr bool kWidePairK = false;
#endif
static_assert(!kPairK || kInt8Qk);

template <typename T, bool Int8, bool PairK, bool TokenScale, int ScaleGroup, bool Prepack = false>
__device__ void quantize_qk_tile(const T* src, uint32_t* codes, float* scales, int length,
                                int tile, int tile_count, float* reduction, float* token_maxima) {
    const int t = threadIdx.x;
    const int start = tile * kTile;
    const size_t block = size_t(blockIdx.y) * tile_count + tile;
    const T* head = src + size_t(blockIdx.y) * length * kDim;
    constexpr int kGroups = kTileBytes / 4 / kThreads;
    float values[kGroups][4];
    float maximum = 0.f;
    #pragma unroll
    for (int group = 0; group < kGroups; ++group) {
        const int offset = (group * kThreads + t) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x = start + offset / kDim < length
                ? fp32(head[size_t(start) * kDim + offset + j]) : 0.f;
            values[group][j] = x;
            maximum = fmaxf(maximum, fabsf(x));
        }
    }
    if constexpr (ScaleGroup > 1) {
        static_assert(TokenScale && Int8 && kTile % ScaleGroup == 0);
        #pragma unroll
        for (int group = 0; group < kGroups; ++group) {
            const auto& row = values[group];
            float amax = fmaxf(fmaxf(fabsf(row[0]), fabsf(row[1])),
                               fmaxf(fabsf(row[2]), fabsf(row[3])));
            #pragma unroll
            for (int skip = 16; skip > 0; skip /= 2) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, skip));
            }
            if (t % 32 == 0) token_maxima[group * kWarps + t / 32] = amax;
        }
        __syncthreads();
    }
    float inv = 0.f;
    if constexpr (!TokenScale) {
        const float scale = block_amax<Int8>(maximum, reduction);
        if (t == 0) scales[block] = scale;
        inv = __frcp_rn(scale);
    }
    #pragma unroll
    for (int group = 0; group < kGroups; ++group) {
        const auto& row = values[group];
        if constexpr (ScaleGroup > 1) {
            const int key = group * kWarps + t / 32;
            const int scale_group = key / ScaleGroup;
            float amax = 0.f;
            #pragma unroll
            for (int j = 0; j < ScaleGroup; ++j) {
                amax = fmaxf(amax, token_maxima[scale_group * ScaleGroup + j]);
            }
            const float scale = fmaxf(amax / 127.f, 1.e-30f);
            if (key % ScaleGroup == 0 && t % 32 == 0) {
                scales[block * (kTile / ScaleGroup) + scale_group] = scale;
            }
            inv = __frcp_rn(scale);
        } else if constexpr (TokenScale) {
            static_assert(Int8 && kDim == 32 * 4);
            float amax = fmaxf(fmaxf(fabsf(row[0]), fabsf(row[1])),
                               fmaxf(fabsf(row[2]), fabsf(row[3])));
            #pragma unroll
            for (int skip = 16; skip > 0; skip /= 2) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, skip));
            }
            const float scale = fmaxf(amax / 127.f, 1.e-30f);
            if (t % 32 == 0) scales[block * kTile + group * kWarps + t / 32] = scale;
            inv = __frcp_rn(scale);
        }
        uint32_t packed;
        if constexpr (Int8) {
            const int a = max(-127, min(127, __float2int_rn(row[0] * inv)));
            const int b = max(-127, min(127, __float2int_rn(row[1] * inv)));
            const int c = max(-127, min(127, __float2int_rn(row[2] * inv)));
            const int d = max(-127, min(127, __float2int_rn(row[3] * inv)));
            packed = uint32_t(uint8_t(a)) | (uint32_t(uint8_t(b)) << 8) |
                     (uint32_t(uint8_t(c)) << 16) | (uint32_t(uint8_t(d)) << 24);
        } else {
            packed = pack_e4m3(row[0], row[1], row[2], row[3], inv);
        }
        const int word = group * kThreads + t;
        // Interleave the two B operands of each lane within each eight-word group.
        const int index = PairK ? (word & ~7) + 2 * (word & 3) + ((word >> 2) & 1) : word;
        const int wide_index = (word & ~15) + 4 * (word & 3) + ((word >> 2) & 3);
        if constexpr (Prepack) {
            // Store each 16-byte sector at its final shared-memory offset.
            const int row = word / (kDim / 4);
            codes[block * (kTileBytes / 4) + (word ^ ((row % 8) * 4))] = packed;
        } else {
            codes[block * (kTileBytes / 4) + (PairK && kWidePairK ? wide_index : index)] = packed;
        }
    }
}

template <typename T, bool Int8 = kInt8Qk, bool PairK = false, bool TokenScale = false,
          int ScaleGroup = 1, bool Prepack = false>
__global__ void quantize_qk(const T* src, uint32_t* codes, float* scales, int length) {
    __shared__ float reduction[kWarps];
    __shared__ float token_maxima[ScaleGroup > 1 ? kTile : 1];
    quantize_qk_tile<T, Int8, PairK, TokenScale, ScaleGroup, Prepack>(
        src, codes, scales, length, blockIdx.x, gridDim.x, reduction, token_maxima);
}

#ifdef XQT_VC_FUSED_QK_PREPARE
template <typename T>
__global__ void quantize_q_and_k(const T* q, const T* k, Workspace data, Problem p, int qt, int kt) {
    __shared__ float reduction[kWarps];
    __shared__ float token_maxima[kKScaleGroup > 1 ? kTile : 1];
    const int tile = blockIdx.x;
    if (tile < qt) {
        quantize_qk_tile<T, kInt8Qk, false, kTokenQ, 1>(
            q, data.q, data.q_scale, p.q_len, tile, qt, reduction, token_maxima);
    } else {
        quantize_qk_tile<T, kInt8Qk, kPairK, kTokenK, kKScaleGroup, kPrepackMatrixK>(
            k, data.k, data.k_scale, p.kv_len, tile - qt, kt, reduction, token_maxima);
    }
}
#endif

template <typename T, bool Smooth, bool MatrixV = false>
__global__ void quantize_v(const T* src, uint32_t* codes, float* scales, float* means, int length, const float* channel_scales = nullptr) {
    __shared__ float reduction[kWarps];
    const int channel = threadIdx.x;
    const int start = blockIdx.x * kTile;
    const int valid = min(kTile, length - start);
    const size_t block = size_t(blockIdx.y) * gridDim.x + blockIdx.x;
    const T* tile = src + (size_t(blockIdx.y) * length + start) * kDim + channel;
    float values[kTile];
    float mean = 0.f;
    #pragma unroll
    for (int i = 0; i < kTile; ++i) {
        values[i] = i < valid ? fp32(tile[i * kDim]) : 0.f;
        if constexpr (Smooth) mean += values[i];
    }
    if constexpr (Smooth) {
        mean /= valid;
        means[block * kDim + channel] = mean;
    }
    float maximum = 0.f;
    #pragma unroll
    for (int i = 0; i < kTile; ++i) {
        if constexpr (Smooth) values[i] = i < valid ? values[i] - mean : 0.f;
        maximum = fmaxf(maximum, fabsf(values[i]));
    }
    float scale;
    if constexpr (kChannelV && !Smooth) {
        scale = channel_scales[size_t(blockIdx.y) * kDim + channel];
    } else {
        scale = block_amax(maximum, reduction);
        if (channel == 0) scales[block] = scale;
    }
    const float inv = __frcp_rn(scale);
    // Planes of four key positions, contiguous across channels, for PV's B fragment.
    #pragma unroll
    for (int i = 0; i < kTile / 4; ++i) {
        // Matrix layout: two aligned 16-byte rows per channel, one per K half.
        const int index = MatrixV ? (channel / 8) * 64 + (i / 4) * 32 + (channel % 8) * 4 + i % 4
                                  : i * kDim + channel;
        if constexpr (MatrixV && kRegisterPvProbability) {
            // Keep each score lane's two adjacent pairs in the same PV fragment.
            const int first = (i / 4) * 16 + (i % 4) * 2;
            codes[block * (kTileBytes / 4) + index] = pack_e4m3(
                values[first], values[first + 1], values[first + 8], values[first + 9], inv);
        } else {
            codes[block * (kTileBytes / 4) + index] = pack_e4m3(
                values[4 * i], values[4 * i + 1], values[4 * i + 2], values[4 * i + 3], inv);
        }
    }
}

template <typename T>
__global__ void v_channel_amax(const T* src, float* maxima, int length) {
    const int channel = threadIdx.x;
    const int start = blockIdx.x * kTile;
    const size_t block = size_t(blockIdx.y) * gridDim.x + blockIdx.x;
    const T* tile = src + (size_t(blockIdx.y) * length + start) * kDim + channel;
    float maximum = 0.f;
    #pragma unroll
    for (int i = 0; i < kTile; ++i) {
        if (start + i < length) maximum = fmaxf(maximum, fabsf(fp32(tile[i * kDim])));
    }
    maxima[block * kDim + channel] = maximum;
}

__global__ void reduce_v_channel(const float* maxima, float* scales, int tile_count) {
    __shared__ float reduction[kWarps];
    const int channel = blockIdx.x % kDim;
    const int head = blockIdx.x / kDim;
    float maximum = 0.f;
    for (int tile = threadIdx.x; tile < tile_count; tile += kThreads) {
        maximum = fmaxf(maximum, maxima[(size_t(head) * tile_count + tile) * kDim + channel]);
    }
    const float scale = block_amax(maximum, reduction);
    if (threadIdx.x == 0) scales[blockIdx.x] = scale * kK64VScale;
}

template <typename T, bool Smooth, bool MatrixV = false>
void prepare_v(const T* src, Workspace data, Problem p, cudaStream_t stream) {
    const int count = tiles(p.kv_len, kTile);
    const dim3 grid(count, p.batch * p.kv_heads);
    const float* scales = nullptr;
    if constexpr (kChannelV && !Smooth) {
        v_channel_amax<<<grid, kThreads, 0, stream>>>(src, data.v_amax, p.kv_len);
        reduce_v_channel<<<p.batch * p.kv_heads * kDim, kThreads, 0, stream>>>(
            data.v_amax, data.v_channel_scale, count);
        scales = data.v_channel_scale;
    }
    quantize_v<T, Smooth, MatrixV><<<grid, kThreads, 0, stream>>>(
        src, data.v, data.v_scale, data.v_mean, p.kv_len, scales);
}

struct AFragment { uint32_t a0, a1, a2, a3; };
__device__ uint32_t probability_word(uint16_t lo, uint16_t hi) {
    uint32_t word;
    asm("mov.b32 %0, {%1,%2};" : "=r"(word) : "h"(lo), "h"(hi));
    return word;
}
struct Accumulator { float x0, x1, x2, x3; };
struct HalfAccumulator { uint32_t row0, row1; };

__device__ void mma(Accumulator& c, AFragment a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x0), "+f"(c.x1), "+f"(c.x2), "+f"(c.x3)
        : "r"(a.a0), "r"(a.a1), "r"(a.a2), "r"(a.a3), "r"(b0), "r"(b1));
}

__device__ void mma(HalfAccumulator& c, AFragment a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(c.row0), "+r"(c.row1)
        : "r"(a.a0), "r"(a.a1), "r"(a.a2), "r"(a.a3), "r"(b0), "r"(b1));
}

__device__ Accumulator unpack(HalfAccumulator c) {
    const __half2_raw low_bits{uint16_t(c.row0), uint16_t(c.row0 >> 16)};
    const __half2_raw high_bits{uint16_t(c.row1), uint16_t(c.row1 >> 16)};
    const float2 low = __half22float2(__half2(low_bits));
    const float2 high = __half22float2(__half2(high_bits));
    return {low.x, low.y, high.x, high.y};
}

__device__ Accumulator unpack(Accumulator c) { return c; }

__device__ uint32_t scale_half_pair(uint32_t bits, __half2 scale) {
    const __half2_raw input{uint16_t(bits), uint16_t(bits >> 16)};
    const __half2_raw result = __hmul2(__half2(input), scale);
    return uint32_t(result.x) | (uint32_t(result.y) << 16);
}

#ifdef XQT_VC_PV_FP16
__device__ void mma_pv_half(Accumulator& c, AFragment a, uint32_t b0, uint32_t b1) {
    HalfAccumulator tmp{};
    mma(tmp, a, b0, b1);
    c = unpack(tmp);
}
#endif

struct IntAccumulator { int32_t x0, x1, x2, x3; };
using QkAccumulator = std::conditional_t<kInt8Qk, IntAccumulator, Accumulator>;

__device__ void mma_qk(Accumulator& c, AFragment a, uint32_t b0, uint32_t b1) {
    mma(c, a, b0, b1);
}

__device__ void mma_qk(IntAccumulator& c, AFragment a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c.x0), "+r"(c.x1), "+r"(c.x2), "+r"(c.x3)
        : "r"(a.a0), "r"(a.a1), "r"(a.a2), "r"(a.a3), "r"(b0), "r"(b1));
}

__device__ float max4(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 1));
    return fmaxf(x, __shfl_xor_sync(0xffffffff, x, 2));
}

__device__ float sum4(float x) {
    x += __shfl_xor_sync(0xffffffff, x, 1);
    return x + __shfl_xor_sync(0xffffffff, x, 2);
}

struct PackedScore {
    __half2 col0, col1;
};

__device__ __half2 expcast_half2_code(__half2 delta) {
    const __half2 x = __hmax2(delta, __float2half2_rn(kProbMode == 9 ? -15.f : -16.f));
    const __half2 f = __hsub2(x, h2floor(x));
    const __half2 affine = __hfma2(__float2half2_rn(8.f), x, __float2half2_rn(120.f));
    if constexpr (kProbMode >= 8) {
        const __half2 correction = __hfma2(__float2half2_rn(2.5f), f, __float2half2_rn(-2.5f));
        return __hfma2(f, correction, affine);
    } else {
        const __half2 curvature = __hmul2(f, __hsub2(__float2half2_rn(1.f), f));
        return __hfma2(__float2half2_rn(-2.5f), curvature, affine);
    }
}

__device__ uint32_t expcast_subnormal_bits(__half2 code) {
    // Preserve binary16 subnormals so their fraction bits carry the E4M3 code.
    const __half2_raw bits = code;
    const uint32_t packed = uint32_t(bits.x) | (uint32_t(bits.y) << 16);
    const uint32_t subnormal_unit = 0x00010001u;
    uint32_t codes;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(codes) : "r"(packed), "r"(subnormal_unit));
    return codes;
}

template <bool BoundedScore, bool DeferQScale = false>
__device__ uint16_t expcast_pair(float a, float b, float row_max, float q_scale = 1.f) {
    if constexpr (kProbMode == 1) {
        // Diagnostic reference: use the same E4M3 PV, without affine coding.
        const float lo = exp2f(fmaxf(-CUDART_INF_F, a - row_max) * kScoreToLog2) * 256.f;
        const float hi = exp2f(fmaxf(-CUDART_INF_F, b - row_max) * kScoreToLog2) * 256.f;
        return __nv_cvt_float2_to_fp8x2({lo, hi}, __NV_SATFINITE, __NV_E4M3);
    }
    if constexpr (BoundedScore || kProbMode >= 3) {
        // A binary16 subnormal has spacing 2^-24. Scale the code by this
        // exact power of two, so its binary16 bit pattern rounds to the
        // same nearest-even integer code. The maximum code is 120, well
        // below the first normal binary16 encoding (1024).
        constexpr float unit = 0x1p-24f;
        const auto encode = [](float delta) {
            if constexpr (kProbMode == 3) {
                const float x = fmaxf(-16.f, delta * kScoreToLog2);
                const float f = x - floorf(x);
                return (fmaf(8.f, x, 120.f) - 2.5f * (f * (1.f - f))) * unit;
            } else {
                return fmaf((8.f * kScoreToLog2) * unit, delta, 119.65f * unit);
            }
        };
        uint32_t codes;
        if constexpr (kProbMode >= 4) {
            const auto delta = DeferQScale
                ? __floats2half2_rn(fmaf(a, q_scale, -row_max), fmaf(b, q_scale, -row_max))
                : __float22half2_rn({(a - row_max) * kScoreToLog2, (b - row_max) * kScoreToLog2});
            const auto code = expcast_half2_code(delta);
            if constexpr (kProbMode >= 5) {
                codes = expcast_subnormal_bits(code);
            } else {
                const float2 wide = __half22float2(code);
                asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(codes) : "f"(wide.x * unit), "f"(wide.y * unit));
            }
        } else {
            const float lo = encode(a - row_max);
            const float hi = encode(b - row_max);
            asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(codes) : "f"(lo), "f"(hi));
        }
        // No .ftz: the subnormal bits are the result. No .NaN: a NaN
        // must map to zero just as in the scalar fmaxf path.
        const uint32_t zero = 0;
        if constexpr (kProbMode != 9) {
            asm("max.f16x2 %0, %0, %1;" : "+r"(codes) : "r"(zero));
        }
        const uint16_t pair = uint16_t(__byte_perm(codes, 0u, 0x4420));
#ifdef XQT_VC_PV_SMALL_PROB
        // 32 * 4 * 448 = 57344, below FP16 overflow even for all same-sign products.
        const __half2 decoded = __nv_cvt_fp8x2_to_halfraw2(pair, __NV_E4M3);
        return __nv_cvt_halfraw2_to_fp8x2(__hmul2(decoded, __float2half2_rn(0x1p-6f)), __NV_SATFINITE, __NV_E4M3);
#else
        return pair;
#endif
    }

    // Eq. (5) of the Open-VC report. The lower clamp also maps -inf to zero.
    const float lo = fminf(120.f, fmaxf(0.f, fmaf(8.f * kScoreToLog2, a - row_max, 119.65f)));
    const float hi = fminf(120.f, fmaxf(0.f, fmaf(8.f * kScoreToLog2, b - row_max, 119.65f)));
    return uint16_t(__float2uint_rn(lo) | (__float2uint_rn(hi) << 8));
}

#ifdef XQT_VC_EXPCAST_PACK4
__device__ uint32_t expcast_unpacked_horner_pair(float a, float b, float row_max) {
    const auto delta = __float22half2_rn({a - row_max, b - row_max});
    const __half2 code = expcast_half2_code(delta);
#ifdef XQT_VC_EXPCAST_ROUND_NORMAL
    // Binary16 spacing is one at 1024. For codes in [0, 120], the
    // nearest-even integer is the low byte of RN(1024 + code).
    const __half2_raw rounded = __hadd2_rn(code, __float2half2_rn(1024.f));
    return uint32_t(rounded.x) | (uint32_t(rounded.y) << 16);
#else
    uint32_t codes = expcast_subnormal_bits(code);
    if constexpr (kProbMode != 9) {
        asm("max.f16x2 %0, %0, %1;" : "+r"(codes) : "r"(0u));
    }
    return codes;
#endif
}
#endif

__device__ uint32_t expcast_packed_scores(PackedScore scores, __half2 peak) {
    const auto lower = __float2half2_rn(0.f);
    const auto encode = [=](__half2 column) {
        const auto code = expcast_half2_code(__hsub2(column, peak));
        const auto bits = expcast_subnormal_bits(code);
        const __half2_raw decoded{uint16_t(bits), uint16_t(bits >> 16)};
        const __half2_raw clamped = __hmax2(__half2(decoded), lower);
        return uint32_t(clamped.x) | (uint32_t(clamped.y) << 16);
    };
    // Gather two E4M3 bytes for row 0, followed by two bytes for row 1.
    return __byte_perm(encode(scores.col0), encode(scores.col1), 0x6240);
}

__device__ float decode_sum(uint16_t pair) {
    const __half2 decoded = __nv_cvt_fp8x2_to_halfraw2(pair, __NV_E4M3);
    if constexpr (kProbMode == 2 || kProbMode == 6) {
        // Only the local pair add is FP16; the running denominator stays FP32.
        return __half2float(__hadd(__low2half(decoded), __high2half(decoded)));
    }
    const float2 x = __half22float2(decoded);
    return x.x + x.y;
}

constexpr int kDWords = kDim / 4;
constexpr int kVStride = kDim + 8;

struct alignas(16) KvStage {
#ifdef XQT_VC_STAGE_K_SCALE
    alignas(16) float k_scales[kTile / kKScaleGroup];
    static_assert(kTokenQ && kTokenK && (kTile / kKScaleGroup) % 4 == 0);
#endif
    uint32_t key[kTile][kDWords];
    union {
        uint32_t value[kTile / 4][kVStride];
        uint4 matrix_v[kTileBytes / 16];
    };
};

__device__ __forceinline__ int wide_k_swizzle(int row) {
#ifdef XQT_VC_WIDE_K_BANK_SWIZZLE
    // Adjacent four-lane groups access opposite halves of the 32 banks.
    return ((row & 1) << 2) | ((row >> 1) & 3);
#else
    return row & 7;
#endif
}

__device__ __forceinline__ void copy_async_16(void* shared, const void* global) {
    const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(shared));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(global) : "memory");
}

template <bool MatrixV, bool LoadK = true, bool LoadV = true, bool Commit = true>
__device__ __forceinline__ void prefetch_kv(KvStage& stage, Workspace data, size_t block) {
    const auto* keys = reinterpret_cast<const uint4*>(data.k + block * kTile * kDWords);
    const auto* values = reinterpret_cast<const uint4*>(data.v + block * (kTile / 4) * kDim);
    #pragma unroll
    for (int i = threadIdx.x; i < kTileBytes / 16; i += kAttentionThreads) {
        const int kr = i / (kDim / 16), kc = i % (kDim / 16);
        const int vp = i / (kDim / 4), vc = i % (kDim / 4);
        const int swizzle = MatrixV && kWidePairK ? wide_k_swizzle(kr) :
            (MatrixV && kPairK ? 2 * (kr % 4) : kr % 8);
        if constexpr (LoadK) {
            const int sector = MatrixV && kPrepackMatrixK ? kc : kc ^ swizzle;
            copy_async_16(stage.key[kr] + 4 * sector, keys + i);
        }
        if constexpr (LoadV) {
            if constexpr (MatrixV) copy_async_16(stage.matrix_v + i, values + i);
            else copy_async_16(stage.value[vp] + 4 * vc, values + i);
        }
    }
#ifdef XQT_VC_STAGE_K_SCALE
    if constexpr (MatrixV && LoadK) {
        constexpr int scale_count = kTile / kKScaleGroup;
        if (threadIdx.x < scale_count / 4) {
            const int offset = 4 * threadIdx.x;
            copy_async_16(stage.k_scales + offset, data.k_scale + block * scale_count + offset);
        }
    }
#endif
    if constexpr (Commit) asm volatile("cp.async.commit_group;" ::: "memory");
}

#ifndef XQT_VC_CTA_HEAD_GROUP
#define XQT_VC_CTA_HEAD_GROUP 0
#endif
constexpr unsigned kHeadGroup = XQT_VC_CTA_HEAD_GROUP;
static_assert(kHeadGroup == 0 || kHeadGroup == 1 || kHeadGroup == 16);

template <typename T, bool Causal, bool Smooth, bool FullTiles, bool InterleaveQk = false,
          bool SeparateTail = false, bool MatrixV = false, bool SplitKv = false>
__global__
#ifdef XQT_VC_ATTN_MAX_REGISTERS
__maxnreg__(XQT_VC_ATTN_MAX_REGISTERS)
#endif
void attention(Workspace data, T* output, Problem p, int q_tiles, int kv_tiles) {
    static_assert(!InterleaveQk || (FullTiles && !Causal && !Smooth));
    static_assert(!SeparateTail || InterleaveQk);
    static_assert(!MatrixV || SeparateTail);
    static_assert(!SplitKv || MatrixV);
    __shared__ KvStage stages[2];
    alignas(16) __shared__ uint32_t probability[kAttentionWarps][16][kTile / 4];
    const int t = threadIdx.x;
    const int warp = t / 32;
    const int group = (t % 32) / 4;
    const int lane = t % 4;
    int q_head = blockIdx.y;
    int q_block_idx = blockIdx.x;
    if constexpr (MatrixV && kHeadGroup != 0) {
        // Group neighboring query blocks before rotating to the next head.
        if (p.q_len <= 65535 * kQueryTile) {
            q_head = blockIdx.x / kHeadGroup;
            q_block_idx = blockIdx.y * kHeadGroup + blockIdx.x % kHeadGroup;
            if (size_t(q_block_idx) * kQueryTile >= size_t(p.q_len)) return;
        }
    }
    const int kv_head = q_head / p.q_heads * p.kv_heads + (q_head % p.q_heads) / (p.q_heads / p.kv_heads);
    const int warp_start = q_block_idx * kQueryTile + warp * 16;
    const int row0 = warp_start + group;
    const int row1 = row0 + 8;
    const int qt = warp_start / kTile;
    const bool active = warp_start < p.q_len;
    const size_t q_block = size_t(q_head) * q_tiles + qt;
    const int row_in_tile = row0 % kTile;
    const size_t qs = kTokenQ ? q_block * kTile + row_in_tile : q_block;
    const float q_scale = active ? data.q_scale[qs] : 0.f;
    const float q_scale1 = kTokenQ && active ? data.q_scale[qs + 8] : q_scale;
    constexpr bool defer_q_scale = MatrixV && kDeferQScale;
    const float q_factor0 = q_scale * kQkSoftmaxScale;
    const float q_factor1 = q_scale1 * kQkSoftmaxScale;
    AFragment query[kDim / 32]{};
    if (active) {
        const uint32_t* q0 = data.q + (q_block * kTile + row_in_tile) * kDWords;
        const uint32_t* q1 = q0 + 8 * kDWords;
        #pragma unroll
        for (int d = 0; d < kDim / 32; ++d) {
            const int i = 8 * d + lane;
            query[d] = {q0[i], q1[i], q0[i + 4], q1[i + 4]};
        }
    }

    float max0 = -CUDART_INF_F, max1 = -CUDART_INF_F;
    float sum0 = 0.f, sum1 = 0.f;
    Accumulator result[kDim / 8]{};
    const int first = SplitKv ? int(size_t(blockIdx.z) * kv_tiles / kKvSplits) : 0;
    const int last = SplitKv ? int((size_t(blockIdx.z) + 1) * kv_tiles / kKvSplits)
        : (Causal ? min(kv_tiles, (int(blockIdx.x + 1) * kQueryTile + kTile - 1) / kTile) : kv_tiles);
    const size_t kv_base = size_t(kv_head) * kv_tiles;
    constexpr bool kPack = MatrixV && kPackedScore;
    using Score = std::conditional_t<kPack, PackedScore, Accumulator>;
    auto compute_scores = [&]<bool MaskTail>(int tile, const KvStage& stage,
                                                  Score (&scores)[kTile / 8],
                                                  float& peak0, float& peak1) {
        constexpr bool kSkipBounds = FullTiles && !MaskTail;
        const size_t kb = kv_base + tile;
        QkAccumulator raw[kTile / 8];
        const float k_scale = kTokenK ? 1.f : data.k_scale[kb];
        const float qk_scale = (q_scale * k_scale) * kQkSoftmaxScale;
        const float qk_scale1 = kTokenQ ? (q_scale1 * k_scale) * kQkSoftmaxScale : qk_scale;

        if constexpr (MatrixV && kMatrixK) {
            // Load two adjacent 8-key MMA B fragments. Each 8x8 halfword
            // plane holds a 16-byte slice of the original contiguous K row.
            const int matrix_lane = t % 32;
            #pragma unroll
            for (int n = 0; n < kTile / 8; n += 2) {
                raw[n] = {};
                raw[n + 1] = {};
                const int r = n * 8 + (matrix_lane / 16) * 8 + matrix_lane % 8;
                #pragma unroll
                for (int d = 0; d < kDim / 32; ++d) {
                    const int c = (2 * d + ((matrix_lane / 8) % 2)) ^ (r % 8);
                    const auto address = static_cast<uint32_t>(__cvta_generic_to_shared(stage.key[r] + 4 * c));
                    uint32_t a, b, c0, d0;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(a), "=r"(b), "=r"(c0), "=r"(d0) : "r"(address) : "memory");
                    mma_qk(raw[n], query[d], a, b);
                    mma_qk(raw[n + 1], query[d], c0, d0);
                }
            }
        } else if constexpr (MatrixV) {
            // Interleave independent QK chains while preserving each dot product's order.
            #pragma unroll
            for (int start = 0; start < kTile / 8; start += kQkChains) {
                #pragma unroll
                for (int n = start; n < start + kQkChains; ++n) raw[n] = {};
                #pragma unroll
                for (int d = 0; d < kDim / 32; d += kWidePairK ? 2 : 1) {
                    #pragma unroll
                    for (int n = start; n < start + kQkChains; ++n) {
                        const int row = n * 8 + group;
                        const int loc = 8 * d + lane;
                        if constexpr (kWidePairK) {
                            const int word = (8 * d + 4 * lane) ^ (4 * wide_k_swizzle(group));
                            const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(stage.key[row] + word));
                            uint32_t a, b, c, e;
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                         : "=r"(a), "=r"(b), "=r"(c), "=r"(e) : "r"(addr) : "memory");
                            mma_qk(raw[n], query[d], a, b);
                            mma_qk(raw[n], query[d + 1], c, e);
                        } else if constexpr (kPairK) {
                            const int word = (8 * d ^ (8 * (group % 4))) + 2 * lane;
                            const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(stage.key[row] + word));
                            uint32_t lo, hi;
                            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                                         : "=r"(lo), "=r"(hi) : "r"(addr) : "memory");
                            mma_qk(raw[n], query[d], lo, hi);
                        } else {
                            mma_qk(raw[n], query[d], stage.key[row][loc ^ (group * 4)],
                                stage.key[row][(loc + 4) ^ (group * 4)]);
                        }
                    }
                }
            }
        } else if constexpr (InterleaveQk) {
            // Keep four independent accumulators in flight. Each fragment
            // still accumulates its head-dimension slices in the same order.
            #pragma unroll
            for (int n = 0; n < kTile / 8; ++n) raw[n] = {};
            #pragma unroll
            for (int d = 0; d < kDim / 32; ++d) {
                #pragma unroll
                for (int n = 0; n < kTile / 8; ++n) {
                    const int row = n * 8 + group;
                    const int loc = 8 * d + lane;
                    mma_qk(raw[n], query[d], stage.key[row][loc ^ (group * 4)],
                        stage.key[row][(loc + 4) ^ (group * 4)]);
                }
            }
        }
        __half2 packed_peak = __float2half2_rn(-CUDART_INF_F);
        #pragma unroll
        for (int n = 0; n < kTile / 8; ++n) {
            QkAccumulator acc{};
            if constexpr (InterleaveQk) {
                acc = raw[n];
            } else {
                const int row = n * 8 + group;
                const int swizzle = (row % 8) * 4;
                #pragma unroll
                for (int d = 0; d < kDim / 32; ++d) {
                    const int loc = 8 * d + lane;
                    mma_qk(acc, query[d], stage.key[row][loc ^ swizzle],
                        stage.key[row][(loc + 4) ^ swizzle]);
                }
            }
            Accumulator s{float(acc.x0), float(acc.x1), float(acc.x2), float(acc.x3)};
            const int col = tile * kTile + n * 8 + 2 * lane;
            const size_t key_scale_index = kb * (kTile / kKScaleGroup) + (n * 8 + 2 * lane) / kKScaleGroup;
            float key0, key1;
#ifdef XQT_VC_STAGE_K_SCALE
            if constexpr (MatrixV) {
                if constexpr (kKScaleGroup == 1) {
                    const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(stage.k_scales + n * 8 + 2 * lane));
                    asm("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(key0), "=f"(key1) : "r"(addr) : "memory");
                } else {
                    key0 = key1 = stage.k_scales[(n * 8 + 2 * lane) / kKScaleGroup];
                }
            } else
#endif
#ifdef XQT_VC_VECTOR_K_SCALE
            if constexpr (kTokenQ && kTokenK && kKScaleGroup == 1) {
                // Every fragment reads an even-aligned pair of K scales.
                const auto* ptr = data.k_scale + key_scale_index;
                asm("ld.global.v2.f32 {%0,%1}, [%2];" : "=f"(key0), "=f"(key1) : "l"(ptr));
            } else
#endif
            {
                key0 = kTokenK ? data.k_scale[key_scale_index] : 1.f;
                key1 = kTokenK && kKScaleGroup == 1 ? data.k_scale[key_scale_index + 1] : key0;
            }
            s.x0 = ((kSkipBounds || col < p.kv_len) && (!Causal || col <= row0)) ? s.x0 * (defer_q_scale ? key0 : qk_scale * key0) : -CUDART_INF_F;
            s.x1 = ((kSkipBounds || col + 1 < p.kv_len) && (!Causal || col + 1 <= row0)) ? s.x1 * (defer_q_scale ? key1 : qk_scale * key1) : -CUDART_INF_F;
            s.x2 = ((kSkipBounds || col < p.kv_len) && (!Causal || col <= row1)) ? s.x2 * (defer_q_scale ? key0 : qk_scale1 * key0) : -CUDART_INF_F;
            s.x3 = ((kSkipBounds || col + 1 < p.kv_len) && (!Causal || col + 1 <= row1)) ? s.x3 * (defer_q_scale ? key1 : qk_scale1 * key1) : -CUDART_INF_F;
            if constexpr (kPack) {
                const auto col0 = __floats2half2_rn(s.x0, s.x2);
                const auto col1 = __floats2half2_rn(s.x1, s.x3);
                scores[n] = {col0, col1};
                packed_peak = __hmax2(packed_peak, __hmax2(col0, col1));
            } else {
                scores[n] = s;
                peak0 = fmaxf(peak0, fmaxf(s.x0, s.x1));
                peak1 = fmaxf(peak1, fmaxf(s.x2, s.x3));
            }
        }
        if constexpr (kPack) {
            packed_peak = __hmax2(packed_peak, __shfl_xor_sync(0xffffffff, packed_peak, 1));
            packed_peak = __hmax2(packed_peak, __shfl_xor_sync(0xffffffff, packed_peak, 2));
            const auto peaks = __half22float2(packed_peak);
            peak0 = peaks.x;
            peak1 = peaks.y;
        }
    };
    auto update_peak = [&](float peak0, float peak1) {
#ifdef XQT_VC_K64_PEAK_VOTE
        if constexpr (MatrixV && kOnlineK64 && !kPack && !defer_q_scale) {
            // The running peak is already shared by each row's four lanes.
            // Strict comparisons leave ties and nonfinite cases to the regular update.
            if (__all_sync(0xffffffff, peak0 < max0 && peak1 < max1)) {
                return float2{1.f, 1.f};
            }
        }
#endif
        const float local0 = kPack ? peak0 : max4(peak0);
        const float local1 = kPack ? peak1 : max4(peak1);
        const float next0 = fmaxf(max0, defer_q_scale ? q_factor0 * local0 : local0);
        const float next1 = fmaxf(max1, defer_q_scale ? q_factor1 * local1 : local1);
        const auto rescale = [](float before, float after) {
#ifdef XQT_VC_CLAMPED_RESCALE
            // Equal infinite peaks yield NaN on subtraction. The clamp maps
            // this to zero, matching the unit rescale for equal peaks.
            return exp2f(fminf(0.f, before - after) * kScoreToLog2);
#else
            return after == before ? 1.f : exp2f((before - after) * kScoreToLog2);
#endif
        };
        const float fix0 = rescale(max0, next0);
        const float fix1 = rescale(max1, next1);
        max0 = next0;
        max1 = next1;

        return float2{fix0, fix1};
    };
    constexpr bool kLateDenominator =
#ifdef XQT_VC_LATE_DENOMINATOR
        MatrixV;
#else
        false;
#endif
    struct Probability { AFragment operand; float weight0, weight1; };
    constexpr bool register_probability = MatrixV && kRegisterPvProbability;
    auto prepare_probability = [&]<bool ReturnLaneWeights = false>(
        const Score (&scores)[kTile / 8], float fix0, float fix1) {
#ifdef XQT_VC_EXPCAST_PACK4
        if constexpr (register_probability) {
            static_assert((kProbMode == 8 || kProbMode == 9) && !kPack && !defer_q_scale && XQT_VC_DEN_TREE == 2);
            uint32_t words[4];
            __half2 row0[4], row1[4];
            const float peak0 = fmaxf(max0, -FLT_MAX);
            const float peak1 = fmaxf(max1, -FLT_MAX);
            #pragma unroll
            for (int i = 0; i < 4; i += 2) {
                const auto a = scores[i];
                const auto b = scores[i + 1];
                const uint32_t p0 = __byte_perm(expcast_unpacked_horner_pair(a.x0, a.x1, peak0),
                                                expcast_unpacked_horner_pair(b.x0, b.x1, peak0), 0x6420);
                const uint32_t p1 = __byte_perm(expcast_unpacked_horner_pair(a.x2, a.x3, peak1),
                                                expcast_unpacked_horner_pair(b.x2, b.x3, peak1), 0x6420);
                words[i] = p0;
                words[i + 1] = p1;
                row0[i] = __nv_cvt_fp8x2_to_halfraw2(uint16_t(p0), __NV_E4M3);
                row0[i + 1] = __nv_cvt_fp8x2_to_halfraw2(uint16_t(p0 >> 16), __NV_E4M3);
                row1[i] = __nv_cvt_fp8x2_to_halfraw2(uint16_t(p1), __NV_E4M3);
                row1[i + 1] = __nv_cvt_fp8x2_to_halfraw2(uint16_t(p1 >> 16), __NV_E4M3);
            }
            const auto a = __half22float2(__hadd2(__hadd2(row0[0], row0[1]), __hadd2(row0[2], row0[3])));
            const auto b = __half22float2(__hadd2(__hadd2(row1[0], row1[1]), __hadd2(row1[2], row1[3])));
            float weight0 = a.x + a.y;
            float weight1 = b.x + b.y;
            if constexpr (!ReturnLaneWeights) {
                weight0 = sum4(weight0);
                weight1 = sum4(weight1);
                sum0 = fmaf(sum0, fix0, weight0);
                sum1 = fmaf(sum1, fix1, weight1);
            }
            return Probability{{words[0], words[1], words[2], words[3]}, weight0, weight1};
        }
#endif
        float weight0 = 0.f, weight1 = 0.f;
        __half2 tile_weight0 = __float2half2_rn(0.f), tile_weight1 = __float2half2_rn(0.f);
#ifdef XQT_VC_DEN_TREE
        float pair0[kTile / 8], pair1[kTile / 8];
        __half2 half0[kTile / 8], half1[kTile / 8];
        static_assert(kTile == 32);
#endif
        auto* bridge = reinterpret_cast<uint16_t*>(probability[warp]);
        uint16_t row0_pairs[kTile / 8], row1_pairs[kTile / 8];
        __half2 packed_peak;
        if constexpr (kPack) {
            packed_peak = __floats2half2_rn(fmaxf(max0, -65504.f), fmaxf(max1, -65504.f));
        }
        #pragma unroll
        for (int n = 0; n < kTile / 8; ++n) {
            const auto& s = scores[n];
            // Rows with no valid keys have zero codes, including before their first max.
            uint16_t p0, p1;
            if constexpr (kPack) {
                const uint32_t codes = expcast_packed_scores(s, packed_peak);
                p0 = uint16_t(codes);
                p1 = uint16_t(codes >> 16);
            } else {
                p0 = expcast_pair<InterleaveQk, defer_q_scale>(s.x0, s.x1, fmaxf(max0, -FLT_MAX), q_factor0);
                p1 = expcast_pair<InterleaveQk, defer_q_scale>(s.x2, s.x3, fmaxf(max1, -FLT_MAX), q_factor1);
            }
            if constexpr (register_probability) {
                row0_pairs[n] = p0;
                row1_pairs[n] = p1;
            } else if constexpr (SeparateTail) {
                // Four 8x8 halfword matrices, in the order of the PV A
                // registers: (row half 0, 1) within each 16-key half.
                const int i = (n / 2) * 128 + group * 8 + (n % 2) * 4 + lane;
                bridge[i] = p0;
                bridge[i + 64] = p1;
            } else {
                reinterpret_cast<uint16_t*>(probability[warp][group])[n * 4 + lane] = p0;
                reinterpret_cast<uint16_t*>(probability[warp][group + 8])[n * 4 + lane] = p1;
            }
#ifdef XQT_VC_DEN_TREE
            if constexpr (XQT_VC_DEN_TREE == 1) {
                pair0[n] = decode_sum(p0);
                pair1[n] = decode_sum(p1);
            } else {
                half0[n] = __nv_cvt_fp8x2_to_halfraw2(p0, __NV_E4M3);
                half1[n] = __nv_cvt_fp8x2_to_halfraw2(p1, __NV_E4M3);
            }
#else
            if constexpr (MatrixV && kTensorDenominator) {
                // The probability MMA operand is reduced after loading it below.
            } else if constexpr (kProbMode == 7) {
                tile_weight0 = __hadd2(tile_weight0, __nv_cvt_fp8x2_to_halfraw2(p0, __NV_E4M3));
                tile_weight1 = __hadd2(tile_weight1, __nv_cvt_fp8x2_to_halfraw2(p1, __NV_E4M3));
            } else {
                weight0 += decode_sum(p0);
                weight1 += decode_sum(p1);
            }
#endif
        }
#ifdef XQT_VC_DEN_TREE
        if constexpr (XQT_VC_DEN_TREE == 1) {
            weight0 = (pair0[0] + pair0[1]) + (pair0[2] + pair0[3]);
            weight1 = (pair1[0] + pair1[1]) + (pair1[2] + pair1[3]);
        } else {
            const float2 a = __half22float2(__hadd2(__hadd2(half0[0], half0[1]), __hadd2(half0[2], half0[3])));
            const float2 b = __half22float2(__hadd2(__hadd2(half1[0], half1[1]), __hadd2(half1[2], half1[3])));
            weight0 = a.x + a.y;
            weight1 = b.x + b.y;
        }
#else
        if constexpr (kProbMode == 7) {
            const float2 a = __half22float2(tile_weight0), b = __half22float2(tile_weight1);
            weight0 = a.x + a.y;
            weight1 = b.x + b.y;
        }
#endif
        AFragment prob;
        if constexpr (register_probability) {
            prob = {
                probability_word(row0_pairs[0], row0_pairs[1]),
                probability_word(row1_pairs[0], row1_pairs[1]),
                probability_word(row0_pairs[2], row0_pairs[3]),
                probability_word(row1_pairs[2], row1_pairs[3]),
            };
        } else if constexpr (SeparateTail) {
            __syncwarp();
            const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(bridge + (t % 32) * 8));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(prob.a0), "=r"(prob.a1), "=r"(prob.a2), "=r"(prob.a3)
                         : "r"(addr) : "memory");
        }
        if constexpr (MatrixV && kTensorDenominator) {
            // All B entries are exactly 1.0 in E4M3. Only the two query-row
            // sums are used. Start a fresh accumulator on every K32 tile.
            constexpr uint32_t ones = 0x38383838u;
            Accumulator tile_sum{};
            mma(tile_sum, prob, ones, ones);
            weight0 = tile_sum.x0;
            weight1 = tile_sum.x2;
        } else if constexpr (!kLateDenominator && !ReturnLaneWeights) {
            weight0 = sum4(weight0);
            weight1 = sum4(weight1);
        }
        if constexpr (!ReturnLaneWeights) {
            sum0 = fmaf(sum0, fix0, weight0);
            sum1 = fmaf(sum1, fix1, weight1);
        }
        if constexpr (!SeparateTail) {
            __syncwarp();
            prob = {
                probability[warp][group][lane], probability[warp][group + 8][lane],
                probability[warp][group][lane + 4], probability[warp][group + 8][lane + 4],
            };
        }
        return Probability{prob, weight0, weight1};
    };

    auto load_matrix_v_pair = [&](const KvStage& stage, int fragment,
                                  uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3) {
        const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(
            stage.matrix_v + fragment * 16 + t % 32));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(addr) : "memory");
    };

    auto accumulate_pv = [&]<bool MaskTail>(size_t kb, const KvStage& stage,
                                                 const Score (&scores)[kTile / 8],
                                                 float fix0, float fix1) {
        const auto [prob, weight0, weight1] = prepare_probability(scores, fix0, fix1);

        const float v_scale = (!kChannelV || Smooth) ? data.v_scale[kb] : 1.f;
        // The channel scale is independent of the key tile. Keep the
        // online numerator in FP8-code units, applying it once at output.
        if constexpr (kDirectPv && !Smooth) {
            if (fix0 != 1.f || fix1 != 1.f) {
                #pragma unroll
                for (int x = 0; x < kDim / 8; ++x) {
                    result[x].x0 *= fix0;
                    result[x].x1 *= fix0;
                    result[x].x2 *= fix1;
                    result[x].x3 *= fix1;
                }
            }
        }
        if constexpr (MatrixV) {
            // Each LDSM yields two B fragments in the original token order.
            // In the steady loop, finish a group of MMA before its epilogue.
            constexpr int kPvGroup = MaskTail ? 2 : XQT_VC_PV_GROUP;
            bool unit_fix = false;
            if constexpr (kSkipPvRescale && (!kChannelV || (kHoistV && !kDirectPv)) && !MaskTail) {
                unit_fix = __all_sync(0xffffffff, fix0 == 1.f && fix1 == 1.f);
            }
            // Use direct accumulation on alternate tiles or one in four tiles.
            // This changes the fraction of direct updates, not the online state.
            const size_t tile = kb - kv_base;
            constexpr size_t direct_mask = XQT_VC_DIRECT_PV == 4 ? 3 : 1;
            const bool direct_tile = kMixedPv && !MaskTail && unit_fix && (tile & direct_mask) == 0;
            auto run_pv = [&]<bool Direct, int StaticUnit = -1>() {
                #pragma unroll
                for (int start = 0; start < kDim / 8; start += kPvGroup) {
                    Accumulator product[kPvGroup]{};
                    if constexpr (Direct) {
                        #pragma unroll
                        for (int i = 0; i < kPvGroup; ++i) product[i] = result[start + i];
                    }
                    #pragma unroll
                    for (int i = 0; i < kPvGroup; i += 2) {
                        uint32_t v0, v1, v2, v3;
                        load_matrix_v_pair(stage, start + i, v0, v1, v2, v3);
#ifdef XQT_VC_PV_FP16
                        static_assert(!Direct);
                        mma_pv_half(product[i], prob, v0, v1);
                        mma_pv_half(product[i + 1], prob, v2, v3);
#else
                        mma(product[i], prob, v0, v1);
                        mma(product[i + 1], prob, v2, v3);
#endif
                    }
                    auto update_pv = [&]<bool UnitFix>() {
                        #pragma unroll
                        for (int i = 0; i < kPvGroup; ++i) {
                            auto& out = result[start + i];
                            const auto& pv = product[i];
                            if constexpr (Direct) {
                                out = pv;
                            } else if constexpr (kHoistV) {
                                out.x0 = UnitFix ? out.x0 + pv.x0 : fmaf(out.x0, fix0, pv.x0);
                                out.x1 = UnitFix ? out.x1 + pv.x1 : fmaf(out.x1, fix0, pv.x1);
                                out.x2 = UnitFix ? out.x2 + pv.x2 : fmaf(out.x2, fix1, pv.x2);
                                out.x3 = UnitFix ? out.x3 + pv.x3 : fmaf(out.x3, fix1, pv.x3);
                            } else {
                                const int col = (start + i) * 8 + lane * 2;
                                const float scale0 = kChannelV ? data.v_channel_scale[size_t(kv_head) * kDim + col] : v_scale;
                                const float scale1 = kChannelV ? data.v_channel_scale[size_t(kv_head) * kDim + col + 1] : v_scale;
                                out.x0 = fmaf(pv.x0, scale0, UnitFix ? out.x0 : out.x0 * fix0);
                                out.x1 = fmaf(pv.x1, scale1, UnitFix ? out.x1 : out.x1 * fix0);
                                out.x2 = fmaf(pv.x2, scale0, UnitFix ? out.x2 : out.x2 * fix1);
                                out.x3 = fmaf(pv.x3, scale1, UnitFix ? out.x3 : out.x3 * fix1);
                            }
                        }
                    };
                    if constexpr (Direct) update_pv.template operator()<true>();
                    else if constexpr (StaticUnit >= 0) update_pv.template operator()<StaticUnit != 0>();
                    else if (unit_fix) update_pv.template operator()<true>();
                    else update_pv.template operator()<false>();
                }
            };
#ifdef XQT_VC_PV_OUTER_RESCALE
            if constexpr (!MaskTail && !kMixedPv && !kDirectPv && kHoistV && kSkipPvRescale) {
                if (unit_fix) run_pv.template operator()<false, 1>();
                else run_pv.template operator()<false, 0>();
            } else
#endif
            if constexpr (kMixedPv && !MaskTail) {
                if (direct_tile) run_pv.template operator()<true>();
                else run_pv.template operator()<false>();
            } else {
                run_pv.template operator()<kDirectPv && !Smooth>();
            }
        } else {
            #pragma unroll
            for (int x = 0; x < kDim / 8; ++x) {
                Accumulator pv{};
                if constexpr (kDirectPv && !Smooth) pv = result[x];
                mma(pv, prob, stage.value[lane][x * 8 + group],
                    stage.value[lane + 4][x * 8 + group]);
                if constexpr (Smooth) {
                    const float* mean = data.v_mean + kb * kDim + x * 8 + 2 * lane;
                    pv.x0 = fmaf(pv.x0, v_scale, weight0 * mean[0]);
                    pv.x1 = fmaf(pv.x1, v_scale, weight0 * mean[1]);
                    pv.x2 = fmaf(pv.x2, v_scale, weight1 * mean[0]);
                    pv.x3 = fmaf(pv.x3, v_scale, weight1 * mean[1]);
                    result[x].x0 = fmaf(result[x].x0, fix0, pv.x0);
                    result[x].x1 = fmaf(result[x].x1, fix0, pv.x1);
                    result[x].x2 = fmaf(result[x].x2, fix1, pv.x2);
                    result[x].x3 = fmaf(result[x].x3, fix1, pv.x3);
                } else if constexpr (kDirectPv) {
                    result[x] = pv;
                } else if constexpr (kHoistV) {
                    result[x].x0 = fmaf(result[x].x0, fix0, pv.x0);
                    result[x].x1 = fmaf(result[x].x1, fix0, pv.x1);
                    result[x].x2 = fmaf(result[x].x2, fix1, pv.x2);
                    result[x].x3 = fmaf(result[x].x3, fix1, pv.x3);
                } else {
                    const int col = x * 8 + lane * 2;
                    const float scale0 = kChannelV ? data.v_channel_scale[size_t(kv_head) * kDim + col] : v_scale;
                    const float scale1 = kChannelV ? data.v_channel_scale[size_t(kv_head) * kDim + col + 1] : v_scale;
                    result[x].x0 = fmaf(pv.x0, scale0, result[x].x0 * fix0);
                    result[x].x1 = fmaf(pv.x1, scale1, result[x].x1 * fix0);
                    result[x].x2 = fmaf(pv.x2, scale0, result[x].x2 * fix1);
                    result[x].x3 = fmaf(pv.x3, scale1, result[x].x3 * fix1);
                }
            }
        }
    };
    auto consume_tile = [&]<bool MaskTail, int Prefetch = -1>(int tile) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const auto& stage = stages[tile & 1];
        if constexpr (Prefetch == 1) {
            prefetch_kv<MatrixV>(stages[(tile + 1) & 1], data, kv_base + tile + 1);
        } else if constexpr (Prefetch == -1) {
            if (tile + 1 < last) prefetch_kv<MatrixV>(stages[(tile + 1) & 1], data, kv_base + tile + 1);
        }
        if (active) {
            Score scores[kTile / 8];
            float peak0 = -CUDART_INF_F, peak1 = -CUDART_INF_F;
            compute_scores.template operator()<MaskTail>(tile, stage, scores, peak0, peak1);
            const auto fix = update_peak(peak0, peak1);
            accumulate_pv.template operator()<MaskTail>(kv_base + tile, stage, scores, fix.x, fix.y);
        }
    };

    if constexpr (kOnlineK64 && MatrixV) {
        const int full = p.kv_len / kTile;
        const int paired = full & ~1;
        HalfAccumulator pending[kGroupedK128Pv ? kDim / 8 : 1]{};
        float2 group_fix = {1.f, 1.f};
        // Each thread owns its column. Component planes keep warp accesses contiguous.
        __shared__ float parked_scores[kParkK64 && !kVectorParkK64 ? kTile / 8 : 1][4][kParkK64 && !kVectorParkK64 ? kAttentionThreads : 1];
        __shared__ float4 parked_vectors[kVectorParkK64 ? kTile / 8 : 1][kVectorParkK64 ? kAttentionThreads : 1];
        auto accumulate_joined_pv = [&](int tile, const Score (&scores0)[kTile / 8],
                                        const Score (&scores1)[kTile / 8], float2 fix) {
            const auto first = prepare_probability.template operator()<kK64FoldDenominator>(scores0, fix.x, fix.y);
            // Every lane must finish reading the first operand before reusing its shared buffer.
            if constexpr (!register_probability) __syncwarp();
            const auto second = prepare_probability.template operator()<kK64FoldDenominator>(scores1, 1.f, 1.f);
            if constexpr (kK64FoldDenominator) {
                const float weight0 = first.weight0 + second.weight0;
                const float weight1 = first.weight1 + second.weight1;
                // Every lane of a row uses the same peak rescale. In late mode,
                // the epilogue reduces the lane-local online sums once.
                sum0 = fmaf(sum0, fix.x, kLateDenominator ? weight0 : sum4(weight0));
                sum1 = fmaf(sum1, fix.y, kLateDenominator ? weight1 : sum4(weight1));
            }
            const auto prob0 = first.operand;
            const auto prob1 = second.operand;
            constexpr int group_width = XQT_VC_PV_GROUP;
            // Codes are bounded by P<=256 and |V|<=3.5 when V is scaled by 128.
            // The absolute 64-term sum is bounded by 57344 before rounding.
            using Product = std::conditional_t<kK64PvHalf, HalfAccumulator, Accumulator>;
            bool resume_group = false, defer_update = false, rebase_pending = false;
            float2 output_fix = fix;
            if constexpr (kGroupedK128Pv) {
                // Two K64 steps share one FP16 numerator. V<=1.75 bounds the
                // absolute 128-term sum by 57344. A final odd pair is flushed here.
                resume_group = (tile & 2) != 0;
                defer_update = !resume_group && tile + 2 < paired;
                if (defer_update) group_fix = fix;
                if (resume_group) {
                    output_fix = {group_fix.x * fix.x, group_fix.y * fix.y};
                    rebase_pending = __any_sync(0xffffffff, fix.x != 1.f || fix.y != 1.f);
                }
            }
            #pragma unroll
            for (int start = 0; start < kDim / 8; start += group_width) {
                Product product[group_width]{};
                if constexpr (kGroupedK128Pv) {
                    if (resume_group) {
                        const auto row0_scale = __float2half2_rn(fix.x);
                        const auto row1_scale = __float2half2_rn(fix.y);
                        #pragma unroll
                        for (int i = 0; i < group_width; ++i) {
                            auto v = pending[start + i];
                            if (rebase_pending) {
                                v.row0 = scale_half_pair(v.row0, row0_scale);
                                v.row1 = scale_half_pair(v.row1, row1_scale);
                            }
                            product[i] = v;
                        }
                    }
                }
                #pragma unroll
                for (int i = 0; i < group_width; i += 2) {
                    uint32_t v0, v1, v2, v3;
                    load_matrix_v_pair(stages[0], start + i, v0, v1, v2, v3);
                    mma(product[i], prob0, v0, v1);
                    mma(product[i + 1], prob0, v2, v3);
                    load_matrix_v_pair(stages[1], start + i, v0, v1, v2, v3);
                    mma(product[i], prob1, v0, v1);
                    mma(product[i + 1], prob1, v2, v3);
                }
                if constexpr (kGroupedK128Pv) {
                    if (defer_update) {
                        #pragma unroll
                        for (int i = 0; i < group_width; ++i) {
                            pending[start + i] = product[i];
                        }
                        continue;
                    }
                }
                #pragma unroll
                for (int i = 0; i < group_width; ++i) {
                    auto& out = result[start + i];
                    const auto pv = unpack(product[i]);
                    out.x0 = fmaf(out.x0, output_fix.x, pv.x0);
                    out.x1 = fmaf(out.x1, output_fix.x, pv.x1);
                    out.x2 = fmaf(out.x2, output_fix.y, pv.x2);
                    out.x3 = fmaf(out.x3, output_fix.y, pv.x3);
                }
            }
        };
        if constexpr (kInterleaveK64Loads) {
            auto enqueue_pair = [&]<bool Keys>(int tile) {
                prefetch_kv<true, Keys, !Keys, false>(stages[0], data, kv_base + tile);
                prefetch_kv<true, Keys, !Keys, true>(stages[1], data, kv_base + tile + 1);
            };
            if (paired > 0) {
                enqueue_pair.template operator()<true>(0);
                enqueue_pair.template operator()<false>(0);
            }
            for (int tile = 0; tile < paired; tile += 2) {
                // K is ready for QK while V for the same pair can still be in flight.
                asm volatile("cp.async.wait_group 1;" ::: "memory");
                __syncthreads();
                Score scores0[kTile / 8], scores1[kTile / 8];
                float2 fix{};
                if (active) {
                    float peak0 = -CUDART_INF_F, peak1 = -CUDART_INF_F;
                    compute_scores.template operator()<false>(tile, stages[0], scores0, peak0, peak1);
                    compute_scores.template operator()<false>(tile + 1, stages[1], scores1, peak0, peak1);
                    fix = update_peak(peak0, peak1);
                }
                // Finish V prefetch and every warp's last K read before overwriting K.
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
                if (tile + 2 < paired) enqueue_pair.template operator()<true>(tile + 2);
                if (active) accumulate_joined_pv(tile, scores0, scores1, fix);
                __syncthreads();
                if (tile + 2 < paired) enqueue_pair.template operator()<false>(tile + 2);
            }
        } else for (int tile = 0; tile < paired; tile += 2) {
            if (!kOverlapK64 || tile == 0) prefetch_kv<MatrixV>(stages[0], data, kv_base + tile);
            prefetch_kv<MatrixV>(stages[1], data, kv_base + tile + 1);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (active) {
                float peak0 = -CUDART_INF_F, peak1 = -CUDART_INF_F;
                if constexpr (kParkK64) {
                    volatile auto& scratch = parked_scores;
                    {
                        Accumulator scores[kTile / 8];
                        compute_scores.template operator()<false>(tile + 1, stages[1], scores, peak0, peak1);
                        #pragma unroll
                        for (int n = 0; n < kTile / 8; ++n) {
                            if constexpr (kVectorParkK64) {
                                const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(&parked_vectors[n][t]));
                                const auto& v = scores[n];
                                asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" ::
                                             "r"(addr), "f"(v.x0), "f"(v.x1), "f"(v.x2), "f"(v.x3) : "memory");
                            } else {
                                scratch[n][0][t] = scores[n].x0;
                                scratch[n][1][t] = scores[n].x1;
                                scratch[n][2][t] = scores[n].x2;
                                scratch[n][3][t] = scores[n].x3;
                            }
                        }
                    }
                    Accumulator scores[kTile / 8];
                    compute_scores.template operator()<false>(tile, stages[0], scores, peak0, peak1);
                    const auto fix = update_peak(peak0, peak1);
                    accumulate_pv.template operator()<false>(kv_base + tile, stages[0], scores, fix.x, fix.y);
                } else {
                    float peak0 = -CUDART_INF_F, peak1 = -CUDART_INF_F;
                    Accumulator scores0[kTile / 8], scores1[kTile / 8];
                    compute_scores.template operator()<false>(tile, stages[0], scores0, peak0, peak1);
                    compute_scores.template operator()<false>(tile + 1, stages[1], scores1, peak0, peak1);
                    const auto fix = update_peak(peak0, peak1);
                    if constexpr (kJoinK64Pv) {
                        accumulate_joined_pv(tile, scores0, scores1, fix);
                    } else {
                        accumulate_pv.template operator()<false>(kv_base + tile, stages[0], scores0, fix.x, fix.y);
                        accumulate_pv.template operator()<false>(kv_base + tile + 1, stages[1], scores1, 1.f, 1.f);
                    }
                }
            }
            if constexpr (kOverlapK64) {
                __syncthreads();
                if (tile + 2 < paired) prefetch_kv<MatrixV>(stages[0], data, kv_base + tile + 2);
            }
            if constexpr (kParkK64) {
                if (active) {
                    volatile auto& scratch = parked_scores;
                    Accumulator scores[kTile / 8];
                    #pragma unroll
                    for (int n = 0; n < kTile / 8; ++n) {
                        if constexpr (kVectorParkK64) {
                            const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(&parked_vectors[n][t]));
                            auto& v = scores[n];
                            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" :
                                         "=f"(v.x0), "=f"(v.x1), "=f"(v.x2), "=f"(v.x3) : "r"(addr) : "memory");
                        } else {
                            scores[n] = {scratch[n][0][t], scratch[n][1][t], scratch[n][2][t], scratch[n][3][t]};
                        }
                    }
                    accumulate_pv.template operator()<false>(kv_base + tile + 1, stages[1], scores, 1.f, 1.f);
                }
            }
            __syncthreads();
        }
        if (paired < last) prefetch_kv<MatrixV>(stages[0], data, kv_base + paired);
        if (paired < full) consume_tile.template operator()<false>(paired);
        if (full < last) consume_tile.template operator()<true>(full);
    } else {
        prefetch_kv<MatrixV>(stages[first & 1], data, kv_base + first);
        if constexpr (SeparateTail) {
            // All threads take the same stages and CTA barriers, including the padded tail.
            const int full = min(last, p.kv_len / kTile);
#ifdef XQT_VC_STEADY_PREFETCH
            for (int tile = first; tile < min(full, last - 1); ++tile) {
                consume_tile.template operator()<false, 1>(tile);
            }
            if (full < last) consume_tile.template operator()<true, 0>(full);
            else consume_tile.template operator()<false, 0>(last - 1);
#else
            for (int tile = first; tile < full; ++tile) consume_tile.template operator()<false>(tile);
            if (full < last) consume_tile.template operator()<true>(full);
#endif
        } else {
            for (int tile = 0; tile < last; ++tile) consume_tile.template operator()<false>(tile);
        }
    }

    if constexpr (kLateDenominator) {
        // The four lanes of a row use the same online rescale.
        if (active) {
            sum0 = sum4(sum0);
            sum1 = sum4(sum1);
        }
    }
    if constexpr (SplitKv) {
        if (active) {
            const size_t split_head = size_t(blockIdx.z) * p.batch * p.q_heads + q_head;
            float* partial = data.split_results + split_head * p.q_len * (kDim + 2);
            if (lane == 0) {
                if (row0 < p.q_len) {
                    partial[size_t(row0) * (kDim + 2) + kDim] = max0;
                    partial[size_t(row0) * (kDim + 2) + kDim + 1] = sum0;
                }
                if (row1 < p.q_len) {
                    partial[size_t(row1) * (kDim + 2) + kDim] = max1;
                    partial[size_t(row1) * (kDim + 2) + kDim + 1] = sum1;
                }
            }
            #pragma unroll
            for (int x = 0; x < kDim / 8; ++x) {
                const int col = x * 8 + lane * 2;
                if (row0 < p.q_len) {
                    partial[size_t(row0) * (kDim + 2) + col] = result[x].x0;
                    partial[size_t(row0) * (kDim + 2) + col + 1] = result[x].x1;
                }
                if (row1 < p.q_len) {
                    partial[size_t(row1) * (kDim + 2) + col] = result[x].x2;
                    partial[size_t(row1) * (kDim + 2) + col + 1] = result[x].x3;
                }
            }
        }
    } else if (active) {
        const float norm0 = sum0 > 0.f ? __frcp_rn(sum0) : 0.f;
        const float norm1 = sum1 > 0.f ? __frcp_rn(sum1) : 0.f;
        T* head = output + size_t(q_head) * p.q_len * kDim;
        #pragma unroll
        for (int x = 0; x < kDim / 8; ++x) {
            const int col = x * 8 + lane * 2;
            if constexpr (kHoistV && !Smooth) {
                const float scale0 = data.v_channel_scale[size_t(kv_head) * kDim + col];
                const float scale1 = data.v_channel_scale[size_t(kv_head) * kDim + col + 1];
                result[x].x0 *= scale0;
                result[x].x1 *= scale1;
                result[x].x2 *= scale0;
                result[x].x3 *= scale1;
            }
            if (row0 < p.q_len) {
                head[size_t(row0) * kDim + col] = from_float<T>(result[x].x0 * norm0);
                head[size_t(row0) * kDim + col + 1] = from_float<T>(result[x].x1 * norm0);
            }
            if (row1 < p.q_len) {
                head[size_t(row1) * kDim + col] = from_float<T>(result[x].x2 * norm1);
                head[size_t(row1) * kDim + col + 1] = from_float<T>(result[x].x3 * norm1);
            }
        }
    }
}

#ifdef XQT_VC_WARP_QUERY_GROUPS
constexpr int kWarpQueryGroups = XQT_VC_WARP_QUERY_GROUPS;
static_assert(kWarpQueryGroups == 1 || kWarpQueryGroups == 2);
static_assert(kMatrixK && kJoinK64Pv && kK64PvHalf && kK64VScale == 128);
static_assert(!kTensorDenominator && kTokenQ && kTokenK && kKScaleGroup == 1 &&
              kHeadGroup == 0 && kKvSplits == 1);
#ifndef XQT_VC_STAGE_K_SCALE
#error "The reuse kernel requires staged token K scales"
#endif

// Each warp owns one or two 16-query sets. In the two-set build it shares
// each K and V operand load across both sets while maintaining separate state.
__global__
#ifdef XQT_VC_ATTN_MAX_REGISTERS
__maxnreg__(XQT_VC_ATTN_MAX_REGISTERS)
#endif
void attention_warp_reuse(Workspace data, __nv_bfloat16* output, Problem p, int q_tiles, int kv_tiles) {
    __shared__ KvStage stages[2];
    alignas(16) __shared__ uint16_t probability[kAttentionWarps][kWarpQueryGroups][16 * kTile / 2];
    constexpr int q_rows = 16 * kAttentionWarps * kWarpQueryGroups;
    const int thread = threadIdx.x;
    const int warp = thread / 32, warp_lane = thread % 32;
    const int group = warp_lane / 4, lane = warp_lane % 4;
    const int q_head = blockIdx.y;
    const int kv_head = q_head / p.q_heads * p.kv_heads + (q_head % p.q_heads) / (p.q_heads / p.kv_heads);
    const size_t kv_base = size_t(kv_head) * kv_tiles;
    struct QuerySet {
        AFragment query[kDim / 32];
        float2 q_scale, peak, denom;
        Accumulator numerator[kDim / 8];
        int row0;
        bool active;
    };
    QuerySet query[kWarpQueryGroups]{};
    #pragma unroll
    for (int set = 0; set < kWarpQueryGroups; ++set) {
        auto& state = query[set];
        const int start = int(blockIdx.x) * q_rows + (warp * kWarpQueryGroups + set) * 16;
        state.row0 = start + group;
        state.active = start < p.q_len;
        state.peak = {-CUDART_INF_F, -CUDART_INF_F};
        if (state.active) {
            const size_t row = (size_t(q_head) * q_tiles + start / kTile) * kTile + state.row0 % kTile;
            state.q_scale = {data.q_scale[row] * kQkSoftmaxScale, data.q_scale[row + 8] * kQkSoftmaxScale};
            const auto* q0 = data.q + row * kDWords;
            const auto* q1 = q0 + 8 * kDWords;
            #pragma unroll
            for (int d = 0; d < kDim / 32; ++d) {
                const int i = 8 * d + lane;
                state.query[d] = {q0[i], q1[i], q0[i + 4], q1[i + 4]};
            }
        }
    }
    auto consume = [&]<int Count, bool Tail>(int tile) {
        #pragma unroll
        for (int stage = 0; stage < Count; ++stage) prefetch_kv<true>(stages[stage], data, kv_base + tile + stage);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        Accumulator scores[kWarpQueryGroups][Count][kTile / 8];
        float2 tile_peak[kWarpQueryGroups];
        #pragma unroll
        for (int set = 0; set < kWarpQueryGroups; ++set) tile_peak[set] = {-CUDART_INF_F, -CUDART_INF_F};
        #pragma unroll
        for (int stage = 0; stage < Count; ++stage) {
            #pragma unroll
            for (int fragment = 0; fragment < kTile / 8; fragment += 2) {
                QkAccumulator raw[kWarpQueryGroups][2]{};
                const int key_row = fragment * 8 + (warp_lane / 16) * 8 + warp_lane % 8;
                #pragma unroll
                for (int d = 0; d < kDim / 32; ++d) {
                    const int col = (2 * d + ((warp_lane / 8) % 2)) ^ (key_row % 8);
                    const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(stages[stage].key[key_row] + 4 * col));
                    uint32_t k0, k1, k2, k3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(k0), "=r"(k1), "=r"(k2), "=r"(k3) : "r"(addr) : "memory");
                    #pragma unroll
                    for (int set = 0; set < kWarpQueryGroups; ++set) {
                        mma_qk(raw[set][0], query[set].query[d], k0, k1);
                        mma_qk(raw[set][1], query[set].query[d], k2, k3);
                    }
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int key = (fragment + i) * 8 + 2 * lane;
                    const float k0 = stages[stage].k_scales[key], k1 = stages[stage].k_scales[key + 1];
                    const int pos = (tile + stage) * kTile + key;
                    #pragma unroll
                    for (int set = 0; set < kWarpQueryGroups; ++set) {
                        const auto a = raw[set][i];
                        const auto qs = query[set].q_scale;
                        const Accumulator score{
                            !Tail || pos < p.kv_len ? float(a.x0) * (qs.x * k0) : -CUDART_INF_F,
                            !Tail || pos + 1 < p.kv_len ? float(a.x1) * (qs.x * k1) : -CUDART_INF_F,
                            !Tail || pos < p.kv_len ? float(a.x2) * (qs.y * k0) : -CUDART_INF_F,
                            !Tail || pos + 1 < p.kv_len ? float(a.x3) * (qs.y * k1) : -CUDART_INF_F,
                        };
                        scores[set][stage][fragment + i] = score;
                        auto& peak = tile_peak[set];
                        peak = {fmaxf(peak.x, fmaxf(score.x0, score.x1)), fmaxf(peak.y, fmaxf(score.x2, score.x3))};
                    }
                }
            }
        }
        AFragment probabilities[kWarpQueryGroups][Count];
        float2 fix[kWarpQueryGroups];
        #pragma unroll
        for (int set = 0; set < kWarpQueryGroups; ++set) {
            auto& state = query[set];
            const float2 next{fmaxf(state.peak.x, max4(tile_peak[set].x)), fmaxf(state.peak.y, max4(tile_peak[set].y))};
            fix[set] = {
                next.x == state.peak.x ? 1.f : exp2f(state.peak.x - next.x),
                next.y == state.peak.y ? 1.f : exp2f(state.peak.y - next.y),
            };
            state.peak = next;
            auto* bridge = probability[warp][set];
            #pragma unroll
            for (int stage = 0; stage < Count; ++stage) {
                float2 weight{};
                #pragma unroll
                for (int n = 0; n < kTile / 8; ++n) {
                    const auto s = scores[set][stage][n];
                    const uint16_t p0 = expcast_pair<true>(s.x0, s.x1, fmaxf(next.x, -FLT_MAX));
                    const uint16_t p1 = expcast_pair<true>(s.x2, s.x3, fmaxf(next.y, -FLT_MAX));
                    const int index = (n / 2) * 128 + group * 8 + (n % 2) * 4 + lane;
                    bridge[index] = p0;
                    bridge[index + 64] = p1;
                    weight.x += decode_sum(p0);
                    weight.y += decode_sum(p1);
                }
                __syncwarp();
                const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(bridge + warp_lane * 8));
                auto& prob = probabilities[set][stage];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(prob.a0), "=r"(prob.a1), "=r"(prob.a2), "=r"(prob.a3) : "r"(addr) : "memory");
                __syncwarp();
                state.denom.x = fmaf(state.denom.x, stage == 0 ? fix[set].x : 1.f, sum4(weight.x));
                state.denom.y = fmaf(state.denom.y, stage == 0 ? fix[set].y : 1.f, sum4(weight.y));
            }
        }
        using Product = std::conditional_t<Count == 2, HalfAccumulator, Accumulator>;
        #pragma unroll
        for (int n = 0; n < kDim / 8; n += 2) {
            Product product[kWarpQueryGroups][2]{};
            #pragma unroll
            for (int stage = 0; stage < Count; ++stage) {
                const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(stages[stage].matrix_v + n * 16 + warp_lane));
                uint32_t v0, v1, v2, v3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(addr) : "memory");
                #pragma unroll
                for (int set = 0; set < kWarpQueryGroups; ++set) {
                    const auto prob = probabilities[set][stage];
                    mma(product[set][0], prob, v0, v1);
                    mma(product[set][1], prob, v2, v3);
                }
            }
            #pragma unroll
            for (int set = 0; set < kWarpQueryGroups; ++set) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const auto pv = unpack(product[set][i]);
                    auto& out = query[set].numerator[n + i];
                    out.x0 = fmaf(out.x0, fix[set].x, pv.x0);
                    out.x1 = fmaf(out.x1, fix[set].x, pv.x1);
                    out.x2 = fmaf(out.x2, fix[set].y, pv.x2);
                    out.x3 = fmaf(out.x3, fix[set].y, pv.x3);
                }
            }
        }
        __syncthreads();
    };
    const int full = p.kv_len / kTile;
    const int paired = full & ~1;
    for (int tile = 0; tile < paired; tile += 2) consume.template operator()<2, false>(tile);
    if (paired < full) consume.template operator()<1, false>(paired);
    if (full < kv_tiles) consume.template operator()<1, true>(full);
    auto* head = output + size_t(q_head) * p.q_len * kDim;
    #pragma unroll
    for (int set = 0; set < kWarpQueryGroups; ++set) {
        const auto& state = query[set];
        if (!state.active) continue;
        const float norm0 = state.denom.x > 0.f ? __frcp_rn(state.denom.x) : 0.f;
        const float norm1 = state.denom.y > 0.f ? __frcp_rn(state.denom.y) : 0.f;
        #pragma unroll
        for (int n = 0; n < kDim / 8; ++n) {
            const int col = n * 8 + lane * 2;
            const float s0 = data.v_channel_scale[size_t(kv_head) * kDim + col];
            const float s1 = data.v_channel_scale[size_t(kv_head) * kDim + col + 1];
            const auto out = state.numerator[n];
            if (state.row0 < p.q_len) {
                head[size_t(state.row0) * kDim + col] = from_float<__nv_bfloat16>((out.x0 * s0) * norm0);
                head[size_t(state.row0) * kDim + col + 1] = from_float<__nv_bfloat16>((out.x1 * s1) * norm0);
            }
            if (state.row0 + 8 < p.q_len) {
                head[size_t(state.row0 + 8) * kDim + col] = from_float<__nv_bfloat16>((out.x2 * s0) * norm1);
                head[size_t(state.row0 + 8) * kDim + col + 1] = from_float<__nv_bfloat16>((out.x3 * s1) * norm1);
            }
        }
    }
}
#endif

template <typename T>
__global__ void merge_kv_splits(Workspace data, T* out, Problem p, size_t rows) {
    // One warp per query row. Only lane 0 reads the row statistics.
    const size_t row = size_t(blockIdx.x) * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const size_t split_stride = rows * (kDim + 2);
    const float* partial = data.split_results + row * (kDim + 2);
    float factors[kKvSplits]{};
    float norm = 0.f;
    if (lane == 0) {
        float peak = -CUDART_INF_F;
        #pragma unroll
        for (int split = 0; split < kKvSplits; ++split) {
            peak = fmaxf(peak, partial[split * split_stride + kDim]);
        }
        #pragma unroll
        for (int split = 0; split < kKvSplits; ++split) {
            const float* tile = partial + split * split_stride;
            const float local_peak = tile[kDim];
            const float factor = local_peak == peak ? 1.f : exp2f((local_peak - peak) * kScoreToLog2);
            factors[split] = factor;
            norm = fmaf(factor, tile[kDim + 1], norm);
        }
        norm = norm > 0.f ? __frcp_rn(norm) : 0.f;
    }
    norm = __shfl_sync(0xffffffff, norm, 0);
    #pragma unroll
    for (int split = 0; split < kKvSplits; ++split) factors[split] = __shfl_sync(0xffffffff, factors[split], 0);
    const size_t q_head = row / p.q_len;
    const size_t kv_head = q_head / p.q_heads * p.kv_heads + (q_head % p.q_heads) / (p.q_heads / p.kv_heads);
    #pragma unroll
    for (int col = lane; col < kDim; col += 32) {
        float sum = 0.f;
        #pragma unroll
        for (int split = 0; split < kKvSplits; ++split) {
            sum = fmaf(factors[split], partial[split * split_stride + col], sum);
        }
        out[row * kDim + col] = from_float<T>((sum * data.v_channel_scale[kv_head * kDim + col]) * norm);
    }
}

template <typename T, bool Causal, bool Smooth>
void launch(const void* q, const void* k, const void* v, void* out, Workspace data, Problem p, cudaStream_t stream) {
    const int qt = tiles(p.q_len, kTile), kt = tiles(p.kv_len, kTile);
    const dim3 q_grid(qt, p.batch * p.q_heads), kv_grid(kt, p.batch * p.kv_heads);
    const auto quantize_q = [&] {
        quantize_qk<T, kInt8Qk, false, kTokenQ><<<q_grid, kThreads, 0, stream>>>(static_cast<const T*>(q), data.q, data.q_scale, p.q_len);
    };
    const dim3 grid(tiles(p.q_len, kQueryTile), p.batch * p.q_heads);
    if constexpr (!Causal && !Smooth && std::is_same_v<T, __nv_bfloat16>) {
#ifdef XQT_VC_MATRIX_V_MIN_LENGTH
        if (p.q_len >= XQT_VC_MATRIX_V_MIN_LENGTH && p.kv_len >= XQT_VC_MATRIX_V_MIN_LENGTH) {
#else
        if (p.q_len >= 32768 && p.kv_len >= 32768 && p.kv_len % kTile != 0) {
#endif
#ifdef XQT_VC_FUSED_QK_PREPARE
            if (p.q_heads == p.kv_heads) {
                const dim3 fused_grid(qt + kt, q_grid.y);
                quantize_q_and_k<T><<<fused_grid, kThreads, 0, stream>>>(
                    static_cast<const T*>(q), static_cast<const T*>(k), data, p, qt, kt);
            } else
#endif
            {
                quantize_q();
                quantize_qk<T, kInt8Qk, kPairK, kTokenK, kKScaleGroup, kPrepackMatrixK><<<kv_grid, kThreads, 0, stream>>>(
                    static_cast<const T*>(k), data.k, data.k_scale, p.kv_len);
            }
            prepare_v<T, false, true>(static_cast<const T*>(v), data, p, stream);
#ifdef XQT_VC_WARP_QUERY_GROUPS
            const dim3 reuse_grid(tiles(p.q_len, kQueryTile * kWarpQueryGroups), grid.y);
            attention_warp_reuse<<<reuse_grid, kAttentionThreads, 0, stream>>>(data, static_cast<T*>(out), p, qt, kt);
            return;
#endif
            dim3 matrix_grid = grid;
            if constexpr (kHeadGroup > 0) {
                if (p.q_len <= 65535 * kQueryTile) {
                    matrix_grid = dim3(grid.y * kHeadGroup, (grid.x + kHeadGroup - 1) / kHeadGroup);
                }
            }
            if constexpr (kKvSplits > 1) {
                if (use_split_kv(p)) {
                    const dim3 split_grid(matrix_grid.x, matrix_grid.y, kKvSplits);
                    attention<T, false, false, true, true, true, true, true><<<split_grid, kAttentionThreads, 0, stream>>>(
                        data, static_cast<T*>(out), p, qt, kt);
                    const size_t rows = size_t(p.batch) * p.q_heads * p.q_len;
                    merge_kv_splits<T><<<(rows + 3) / 4, 128, 0, stream>>>(data, static_cast<T*>(out), p, rows);
                    return;
                }
            }
            attention<T, false, false, true, true, true, true><<<matrix_grid, kAttentionThreads, 0, stream>>>(
                data, static_cast<T*>(out), p, qt, kt);
            return;
        }
    }
    quantize_q();
    quantize_qk<T, kInt8Qk, false, kTokenK, kKScaleGroup><<<kv_grid, kThreads, 0, stream>>>(static_cast<const T*>(k), data.k, data.k_scale, p.kv_len);
    prepare_v<T, Smooth>(static_cast<const T*>(v), data, p, stream);
    if constexpr (!Causal && !Smooth) {
        const bool long_sequence = p.q_len >= 4096 && p.kv_len >= 4096;
        if (p.kv_len % kTile == 0) {
            // Keep the original schedule for smaller workloads, where paired
            // benchmarks showed no stable benefit from interleaving.
            if (long_sequence) {
                attention<T, false, false, true, true><<<grid, kAttentionThreads, 0, stream>>>(
                    data, static_cast<T*>(out), p, qt, kt);
            } else {
                attention<T, false, false, true><<<grid, kAttentionThreads, 0, stream>>>(
                    data, static_cast<T*>(out), p, qt, kt);
            }
            return;
        }
        if (long_sequence) {
            attention<T, false, false, true, true, true><<<grid, kAttentionThreads, 0, stream>>>(
                data, static_cast<T*>(out), p, qt, kt);
            return;
        }
    }
    attention<T, Causal, Smooth, false><<<grid, kAttentionThreads, 0, stream>>>(data, static_cast<T*>(out), p, qt, kt);
}

template <typename T>
void dispatch(const void* q, const void* k, const void* v, void* out, Workspace data,
              Problem p, bool causal, bool smooth_v, cudaStream_t stream) {
    if (causal) {
        if (smooth_v) launch<T, true, true>(q, k, v, out, data, p, stream);
        else launch<T, true, false>(q, k, v, out, data, p, stream);
    } else {
        if (smooth_v) launch<T, false, true>(q, k, v, out, data, p, stream);
        else launch<T, false, false>(q, k, v, out, data, p, stream);
    }
}

}  // namespace

extern "C" std::size_t xqt_vc_attention_sm89_workspace_size(Problem p, bool smooth_v) {
    return workspace(nullptr, p, smooth_v).bytes;
}

extern "C" cudaError_t xqt_vc_attention_sm89_forward(
    const void* q, const void* k, const void* v, void* out, void* scratch,
    Problem p, ScalarKind scalar, bool causal, bool smooth_v, cudaStream_t stream) {
    const auto data = workspace(static_cast<uint8_t*>(scratch), p, smooth_v);
    switch (scalar) {
        case ScalarKind::Fp16:
            dispatch<__half>(q, k, v, out, data, p, causal, smooth_v, stream);
            break;
        case ScalarKind::Bf16:
            dispatch<__nv_bfloat16>(q, k, v, out, data, p, causal, smooth_v, stream);
            break;
        default:
            return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
