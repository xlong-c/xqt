/*
 * SM89 W2A16 GEMV Decode Kernel with Template Metaprogramming.
 *
 * Implements ultra-fast 2-bit weight-only decode GEMV for M in [1, 8] on SM89
 * (Ada Lovelace). Features 128-bit aligned vector memory loads (uint4 / 16 bytes
 * per load, fetching 64 2-bit weights), on-the-fly register unpacking via
 * magic float exponent bit manipulation, warp shuffle reduction, and compile-time
 * zero-branch specialization for batch size, bias epilogue, and symmetric offset.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace {

constexpr int kWarpSize = 32;
constexpr int kBlockSize = 128;
constexpr int kOutputsPerBlock = 2;
constexpr int kOutputInterleave = 4;
constexpr int kGroupSize = 64;
constexpr int kElementsPerThread = 64;

template <typename T>
struct Pair;

template <>
struct Pair<half> {
    using type = half2;
};

template <>
struct Pair<__nv_bfloat16> {
    using type = __nv_bfloat162;
};

template <typename T>
__device__ __forceinline__ typename Pair<T>::type broadcast_pair(T value);

template <>
__device__ __forceinline__ half2 broadcast_pair(half value) {
    return __half2half2(value);
}

template <>
__device__ __forceinline__ __nv_bfloat162 broadcast_pair(__nv_bfloat16 value) {
    return __bfloat162bfloat162(value);
}

template <typename PairT>
__device__ __forceinline__ float2 multiply_to_float2(PairT left, PairT right);

template <>
__device__ __forceinline__ float2 multiply_to_float2(half2 left, half2 right) {
    return __half22float2(__hmul2(left, right));
}

template <>
__device__ __forceinline__ float2 multiply_to_float2(
    __nv_bfloat162 left,
    __nv_bfloat162 right) {
    return __bfloat1622float2(__hmul2(left, right));
}

template <typename PairT>
__device__ __forceinline__ PairT fused_multiply_add(
    PairT left,
    PairT right,
    PairT addend);

template <>
__device__ __forceinline__ half2 fused_multiply_add(
    half2 left,
    half2 right,
    half2 addend) {
    return __hfma2(left, right, addend);
}

template <>
__device__ __forceinline__ __nv_bfloat162 fused_multiply_add(
    __nv_bfloat162 left,
    __nv_bfloat162 right,
    __nv_bfloat162 addend) {
    return __hfma2(left, right, addend);
}

template <typename T>
__device__ __forceinline__ T from_float(float value);

template <>
__device__ __forceinline__ half from_float(float value) {
    return __float2half_rn(value);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_float(float value) {
    return __float2bfloat16_rn(value);
}

template <typename T>
__device__ __forceinline__ T add_in_output_dtype(T left, T right);

template <>
__device__ __forceinline__ half add_in_output_dtype(half left, half right) {
    return __hadd(left, right);
}

template <>
__device__ __forceinline__ __nv_bfloat16 add_in_output_dtype(
    __nv_bfloat16 left,
    __nv_bfloat16 right) {
    return __hadd(left, right);
}

template <typename T>
__device__ __forceinline__ constexpr uint32_t magic_constant();

template <>
__device__ __forceinline__ constexpr uint32_t magic_constant<half>() {
    return 0x64006400;  // 1024.0 in fp16
}

template <>
__device__ __forceinline__ constexpr uint32_t magic_constant<__nv_bfloat16>() {
    return 0x43004300;  // 128.0 in bf16
}

template <typename PairT>
__device__ __forceinline__ PairT subtract_magic(PairT magic_pair);

template <>
__device__ __forceinline__ half2 subtract_magic(half2 magic_pair) {
    constexpr uint32_t top_magic = 0x64006400;
    half2 result;
    asm volatile(
        "sub.f16x2 %0, %1, %2;\n"
        : "=r"(reinterpret_cast<uint32_t&>(result))
        : "r"(reinterpret_cast<uint32_t const&>(magic_pair)), "r"(top_magic));
    return result;
}

template <>
__device__ __forceinline__ __nv_bfloat162 subtract_magic(__nv_bfloat162 magic_pair) {
    constexpr uint32_t bias = 0xc300c300;
    constexpr uint32_t one = 0x3f803f80;
    __nv_bfloat162 result;
    asm volatile(
        "fma.rn.bf16x2 %0, %1, %2, %3;\n"
        : "=r"(reinterpret_cast<uint32_t&>(result))
        : "r"(reinterpret_cast<uint32_t const&>(magic_pair)), "r"(one), "r"(bias));
    return result;
}

template <int Count>
__device__ __forceinline__ void warp_reduce_w2(
    float (&partial)[Count],
    float (*shared)[Count * kOutputInterleave]) {
#pragma unroll
    for (int index = 0; index < Count; ++index) {
        partial[index] += __shfl_xor_sync(0xffffffff, partial[index], 16);
        partial[index] += __shfl_xor_sync(0xffffffff, partial[index], 8);
        partial[index] += __shfl_xor_sync(0xffffffff, partial[index], 4);
    }
    int const warp = threadIdx.x / kWarpSize;
    int const lane = threadIdx.x % kWarpSize;
    if (lane < kOutputInterleave) {
#pragma unroll
        for (int index = 0; index < Count; ++index) {
            shared[warp][index * kOutputInterleave + lane] = partial[index];
        }
    }
    __syncthreads();
}

template <typename T, int Batch, bool HasBias, bool HasZero>
__global__ void w2a16_decode_gemv_kernel(
    const T* __restrict__ inputs,
    const uint32_t* __restrict__ weight,
    const T* __restrict__ scales,
    const T* __restrict__ zeros,
    const T* __restrict__ bias,
    T* __restrict__ outputs,
    int input_channels,
    int output_channels) {
    using PairT = typename Pair<T>::type;
    constexpr int output_count = kOutputsPerBlock * Batch;
    constexpr uint32_t kMagic = magic_constant<T>();

    alignas(16) T local_inputs[kElementsPerThread];
    alignas(16) uint32_t local_qweights[4];
    float partial[output_count]{};
    __shared__ float reduction[kBlockSize / kWarpSize][output_count * kOutputInterleave];

    int const block_output_offset =
        blockIdx.x * (kOutputsPerBlock * kOutputInterleave);
    int const thread_output_offset = threadIdx.x % kOutputInterleave;
    int const input_k_offset =
        (threadIdx.x / kOutputInterleave) * kElementsPerThread;
    int const num_k_tiles = input_channels / kGroupSize;
    int const input_forward =
        (kBlockSize / kOutputInterleave) * kElementsPerThread;

    for (int k_base = 0; k_base < input_channels; k_base += input_forward) {
        int const current_k = k_base + input_k_offset;
        if (current_k < input_channels) {
            int const t = current_k / kGroupSize;

#pragma unroll
        for (int b = 0; b < Batch; ++b) {
            const T* in_ptr = inputs + b * input_channels + current_k;
#pragma unroll
            for (int i = 0; i < kElementsPerThread / 8; ++i) {
                *reinterpret_cast<float4*>(local_inputs + i * 8) =
                    *reinterpret_cast<const float4*>(in_ptr + i * 8);
            }

#pragma unroll
            for (int out_idx = 0; out_idx < kOutputsPerBlock; ++out_idx) {
                int const out_ch =
                    block_output_offset + out_idx * kOutputInterleave +
                    thread_output_offset;

                int const uint4_idx =
                    blockIdx.x * (kOutputsPerBlock * num_k_tiles * kOutputInterleave) +
                    out_idx * (num_k_tiles * kOutputInterleave) +
                    t * kOutputInterleave + thread_output_offset;

                *reinterpret_cast<uint4*>(local_qweights) =
                    *reinterpret_cast<const uint4*>(weight + uint4_idx * 4);

                T scale_val = scales[t * output_channels + out_ch];
                PairT scale_pair = broadcast_pair(scale_val);

                T scaled_zero_val;
                if constexpr (HasZero) {
                    T zero_val = zeros[t * output_channels + out_ch];
                    scaled_zero_val = from_float<T>(
                        -static_cast<float>(zero_val) * static_cast<float>(scale_val));
                } else {
                    scaled_zero_val = from_float<T>(
                        -2.0f * static_cast<float>(scale_val));
                }
                PairT scaled_zero_pair = broadcast_pair(scaled_zero_val);

                int const partial_idx = b * kOutputsPerBlock + out_idx;

#pragma unroll
                for (int word = 0; word < 4; ++word) {
                    uint32_t const w_word = local_qweights[word];
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        uint32_t const pair_bits =
                            (w_word >> (2 * p)) & 0x00030003;
                        uint32_t const magic_bits = kMagic | pair_bits;
                        PairT const magic_p =
                            *reinterpret_cast<const PairT*>(&magic_bits);
                        PairT const v_p = subtract_magic<PairT>(magic_p);
                        PairT dequant = fused_multiply_add(
                            v_p,
                            scale_pair,
                            scaled_zero_pair);
                        PairT in_pair = *reinterpret_cast<const PairT*>(
                            local_inputs + word * 16 + p * 2);
                        float2 prod = multiply_to_float2(dequant, in_pair);
                        partial[partial_idx] += prod.x + prod.y;
                    }
                }
            }
        }
    }
}

    warp_reduce_w2(partial, reduction);

    if (threadIdx.x < output_count * kOutputInterleave) {
        int const b = threadIdx.x / (kOutputsPerBlock * kOutputInterleave);
        int const out_elem =
            threadIdx.x % (kOutputsPerBlock * kOutputInterleave);
        float val = 0.0f;
#pragma unroll
        for (int w = 0; w < kBlockSize / kWarpSize; ++w) {
            val += reduction[w][threadIdx.x];
        }
        T result = from_float<T>(val);
        if constexpr (HasBias) {
            result = add_in_output_dtype(
                result,
                bias[block_output_offset + out_elem]);
        }
        outputs[b * output_channels + block_output_offset + out_elem] = result;
    }
}

__device__ __forceinline__ uint32_t get_canonical_2bit(
    const uint8_t* canonical,
    int k_bytes_per_row,
    int ch,
    int k) {
    uint8_t const byte_val = canonical[ch * k_bytes_per_row + k / 4];
    int const shift = (k % 4) * 2;
    return (byte_val >> shift) & 0x03;
}

__global__ void pack_w2a16_kernel(
    const uint8_t* __restrict__ canonical,
    uint32_t* __restrict__ interleaved,
    int output_channels,
    int input_channels) {
    int const num_blocks = output_channels / (kOutputsPerBlock * kOutputInterleave);
    int const num_k_tiles = input_channels / kGroupSize;
    int const total_uint4 =
        num_blocks * kOutputsPerBlock * num_k_tiles * kOutputInterleave;
    int const k_bytes_per_row = input_channels / 4;

    for (int uint4_idx = blockIdx.x * blockDim.x + threadIdx.x;
         uint4_idx < total_uint4;
         uint4_idx += blockDim.x * gridDim.x) {
        int const b =
            uint4_idx / (kOutputsPerBlock * num_k_tiles * kOutputInterleave);
        int const rem0 =
            uint4_idx % (kOutputsPerBlock * num_k_tiles * kOutputInterleave);
        int const out_idx = rem0 / (num_k_tiles * kOutputInterleave);
        int const rem1 = rem0 % (num_k_tiles * kOutputInterleave);
        int const t = rem1 / kOutputInterleave;
        int const lane = rem1 % kOutputInterleave;

        int const channel =
            b * (kOutputsPerBlock * kOutputInterleave) +
            out_idx * kOutputInterleave + lane;

        uint32_t words[4]{};
#pragma unroll
        for (int word = 0; word < 4; ++word) {
            int const k_base = t * kGroupSize + word * 16;
            uint32_t w_val = 0;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                int const keven = k_base + 2 * p;
                int const kodd = k_base + 2 * p + 1;
                uint32_t const v_even = get_canonical_2bit(
                    canonical, k_bytes_per_row, channel, keven);
                uint32_t const v_odd = get_canonical_2bit(
                    canonical, k_bytes_per_row, channel, kodd);
                w_val |= (v_even << (2 * p));
                w_val |= (v_odd << (16 + 2 * p));
            }
            words[word] = w_val;
        }
        *reinterpret_cast<uint4*>(interleaved + uint4_idx * 4) =
            *reinterpret_cast<uint4*>(words);
    }
}

template <typename T, bool HasBias, bool HasZero>
int launch_w2a16_decode(
    const void* inputs,
    const void* qweight,
    const void* scales,
    const void* zeros,
    const void* bias,
    void* outputs,
    int m,
    int n,
    int k,
    cudaStream_t stream) {
    dim3 const blocks(n / (kOutputsPerBlock * kOutputInterleave));
    dim3 const threads(kBlockSize);

    switch (m) {
        case 1:
            w2a16_decode_gemv_kernel<T, 1, HasBias, HasZero>
                <<<blocks, threads, 0, stream>>>(
                    static_cast<const T*>(inputs),
                    static_cast<const uint32_t*>(qweight),
                    static_cast<const T*>(scales),
                    static_cast<const T*>(zeros),
                    static_cast<const T*>(bias),
                    static_cast<T*>(outputs),
                    k,
                    n);
            break;
        case 2:
            w2a16_decode_gemv_kernel<T, 2, HasBias, HasZero>
                <<<blocks, threads, 0, stream>>>(
                    static_cast<const T*>(inputs),
                    static_cast<const uint32_t*>(qweight),
                    static_cast<const T*>(scales),
                    static_cast<const T*>(zeros),
                    static_cast<const T*>(bias),
                    static_cast<T*>(outputs),
                    k,
                    n);
            break;
        case 3:
            w2a16_decode_gemv_kernel<T, 3, HasBias, HasZero>
                <<<blocks, threads, 0, stream>>>(
                    static_cast<const T*>(inputs),
                    static_cast<const uint32_t*>(qweight),
                    static_cast<const T*>(scales),
                    static_cast<const T*>(zeros),
                    static_cast<const T*>(bias),
                    static_cast<T*>(outputs),
                    k,
                    n);
            break;
        case 4:
            w2a16_decode_gemv_kernel<T, 4, HasBias, HasZero>
                <<<blocks, threads, 0, stream>>>(
                    static_cast<const T*>(inputs),
                    static_cast<const uint32_t*>(qweight),
                    static_cast<const T*>(scales),
                    static_cast<const T*>(zeros),
                    static_cast<const T*>(bias),
                    static_cast<T*>(outputs),
                    k,
                    n);
            break;
        case 5:
            w2a16_decode_gemv_kernel<T, 5, HasBias, HasZero>
                <<<blocks, threads, 0, stream>>>(
                    static_cast<const T*>(inputs),
                    static_cast<const uint32_t*>(qweight),
                    static_cast<const T*>(scales),
                    static_cast<const T*>(zeros),
                    static_cast<const T*>(bias),
                    static_cast<T*>(outputs),
                    k,
                    n);
            break;
        case 6:
            w2a16_decode_gemv_kernel<T, 6, HasBias, HasZero>
                <<<blocks, threads, 0, stream>>>(
                    static_cast<const T*>(inputs),
                    static_cast<const uint32_t*>(qweight),
                    static_cast<const T*>(scales),
                    static_cast<const T*>(zeros),
                    static_cast<const T*>(bias),
                    static_cast<T*>(outputs),
                    k,
                    n);
            break;
        case 7:
            w2a16_decode_gemv_kernel<T, 7, HasBias, HasZero>
                <<<blocks, threads, 0, stream>>>(
                    static_cast<const T*>(inputs),
                    static_cast<const uint32_t*>(qweight),
                    static_cast<const T*>(scales),
                    static_cast<const T*>(zeros),
                    static_cast<const T*>(bias),
                    static_cast<T*>(outputs),
                    k,
                    n);
            break;
        case 8:
            w2a16_decode_gemv_kernel<T, 8, HasBias, HasZero>
                <<<blocks, threads, 0, stream>>>(
                    static_cast<const T*>(inputs),
                    static_cast<const uint32_t*>(qweight),
                    static_cast<const T*>(scales),
                    static_cast<const T*>(zeros),
                    static_cast<const T*>(bias),
                    static_cast<T*>(outputs),
                    k,
                    n);
            break;
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" int xqt_w2a16_sm89_pack(
    const void* canonical,
    void* interleaved,
    int output_channels,
    int input_channels,
    cudaStream_t stream) {
    if (output_channels % (kOutputsPerBlock * kOutputInterleave) != 0 ||
        input_channels % kGroupSize != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    int const num_blocks =
        output_channels / (kOutputsPerBlock * kOutputInterleave);
    int const num_k_tiles = input_channels / kGroupSize;
    int const total_uint4 =
        num_blocks * kOutputsPerBlock * num_k_tiles * kOutputInterleave;

    dim3 const threads(256);
    dim3 const blocks((total_uint4 + 255) / 256);
    pack_w2a16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t*>(canonical),
        static_cast<uint32_t*>(interleaved),
        output_channels,
        input_channels);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int xqt_w2a16_sm89_decode(
    const void* inputs,
    const void* qweight,
    const void* scales,
    const void* zeros,
    void* outputs,
    int m,
    int n,
    int k,
    int scalar_kind,
    cudaStream_t stream) {
    if (n % (kOutputsPerBlock * kOutputInterleave) != 0 || k % kGroupSize != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (scalar_kind == 0) {
        if (zeros != nullptr) {
            return launch_w2a16_decode<half, false, true>(
                inputs, qweight, scales, zeros, nullptr, outputs, m, n, k, stream);
        } else {
            return launch_w2a16_decode<half, false, false>(
                inputs, qweight, scales, nullptr, nullptr, outputs, m, n, k, stream);
        }
    } else if (scalar_kind == 1) {
        if (zeros != nullptr) {
            return launch_w2a16_decode<__nv_bfloat16, false, true>(
                inputs, qweight, scales, zeros, nullptr, outputs, m, n, k, stream);
        } else {
            return launch_w2a16_decode<__nv_bfloat16, false, false>(
                inputs, qweight, scales, nullptr, nullptr, outputs, m, n, k, stream);
        }
    }
    return static_cast<int>(cudaErrorInvalidValue);
}

extern "C" int xqt_w2a16_sm89_decode_bias(
    const void* inputs,
    const void* qweight,
    const void* scales,
    const void* zeros,
    const void* bias,
    void* outputs,
    int m,
    int n,
    int k,
    int scalar_kind,
    cudaStream_t stream) {
    if (n % (kOutputsPerBlock * kOutputInterleave) != 0 || k % kGroupSize != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (scalar_kind == 0) {
        if (zeros != nullptr) {
            return launch_w2a16_decode<half, true, true>(
                inputs, qweight, scales, zeros, bias, outputs, m, n, k, stream);
        } else {
            return launch_w2a16_decode<half, true, false>(
                inputs, qweight, scales, nullptr, bias, outputs, m, n, k, stream);
        }
    } else if (scalar_kind == 1) {
        if (zeros != nullptr) {
            return launch_w2a16_decode<__nv_bfloat16, true, true>(
                inputs, qweight, scales, zeros, bias, outputs, m, n, k, stream);
        } else {
            return launch_w2a16_decode<__nv_bfloat16, true, false>(
                inputs, qweight, scales, nullptr, bias, outputs, m, n, k, stream);
        }
    }
    return static_cast<int>(cudaErrorInvalidValue);
}

extern "C" const char* xqt_w2a16_sm89_version() {
    return "xqt-w2a16-sm89-v1";
}
