#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/optional.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <string>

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
    cudaStream_t stream);

namespace {

static const DLDataType kBf16Type{kDLBfloat, 16, 1};
static const DLDataType kFloat32Type{kDLFloat, 32, 1};
static const DLDataType kUint8Type{kDLUInt, 8, 1};
static const DLDataType kInt8Type{kDLInt, 8, 1};

inline bool match_dtype(const DLDataType& a, const DLDataType& b) {
    return a.code == b.code && a.bits == b.bits && a.lanes == b.lanes;
}

// The kernel unpacks with PTX bfe.s32 (bit-field extract with sign extension),
// which is agnostic to the signedness of the 8-bit storage.  Accept both int8
// (runtime cache dtype) and uint8 (OScaR/HyQuant packed tensors).
bool is_packed_int8_dtype(const DLDataType& dtype) {
    return match_dtype(dtype, kUint8Type) || match_dtype(dtype, kInt8Type);
}

void require_cuda_contiguous(const tvm::ffi::TensorView& tensor, const char* name) {
    TVM_FFI_ICHECK(tensor.device().device_type == kDLCUDA) << name << " must be CUDA";
    TVM_FFI_ICHECK(tensor.is_contiguous()) << name << " must be contiguous";
}

void require_same_device(
    const tvm::ffi::TensorView& reference,
    const tvm::ffi::TensorView& tensor,
    const char* name) {
    TVM_FFI_ICHECK(
        reference.device().device_type == tensor.device().device_type &&
        reference.device().device_id == tensor.device().device_id)
        << name << " must share the CUDA device";
}

cudaStream_t get_current_stream(const tvm::ffi::TensorView& tensor) {
    void* stream_handle = TVMFFIEnvGetStream(
        static_cast<int32_t>(tensor.device().device_type),
        static_cast<int32_t>(tensor.device().device_id));
    return static_cast<cudaStream_t>(stream_handle);
}

void check_status(int status, const char* operation) {
    TVM_FFI_ICHECK(status == static_cast<int>(cudaSuccess))
        << operation << " failed: " << cudaGetErrorString(static_cast<cudaError_t>(status));
}

void hyquant_decode_forward(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k_packed,
    tvm::ffi::TensorView v_packed,
    tvm::ffi::TensorView k_scale,
    tvm::ffi::TensorView v_scale,
    tvm::ffi::TensorView k_bf16,
    tvm::ffi::TensorView v_bf16,
    tvm::ffi::TensorView part_max,
    tvm::ffi::TensorView part_sum,
    tvm::ffi::TensorView part_acc,
    tvm::ffi::TensorView out,
    double sm_scale,
    int64_t num_splits_int4,
    int64_t num_splits_bf16) {
    require_cuda_contiguous(q, "q");
    require_cuda_contiguous(k_packed, "k_packed");
    require_cuda_contiguous(v_packed, "v_packed");
    require_cuda_contiguous(k_scale, "k_scale");
    require_cuda_contiguous(v_scale, "v_scale");
    require_cuda_contiguous(k_bf16, "k_bf16");
    require_cuda_contiguous(v_bf16, "v_bf16");
    require_cuda_contiguous(part_max, "part_max");
    require_cuda_contiguous(part_sum, "part_sum");
    require_cuda_contiguous(part_acc, "part_acc");
    require_cuda_contiguous(out, "out");

    require_same_device(q, k_packed, "k_packed");
    require_same_device(q, v_packed, "v_packed");
    require_same_device(q, k_scale, "k_scale");
    require_same_device(q, v_scale, "v_scale");
    require_same_device(q, k_bf16, "k_bf16");
    require_same_device(q, v_bf16, "v_bf16");
    require_same_device(q, part_max, "part_max");
    require_same_device(q, part_sum, "part_sum");
    require_same_device(q, part_acc, "part_acc");
    require_same_device(q, out, "out");

    TVM_FFI_ICHECK(match_dtype(q.dtype(), kBf16Type)) << "q must be bfloat16";
    TVM_FFI_ICHECK(q.ndim() == 2) << "q must be [num_q_heads, head_dim]";
    TVM_FFI_ICHECK(q.size(1) == 128) << "Native HyQuant kernel targets head_dim=128";

    TVM_FFI_ICHECK(is_packed_int8_dtype(k_packed.dtype())) << "k_packed must be int8 or uint8";
    TVM_FFI_ICHECK(k_packed.ndim() == 3) << "k_packed must be [kv_heads, max_len, 64]";
    TVM_FFI_ICHECK(k_packed.size(2) == 64) << "k_packed last dim must be 64";

    TVM_FFI_ICHECK(is_packed_int8_dtype(v_packed.dtype())) << "v_packed must be int8 or uint8";
    TVM_FFI_ICHECK(v_packed.ndim() == 3 && v_packed.size(2) == 64)
        << "v_packed must be [kv_heads, max_len, 64]";

    TVM_FFI_ICHECK(match_dtype(k_scale.dtype(), kFloat32Type)) << "k_scale must be float32";
    TVM_FFI_ICHECK(k_scale.ndim() == 2) << "k_scale must be [kv_heads, N_quant]";

    TVM_FFI_ICHECK(match_dtype(v_scale.dtype(), kFloat32Type)) << "v_scale must be float32";
    TVM_FFI_ICHECK(v_scale.ndim() == 2) << "v_scale must be [kv_heads, N_quant]";

    TVM_FFI_ICHECK(match_dtype(k_bf16.dtype(), kBf16Type)) << "k_bf16 must be bfloat16";
    TVM_FFI_ICHECK(k_bf16.ndim() == 3 && k_bf16.size(2) == 128)
        << "k_bf16 must be [kv_heads, N_bf16, 128]";

    TVM_FFI_ICHECK(match_dtype(v_bf16.dtype(), kBf16Type)) << "v_bf16 must be bfloat16";
    TVM_FFI_ICHECK(v_bf16.ndim() == 3 && v_bf16.size(2) == 128)
        << "v_bf16 must be [kv_heads, N_bf16, 128]";

    const int64_t num_q_heads = q.size(0);
    const int64_t num_kv_heads = k_packed.size(0);
    const int64_t max_len = k_packed.size(1);
    const int64_t N_quant = k_scale.size(1);
    const int64_t N_bf16 = k_bf16.size(1);
    const int64_t total_splits = num_splits_int4 + num_splits_bf16;

    TVM_FFI_ICHECK(num_q_heads > 0 && num_kv_heads > 0)
        << "query and KV head counts must be positive";
    TVM_FFI_ICHECK(num_q_heads % num_kv_heads == 0)
        << "num_q_heads must be divisible by num_kv_heads for GQA";
    TVM_FFI_ICHECK(num_splits_int4 > 0 && num_splits_bf16 > 0)
        << "split counts must be positive";
    TVM_FFI_ICHECK(total_splits > 0) << "total split count must be positive";
    TVM_FFI_ICHECK(k_packed.size(0) == v_packed.size(0)) << "kv head mismatch";
    TVM_FFI_ICHECK(k_packed.size(1) == v_packed.size(1))
        << "packed KV length mismatch";
    TVM_FFI_ICHECK(k_scale.size(0) == num_kv_heads && v_scale.size(0) == num_kv_heads)
        << "scale kv head mismatch";
    TVM_FFI_ICHECK(k_scale.size(1) == v_scale.size(1)) << "scale length mismatch";
    TVM_FFI_ICHECK(k_bf16.size(0) == num_kv_heads && v_bf16.size(0) == num_kv_heads)
        << "bf16 kv head mismatch";
    TVM_FFI_ICHECK(k_bf16.size(1) == v_bf16.size(1)) << "bf16 KV length mismatch";
    TVM_FFI_ICHECK(k_scale.size(1) == max_len && v_scale.size(1) == max_len)
        << "scale length mismatch with packed cache";

    TVM_FFI_ICHECK(match_dtype(part_max.dtype(), kFloat32Type)) << "part_max must be float32";
    TVM_FFI_ICHECK(part_max.ndim() == 2 && part_max.size(0) == num_q_heads && part_max.size(1) == total_splits)
        << "part_max shape mismatch";

    TVM_FFI_ICHECK(match_dtype(part_sum.dtype(), kFloat32Type)) << "part_sum must be float32";
    TVM_FFI_ICHECK(part_sum.ndim() == 2 && part_sum.size(0) == num_q_heads && part_sum.size(1) == total_splits)
        << "part_sum shape mismatch";

    TVM_FFI_ICHECK(match_dtype(part_acc.dtype(), kFloat32Type)) << "part_acc must be float32";
    TVM_FFI_ICHECK(part_acc.ndim() == 3 && part_acc.size(0) == num_q_heads &&
                   part_acc.size(1) == total_splits && part_acc.size(2) == 128)
        << "part_acc shape mismatch";

    TVM_FFI_ICHECK(match_dtype(out.dtype(), kBf16Type)) << "out must be bfloat16";
    TVM_FFI_ICHECK(out.ndim() == 2 && out.size(0) == num_q_heads && out.size(1) == 128)
        << "out shape mismatch";

    cudaSetDevice(static_cast<int>(q.device().device_id));
    hyquant_decode_sm89_forward(
        q.data_ptr(),
        k_packed.data_ptr(),
        v_packed.data_ptr(),
        k_scale.data_ptr(),
        v_scale.data_ptr(),
        k_bf16.data_ptr(),
        v_bf16.data_ptr(),
        part_max.data_ptr(),
        part_sum.data_ptr(),
        part_acc.data_ptr(),
        out.data_ptr(),
        static_cast<float>(sm_scale),
        static_cast<int>(N_quant),
        static_cast<int>(N_bf16),
        static_cast<int>(num_q_heads),
        static_cast<int>(num_kv_heads),
        static_cast<int>(max_len),
        static_cast<int>(num_splits_int4),
        static_cast<int>(num_splits_bf16),
        get_current_stream(q));
}

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(hyquant_decode_forward, hyquant_decode_forward);
