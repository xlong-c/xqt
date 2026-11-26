#include "vc_attention_sm89_launch.cuh"

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include <cstdint>

namespace {

using tvm::ffi::TensorView;
using xqt::vc_attention_sm89::kHeadDim;
using xqt::vc_attention_sm89::kWorkspaceAlignment;
using xqt::vc_attention_sm89::Problem;
using xqt::vc_attention_sm89::ScalarKind;

constexpr DLDataType kFp16{kDLFloat, 16, 1};
constexpr DLDataType kBf16{kDLBfloat, 16, 1};
constexpr DLDataType kUint8{kDLUInt, 8, 1};

bool same_dtype(DLDataType a, DLDataType b) {
    return a.code == b.code && a.bits == b.bits && a.lanes == b.lanes;
}

void check_cuda(cudaError_t status) {
    TVM_FFI_ICHECK(status == cudaSuccess) << "SM89 VC Attention CUDA: " << cudaGetErrorString(status);
}

class DeviceGuard {
public:
    explicit DeviceGuard(int device) {
        check_cuda(cudaGetDevice(&previous_));
        changed_ = previous_ != device;
        if (changed_) check_cuda(cudaSetDevice(device));
    }
    ~DeviceGuard() { if (changed_) cudaSetDevice(previous_); }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

private:
    int previous_;
    bool changed_;
};

void require_tensor(TensorView tensor, DLDevice device, DLDataType dtype, int ndim, const char* name) {
    TVM_FFI_ICHECK(tensor.device().device_type == kDLCUDA && tensor.device().device_id == device.device_id)
        << name << " must be on the query CUDA device";
    TVM_FFI_ICHECK(tensor.ndim() == ndim && tensor.is_contiguous())
        << name << " must be contiguous with rank " << ndim;
    TVM_FFI_ICHECK(same_dtype(tensor.dtype(), dtype)) << name << " has an unsupported dtype";
}

void* aligned_ptr(TensorView tensor, std::size_t alignment, const char* name) {
    TVM_FFI_ICHECK(tensor.data_ptr() != nullptr) << name << " is null";
    auto* data = static_cast<uint8_t*>(tensor.data_ptr()) + tensor.byte_offset();
    TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(data) % alignment == 0) << name << " is unaligned";
    return data;
}

Problem require_problem(TensorView q, TensorView k) {
    const auto dtype = q.dtype();
    TVM_FFI_ICHECK(same_dtype(dtype, kFp16) || same_dtype(dtype, kBf16))
        << "VC Attention requires float16 or bfloat16";
    require_tensor(q, q.device(), dtype, 4, "query");
    require_tensor(k, q.device(), dtype, 4, "key");
    const int64_t batch = q.size(0), q_heads = q.size(1), kv_heads = k.size(1);
    const int64_t q_len = q.size(2), kv_len = k.size(2);
    TVM_FFI_ICHECK(batch > 0 && batch <= 65535 && q_heads > 0 && q_heads <= 65535 / batch &&
                   kv_heads > 0 && q_heads % kv_heads == 0 && k.size(0) == batch &&
                   q_len > 0 && q_len <= (1 << 24) && kv_len > 0 && kv_len <= (1 << 24) &&
                   q.size(3) == kHeadDim && k.size(3) == kHeadDim)
        << "VC Attention requires supported, nonempty [B,H,S,128] shapes";
    return {int(batch), int(q_heads), int(kv_heads), int(q_len), int(kv_len)};
}

int64_t workspace_size(TensorView q, TensorView k, bool smooth_v) {
    return xqt_vc_attention_sm89_workspace_size(require_problem(q, k), smooth_v);
}

void forward_out(TensorView q, TensorView k, TensorView v, TensorView output,
                 TensorView scratch, bool causal, bool smooth_v) {
    const auto problem = require_problem(q, k);
    const auto device = q.device();
    require_tensor(v, device, k.dtype(), 4, "value");
    require_tensor(output, device, q.dtype(), 4, "output");
    require_tensor(scratch, device, kUint8, 1, "workspace");
    for (int i = 0; i < 4; ++i) {
        TVM_FFI_ICHECK(v.size(i) == k.size(i) && output.size(i) == q.size(i))
            << "VC Attention K/V or Q/output shape mismatch";
    }
    const auto bytes = xqt_vc_attention_sm89_workspace_size(problem, smooth_v);
    TVM_FFI_ICHECK(scratch.size(0) >= 0 && std::size_t(scratch.size(0)) >= bytes)
        << "VC Attention workspace is too small";
    const auto scalar = same_dtype(q.dtype(), kBf16) ? ScalarKind::Bf16 : ScalarKind::Fp16;
    const DeviceGuard guard(device.device_id);
    const auto stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device.device_id));
    check_cuda(xqt_vc_attention_sm89_forward(
        aligned_ptr(q, 2, "query"), aligned_ptr(k, 2, "key"), aligned_ptr(v, 2, "value"),
        aligned_ptr(output, 2, "output"), aligned_ptr(scratch, kWorkspaceAlignment, "workspace"),
        problem, scalar, causal, smooth_v, stream));
}

int64_t abi_version() { return 1; }

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(abi_version, abi_version);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(workspace_size, workspace_size);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(forward_out, forward_out);
