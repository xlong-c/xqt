#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include "qk_int_sv_f8_cuda_sm89.cuh"

namespace {

template <bool ExpCast, ComputeUnit Denominator, int ProbShiftQuarters = 0, bool NearestInteger = false, bool NormalRound = false, int RebaseMode = 0, bool CenterValue = false, int Encoder = 0, int QueryTile = 128, int WarpQueries = 32, int Short512 = 0, int KeyTile = 64>
void launch(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out,
            torch::Tensor qs, torch::Tensor ks, torch::Tensor vs, torch::Tensor vm, int repeat, bool configure) {
  constexpr int D = 128;
  constexpr int q_tile = QueryTile, k_tile = KeyTile, warp_q = WarpQueries;
  constexpr size_t shared = q_tile * D * sizeof(int8_t) + 2 * k_tile * D * sizeof(int8_t);
  auto kernel = qk_int_sv_f8_attn_kernel<q_tile, k_tile, warp_q, k_tile, D, DataType::kInt8,
      QuantGranularity::kPerThread, QuantGranularity::kPerThread, float, true, __nv_bfloat16,
      Denominator, MaskMode::kNone, false, true, CenterValue, true, ExpCast, ProbShiftQuarters, NearestInteger, NormalRound, RebaseMode, Encoder, Short512>;
  if constexpr (Short512) TORCH_CHECK(q.size(2) == 512 && k.size(2) == 512);
  if (configure) C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
  const auto stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
  const dim3 grid(div_ceil(q.size(2), q_tile), q.size(1), q.size(0));
  const dim3 block(32, q_tile / warp_q);
  for (int it = 0; it < repeat; ++it) {
    kernel<<<grid, block, shared, stream>>>(
      q.data_ptr<int8_t>(), k.data_ptr<int8_t>(), reinterpret_cast<int8_t*>(v.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), nullptr,
      qs.data_ptr<float>(), ks.data_ptr<float>(), vs.data_ptr<float>(), CenterValue ? vm.data_ptr<float>() : nullptr,
      q.size(2), k.size(2), q.size(1) / k.size(1),
      q.stride(0), q.stride(2), q.stride(1), k.stride(0), k.stride(2), k.stride(1),
      v.stride(0), v.stride(1), v.stride(2), out.stride(0), out.stride(2), out.stride(1),
      0.08838834764831845f);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out,
             torch::Tensor qs, torch::Tensor ks, torch::Tensor vs, torch::Tensor vm, int mode, int repeat, bool configure) {
  TORCH_CHECK(q.is_cuda() && q.size(3) == 128 && out.scalar_type() == torch::kBFloat16);
  if (mode == 9) launch<true, ComputeUnit::kTensorCore, 0, true, true, 2, true, 0, 128, 32>(q, k, v, out, qs, ks, vs, vm, repeat, configure);
  else if (mode == 15) launch<true, ComputeUnit::kTensorCore, 0, true, true, 2, true, 6, 128, 32>(q, k, v, out, qs, ks, vs, vm, repeat, configure);
  else if (mode == 17) launch<true, ComputeUnit::kTensorCore, 0, true, true, 2, true, 0, 64, 16>(q, k, v, out, qs, ks, vs, vm, repeat, configure);
  else if (mode == 18) launch<true, ComputeUnit::kTensorCore, 0, true, true, 2, true, 6, 64, 16>(q, k, v, out, qs, ks, vs, vm, repeat, configure);
  else if (mode == 19) launch<true, ComputeUnit::kTensorCore, 0, true, true, 2, true, 0, 64, 32>(q, k, v, out, qs, ks, vs, vm, repeat, configure);
  else if (mode == 20) launch<true, ComputeUnit::kTensorCore, 0, true, true, 2, true, 6, 64, 32>(q, k, v, out, qs, ks, vs, vm, repeat, configure);
  else if (mode == 21) launch<true, ComputeUnit::kTensorCore, 0, true, true, 2, true, 6, 32, 16>(q, k, v, out, qs, ks, vs, vm, repeat, configure);
  else if (mode == 22) launch<true, ComputeUnit::kTensorCore, 0, true, true, 2, true, 6, 32, 32>(q, k, v, out, qs, ks, vs, vm, repeat, configure);
  else if (mode == 23) launch<true, ComputeUnit::kTensorCore, 0, true, true, 2, true, 6, 16, 16>(q, k, v, out, qs, ks, vs, vm, repeat, configure);
  else if (mode == 24) launch<true, ComputeUnit::kTensorCore, 0, true, true, 2, true, 6, 64, 16, 1>(q, k, v, out, qs, ks, vs, vm, repeat, configure);
  else if (mode == 25) launch<true, ComputeUnit::kTensorCore, 0, true, true, 0, true, 6, 64, 16, 1>(q, k, v, out, qs, ks, vs, vm, repeat, configure);
  else if (mode == 26) launch<true, ComputeUnit::kTensorCore, 0, true, true, 2, true, 6, 32, 16, 1>(q, k, v, out, qs, ks, vs, vm, repeat, configure);
  else if (mode == 27) launch<true, ComputeUnit::kTensorCore, 0, true, true, 0, true, 6, 32, 16, 1>(q, k, v, out, qs, ks, vs, vm, repeat, configure);
  else if (mode == 28) launch<true, ComputeUnit::kTensorCore, 0, true, true, 0, true, 6, 64, 16, 1, 128>(q, k, v, out, qs, ks, vs, vm, repeat, configure);
  else if (mode == 29) launch<true, ComputeUnit::kTensorCore, 0, true, true, 0, true, 6, 32, 16, 1, 128>(q, k, v, out, qs, ks, vs, vm, repeat, configure);
  else if (mode == 30) launch<true, ComputeUnit::kTensorCore, 0, true, true, 0, true, 6, 64, 16, 2, 128>(q, k, v, out, qs, ks, vs, vm, repeat, configure);
  else TORCH_CHECK(false, "invalid ExpCast probe mode");
}

__global__ void empty_kernel() {}

void empty(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out,
           torch::Tensor qs, torch::Tensor ks, torch::Tensor vs, torch::Tensor vm,
           int mode, int repeat, bool configure) {
  const auto stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
  const int tile = mode == 15 ? 128 : 64;
  const int warps = mode == 20 ? 2 : 4;
  for (int it = 0; it < repeat; ++it) {
    empty_kernel<<<dim3(div_ceil(q.size(2), tile), q.size(1), q.size(0)), dim3(32, warps), 0, stream>>>();
  }
  if (repeat > 0) C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &forward);
  m.def("empty", &empty);
}
