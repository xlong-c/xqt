#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>

namespace xqt::vc_attention_sm89 {

inline constexpr int kHeadDim = 128;
inline constexpr std::size_t kWorkspaceAlignment = 16;

struct Problem {
    int batch;
    int q_heads;
    int kv_heads;
    int q_len;
    int kv_len;
};

enum class ScalarKind { Fp16, Bf16 };

}  // namespace xqt::vc_attention_sm89

extern "C" std::size_t xqt_vc_attention_sm89_workspace_size(
    xqt::vc_attention_sm89::Problem problem, bool smooth_v);

extern "C" cudaError_t xqt_vc_attention_sm89_forward(
    const void* q,
    const void* k,
    const void* v,
    void* output,
    void* scratch,
    xqt::vc_attention_sm89::Problem problem,
    xqt::vc_attention_sm89::ScalarKind scalar,
    bool causal,
    bool smooth_v,
    cudaStream_t stream);
