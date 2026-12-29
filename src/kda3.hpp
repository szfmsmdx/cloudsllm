#pragma once
#include "cloudsllm/kda_prefill.cuh"
#include <memory>

// TP8 K3.1 chunked prefill. Packed weight rows and projected columns:
// Q,K,V,G [1536 each], f_a [128], beta [12], padding [4].
namespace cloudsllm::kda {
inline constexpr int joint_pitch = 6288;
inline bool joint_shape(int batch, int steps, int heads) {
    return heads == 12 && batch >= 1 && batch <= 48 && steps >= 64 &&
           steps <= 4096 && (batch * steps == 2048 || batch * steps == 4096);
}
// Only the opt-in, single-request FI branch consumes these shapes. In
// particular do not enable packed native prefill for 2 x 4096 by accident.
inline bool wide_shape(int batch, int steps, int heads) {
    return batch == 1 && heads == 12 && (steps == 8192 || steps == 16384);
}

struct JointPlans;
std::shared_ptr<JointPlans> joint_plans(int device);
bool planned(const JointPlans&, int rows);
int project_joint(const JointPlans&, int rows, const __nv_bfloat16* x,
                  const __nv_bfloat16* w, __nv_bfloat16* z, cudaStream_t);

extern "C" cudaError_t cloudsllm_kda_joint(Arguments a, void* workspace,
                                          std::size_t bytes, cudaStream_t stream);

// Registered at cold start by tools/kda_init3.py. The graph and fixed
// tensors remain owned by the rank for its entire execution lifetime.
struct FiBuffers {
    __nv_bfloat16 *qkv, *forget, *beta;
    float *a_log, *dt_bias, *memory;
    __nv_bfloat16 *out;
};
extern "C" cudaError_t cloudsllm_kda3_register(int steps, cudaGraphExec_t graph, FiBuffers io);
extern "C" cudaError_t cloudsllm_kda3_fi(Arguments a, cudaStream_t stream);
}  // namespace cloudsllm::kda
