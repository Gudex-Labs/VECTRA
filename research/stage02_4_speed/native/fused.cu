#include <cuda_runtime.h>
#include <cstdint>
#if defined(_WIN32)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif
__global__ void candidate(const float* old, const float* product, float* out,
                          std::uint64_t n, float eta, float count) {
    for (std::uint64_t i=std::uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
         i<n; i+=std::uint64_t(gridDim.x)*blockDim.x) {
        out[i]=__fadd_rn(old[i], __fdiv_rn(__fmul_rn(eta,product[i]),count));
    }
}
EXPORT int vectra_candidate_cuda(const float* old, const float* product, float* out,
                                std::uint64_t n, float eta, float count, void* stream) {
    if (!old || !product || !out || !(count > 0)) return int(cudaErrorInvalidValue);
    if (!n) return 0;
    unsigned blocks=unsigned((n+255)/256 > 65535 ? 65535 : (n+255)/256);
    candidate<<<blocks,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(old,product,out,n,eta,count);
    return int(cudaPeekAtLastError());
}
