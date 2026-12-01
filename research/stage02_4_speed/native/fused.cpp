#include <cstdint>
#if defined(_WIN32)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif
// Products and old weights have already been computed by the reference BLAS.
// No mutation of old, no reassociation, no FMA; candidate is independent storage.
EXPORT int vectra_candidate_cpu(const float* old, const float* product, float* out,
                               std::uint64_t n, float eta, float count) {
    if (!old || !product || !out || !(count > 0)) return 1;
    for (std::uint64_t i=0; i<n; ++i) {
        const float scaled = eta * product[i];
        const float delta = scaled / count;
        out[i] = old[i] + delta;
    }
    return 0;
}
