#include <cstdint>
#if defined(_MSC_VER)
#include <intrin.h>
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif
int finite32(const float*, std::uint64_t);
int finite64(const double*, std::uint64_t);
void candidate32(const float*,const float*,float*,std::uint64_t,float,float);
static bool available() {
#if defined(_MSC_VER)
    int r[4]; __cpuid(r,0); if(r[0]<7) return false;
    __cpuidex(r,1,0);
    if((r[2] & ((1<<27)|(1<<28))) != ((1<<27)|(1<<28))) return false;
    if((_xgetbv(0)&6)!=6) return false;
    __cpuidex(r,7,0); return (r[1]&(1<<5))!=0;
#else
    __builtin_cpu_init(); return __builtin_cpu_supports("avx2");
#endif
}
EXPORT int vectra_avx2_available() { static const bool ok=available(); return ok; }
// 1 finite, 0 nonfinite, -1 invalid/unsupported. No AVX executed on unsupported CPU.
EXPORT int vectra_finite32(const float* x,std::uint64_t n) {
    if(!vectra_avx2_available() || (!x && n)) return -1;
    return finite32(x,n);
}
EXPORT int vectra_finite64(const double* x,std::uint64_t n) {
    if(!vectra_avx2_available() || (!x && n)) return -1;
    return finite64(x,n);
}
EXPORT int vectra_avx2_candidate(const float* old,const float* product,float* out,std::uint64_t n,float eta,float count) {
    if(!vectra_avx2_available() || !old || !product || !out || !(count>0)) return 1;
    candidate32(old,product,out,n,eta,count); return 0;
}
