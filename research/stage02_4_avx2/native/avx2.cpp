#include <immintrin.h>
#include <cstdint>
#include <cstring>
// IEEE-754 exponent tests preserve NaN/Inf detection (including signaling NaNs).
int finite32(const float* x,std::uint64_t n) {
    const auto exponent=_mm256_set1_epi32(0x7f800000);
    std::uint64_t i=0;
    for(;n-i>=8;i+=8) {
        auto v=_mm256_castps_si256(_mm256_loadu_ps(x+i));
        auto bad=_mm256_cmpeq_epi32(_mm256_and_si256(v,exponent),exponent);
        if(_mm256_movemask_epi8(bad)) return 0;
    }
    for(;i<n;++i) { std::uint32_t v; std::memcpy(&v,x+i,4); if((v&0x7f800000u)==0x7f800000u) return 0; }
    return 1;
}
int finite64(const double* x,std::uint64_t n) {
    const auto exponent=_mm256_set1_epi64x(0x7ff0000000000000LL);
    std::uint64_t i=0;
    for(;n-i>=4;i+=4) {
        auto v=_mm256_castpd_si256(_mm256_loadu_pd(x+i));
        auto bad=_mm256_cmpeq_epi64(_mm256_and_si256(v,exponent),exponent);
        if(_mm256_movemask_epi8(bad)) return 0;
    }
    for(;i<n;++i) { std::uint64_t v; std::memcpy(&v,x+i,8); if((v&0x7ff0000000000000ULL)==0x7ff0000000000000ULL) return 0; }
    return 1;
}
// Keep multiply, divide, add in the same order as S.2. No reciprocal approximation or FMA.
void candidate32(const float* old,const float* product,float* out,std::uint64_t n,float eta,float count) {
    auto e=_mm256_set1_ps(eta), c=_mm256_set1_ps(count);
    std::uint64_t i=0;
    for(;n-i>=8;i+=8) {
        auto p=_mm256_loadu_ps(product+i);
        auto d=_mm256_div_ps(_mm256_mul_ps(e,p),c);
        _mm256_storeu_ps(out+i,_mm256_add_ps(_mm256_loadu_ps(old+i),d));
    }
    for(;i<n;++i) out[i]=old[i]+(eta*product[i])/count;
}
