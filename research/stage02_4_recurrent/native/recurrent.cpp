#include <cstdint>
#include <cstring>
#if defined(_WIN32)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif
using I=std::int64_t;
// Inputs are contiguous [batch,groups,d]. Copy only selected rows and edges.
EXPORT int vectra_gather(const float* x,const float* h,const I* rows,const I* edges,
                         float* q,I batch,I groups,I d,I count,I degree,I group) {
    if (!x || !h || !rows || !edges || !q || batch<1 || groups<1 || d<1 || count<1 || count>batch || degree<0 || degree>groups || group<0 || group>=groups) return 1;
    for(I j=0;j<degree;++j) if(edges[j]<0 || edges[j]>=groups) return 2;
    for(I r=0;r<count;++r) if(rows[r]<0 || rows[r]>=batch) return 2;
    for(I r=0;r<count;++r) {
        const I offset=rows[r]*groups*d;
        float* out=q+r*(degree+1)*d;
        for(I j=0;j<degree;++j) std::memcpy(out+j*d,x+offset+edges[j]*d,d*sizeof(float));
        std::memcpy(out+degree*d,h+offset+group*d,d*sizeof(float));
    }
    return 0;
}
// Preserve separate FP32 multiply/add, leave inactive values bitwise unchanged.
EXPORT int vectra_residual(const float* x,const float* h,const std::uint8_t* active,
                           float* out,I groups,I d) {
    if (!x || !h || !active || !out || groups<0 || d<1) return 1;
    for(I g=0;g<groups;++g) {
        const I offset=g*d;
        if(active[g]) for(I j=0;j<d;++j) out[offset+j]=x[offset+j]+0.5f*h[offset+j];
        else std::memcpy(out+offset,x+offset,d*sizeof(float));
    }
    return 0;
}
