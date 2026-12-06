#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#if defined(VCAT_AVX2)
#include <immintrin.h>
#endif
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
static float dot(const float* a,const float* b,int n) {
    float s=0; int i=0;
#if defined(VCAT_AVX2)
    __m256 acc=_mm256_setzero_ps();
    for(;i+8<=n;i+=8) acc=_mm256_add_ps(acc,_mm256_mul_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i)));
    alignas(32) float z[8]; _mm256_store_ps(z,acc); for(float v:z)s+=v;
#endif
    for(;i<n;++i)s+=a[i]*b[i]; return s;
}
static void axpy(float* dst,const float* src,float a,int n){
    int i=0;
#if defined(VCAT_AVX2)
    const __m256 v=_mm256_set1_ps(a);
    for(;i+8<=n;i+=8) _mm256_storeu_ps(dst+i,_mm256_add_ps(_mm256_loadu_ps(dst+i),_mm256_mul_ps(v,_mm256_loadu_ps(src+i))));
#endif
    for(;i<n;++i)dst[i]+=a*src[i];
}
API int vcat_abi(){return 1;}
API int vcat_avx2(){
#ifdef VCAT_AVX2
return 1;
#else
return 0;
#endif
}
// Layout [G,B,D], W[G,D,Q], P[G,D,9], edges[G,E]. All pointers owned by caller.
// Only active rows computed; per-group candidates accumulated before mutation.
API int vcat_layer(int G,int B,int D,int E,int K,int update,int first,float eta,float mu,
 const float* x,float* out,float* state,float* w,float* bias,float* p,float* cb,
 const int64_t* edges,const int64_t* y,const uint8_t* valid,const uint8_t* target,float* credit) noexcept {
 try {
    if(G<1||B<1||D<1||E<1||E>G||K<1||K>G) return 1;
    const int Q=(E+1)*D,R=9; const size_t N=size_t(G)*B*D;
    std::copy(x,x+N,out);
    std::vector<uint8_t> active(size_t(G)*B,0); std::vector<int> order(G); std::vector<float> scores(G);
    for(int r=0;r<B;++r){
      if(!valid[r])continue;
      if(K==G){for(int j=0;j<G;++j)active[j*B+r]=1;continue;}
      for(int j=0;j<G;++j){const float* a=x+(size_t(j)*B+r)*D; const float* h=state+(size_t(j)*B+r)*D; float e=0,n=0;
        for(int i=0;i<D;++i){e+=a[i]*a[i]; float d=a[i]-h[i];n+=d*d;}
        scores[j]=std::sqrt(e/D+1e-8f)+.25f*std::sqrt(n/D+1e-8f); order[j]=j;
        if(!std::isfinite(scores[j])) return 2;
      }
      std::partial_sort(order.begin(),order.begin()+K,order.end(),[&](int a,int b){return scores[a]==scores[b]?a<b:scores[a]>scores[b];});
      for(int k=0;k<K;++k)active[order[k]*B+r]=1;
    }
    std::vector<float> q(Q),h(D),err(R),delta(D),dw(size_t(D)*Q),db(D),dp(size_t(D)*R),dc(R);
    for(int j=0;j<G;++j){
      float* W=w+size_t(j)*D*Q; float* b=bias+size_t(j)*D; float* P=p+size_t(j)*D*R; float* c=cb+size_t(j)*R; int count=0;
      if(update){std::fill(dw.begin(),dw.end(),0);std::fill(db.begin(),db.end(),0);std::fill(dp.begin(),dp.end(),0);std::fill(dc.begin(),dc.end(),0);}
      for(int r=0;r<B;++r){if(!active[j*B+r])continue;
        for(int k=0;k<E;++k){auto edge=edges[j*E+k];if(edge<0||edge>=G)return 1; const float* src=x+(size_t(edge)*B+r)*D;std::copy(src,src+D,q.data()+k*D);}
        float* prev=state+(size_t(j)*B+r)*D; std::copy(prev,prev+D,q.data()+E*D);
        float* dest=out+(size_t(j)*B+r)*D;
        for(int i=0;i<D;++i){h[i]=std::tanh(dot(W+size_t(i)*Q,q.data(),Q)+b[i]);prev[i]=h[i];dest[i]+=.5f*h[i];}
        if(!update||!target[r])continue;
        ++count;
        for(int k=0;k<R;++k)err[k]=float(2*((y[r]>>k)&1)-1)-c[k];
        for(int i=0;i<D;++i)axpy(err.data(),P+size_t(i)*R,-h[i],R);
        for(int i=0;i<D;++i){delta[i]=dot(err.data(),P+size_t(i)*R,R)*(1-h[i]*h[i]); db[i]+=delta[i]; axpy(dw.data()+size_t(i)*Q,q.data(),delta[i],Q); axpy(dp.data()+size_t(i)*R,err.data(),h[i],R);}
        for(int k=0;k<R;++k)dc[k]+=err[k];
        if(first)for(int k=0;k<E;++k){float* dst=credit+(size_t(edges[j*E+k])*B+r)*D;for(int i=0;i<D;++i)axpy(dst,W+size_t(i)*Q+k*D,delta[i],D);}
      }
      if(count){axpy(W,dw.data(),eta/count,D*Q);axpy(b,db.data(),eta/count,D);axpy(P,dp.data(),mu/count,D*R);axpy(c,dc.data(),mu/count,R);}
    }
    return 0;
 }catch(...){return 3;}
}
