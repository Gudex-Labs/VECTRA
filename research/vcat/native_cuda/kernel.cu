// VCAT 0.3c experimental Pascal-compatible sparse recurrent layer.
// Caller owns all GPU storage and supplies the current Torch stream.
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
constexpr int R=9;
API int vcat_cuda_abi(){return 1;}
// One block per batch row. Stable ranking: smaller group wins exact tie.
__global__ void route(int G,int B,int D,int K,const float* x,const float* h,const uint8_t* valid,uint8_t* active,int* bad){
    extern __shared__ float scores[];
    int r=blockIdx.x,j=threadIdx.x;
    if(j<G){
        float e=0,n=0;
        if(valid[r] && K!=G){const float* a=x+(j*B+r)*D;const float* b=h+(j*B+r)*D;
            for(int i=0;i<D;++i){float v=a[i],z=v-b[i];e+=v*v;n+=z*z;}}
        scores[j]=sqrtf(e/D+1e-8f)+.25f*sqrtf(n/D+1e-8f);
        if(!isfinite(scores[j]))atomicExch(bad,1);
    }
    __syncthreads();
    if(j<G){int rank=0;float v=scores[j];
        if(K!=G && valid[r])for(int k=0;k<G;++k)rank+=(scores[k]>v || (scores[k]==v && k<j));
        active[j*B+r]=valid[r] && rank<K;
    }
}
// One block per group/row. Inactive rows only copy x, no matrix multiplication.
// q, error, delta live in reusable caller workspace; hidden output in state.
__global__ void forward(int G,int B,int D,int E,int update,const float* x,float* out,float* h,
 const float* w,const float* bias,const float* p,const float* cb,const int64_t* edges,const int64_t* y,
 const uint8_t* active,const uint8_t* target,float* q,float* err,float* delta,int* bad){
    int pair=blockIdx.x,j=pair/B,r=pair%B,t=threadIdx.x,Q=(E+1)*D;
    const float* xr=x+pair*D;float* dst=out+pair*D;float* hs=h+pair*D;
    if(!active[pair]){for(int i=t;i<D;i+=blockDim.x)dst[i]=xr[i];return;}
    float* qr=q+pair*Q;float* er=err+pair*R;float* dr=delta+pair*D;
    const float* W=w+j*D*Q;const float* P=p+j*D*R;
    for(int i=t;i<Q;i+=blockDim.x){int k=i/D,d=i%D;qr[i]=(k==E)?hs[d]:x[(edges[j*E+k]*B+r)*D+d];}
    __syncthreads();
    for(int i=t;i<D;i+=blockDim.x){float s=0;for(int k=0;k<Q;++k)s+=W[i*Q+k]*qr[k];float z=s+bias[j*D+i];if(!isfinite(z))atomicExch(bad,1);float a=tanhf(z);hs[i]=a;dst[i]=xr[i]+.5f*a;}
    if(!update||!target[r])return;
    __syncthreads();
    for(int k=t;k<R;k+=blockDim.x){float s=float(2*((y[r]>>k)&1)-1)-cb[j*R+k];for(int i=0;i<D;++i)s-=hs[i]*P[i*R+k];er[k]=s;if(!isfinite(s))atomicExch(bad,1);}
    __syncthreads();
    for(int i=t;i<D;i+=blockDim.x){float s=0;for(int k=0;k<R;++k)s+=er[k]*P[i*R+k];dr[i]=s*(1-hs[i]*hs[i]);if(!isfinite(dr[i]))atomicExch(bad,1);}
}
// Deterministic first-layer input credit, all old weights read before update.
// Reverse adjacency is precomputed on the host. No atomics or O(G^2) scan.
__global__ void embedding_credit(int G,int B,int D,int E,const float* w,const int* rev_group,const int* rev_slot,const int* rev_offsets,
 const uint8_t* active,const uint8_t* target,const float* delta,float* credit){
    int pair=blockIdx.x,src=pair/B,r=pair%B,Q=(E+1)*D;
    for(int i=threadIdx.x;i<D;i+=blockDim.x){float s=0;
        if(target[r])for(int e=rev_offsets[src];e<rev_offsets[src+1];++e){int j=rev_group[e],k=rev_slot[e];int row=j*B+r;if(!active[row])continue;
            const float* W=w+j*D*Q;const float* d=delta+row*D;for(int a=0;a<D;++a)s+=d[a]*W[a*Q+k*D+i];}
        credit[pair*D+i]=s;
    }
}
// Independent parameter updates for each group. Only active, targeted rows read.
__global__ void update_weights(int G,int B,int D,int E,float eta,float mu,float* w,float* bias,float* p,float* cb,
 const float* h,const uint8_t* active,const uint8_t* target,const float* q,const float* err,const float* delta){
    int j=blockIdx.x,Q=(E+1)*D,wn=D*Q,pn=D*R;
    __shared__ int count;
    if(threadIdx.x==0){int n=0;for(int r=0;r<B;++r)n+=(active[j*B+r] && target[r]);count=n;}
    __syncthreads();if(!count)return;
    for(int a=threadIdx.x;a<wn+D+pn+R;a+=blockDim.x){float s=0;
        if(a<wn){int i=a/Q,k=a%Q;for(int r=0;r<B;++r){int z=j*B+r;if(active[z]&&target[r])s+=delta[z*D+i]*q[z*Q+k];}w[j*wn+a]+=eta*s/count;}
        else if(a<wn+D){int i=a-wn;for(int r=0;r<B;++r){int z=j*B+r;if(active[z]&&target[r])s+=delta[z*D+i];}bias[j*D+i]+=eta*s/count;}
        else if(a<wn+D+pn){int b=a-wn-D,i=b/R,k=b%R;for(int r=0;r<B;++r){int z=j*B+r;if(active[z]&&target[r])s+=h[z*D+i]*err[z*R+k];}p[j*pn+b]+=mu*s/count;}
        else{int k=a-wn-D-pn;for(int r=0;r<B;++r){int z=j*B+r;if(active[z]&&target[r])s+=err[z*R+k];}cb[j*R+k]+=mu*s/count;}
    }
}
API int vcat_cuda_layer(int G,int B,int D,int E,int K,int update,int first,float eta,float mu,
 const float* x,float* out,float* h,float* w,float* bias,float* p,float* cb,const int64_t* edges,const int64_t* y,
 const uint8_t* valid,const uint8_t* target,float* credit,uint8_t* active,float* q,float* err,float* delta,
 const int* rev_group,const int* rev_slot,const int* rev_offsets,int* bad,void* stream_ptr){
    // The prototype explicitly bounds dimensions to avoid index overflow / oversized launches.
    if(G<1||G>256||B<1||B>512||D<1||D>512||E<1||E>8||E>G||K<1||K>G||int64_t(G)*B*(E+1)*D>100000000||int64_t(G)*D*(E+1)*D>100000000)return -1;
    cudaStream_t stream=reinterpret_cast<cudaStream_t>(stream_ptr);
    route<<<B,256,G*sizeof(float),stream>>>(G,B,D,K,x,h,valid,active,bad);
    auto rc=cudaGetLastError();if(rc!=cudaSuccess)return int(rc);
    forward<<<G*B,128,0,stream>>>(G,B,D,E,update,x,out,h,w,bias,p,cb,edges,y,active,target,q,err,delta,bad);
    rc=cudaGetLastError();if(rc!=cudaSuccess)return int(rc);
    if(update){
        if(first){embedding_credit<<<G*B,128,0,stream>>>(G,B,D,E,w,rev_group,rev_slot,rev_offsets,active,target,delta,credit);rc=cudaGetLastError();if(rc!=cudaSuccess)return int(rc);}
        update_weights<<<G,256,0,stream>>>(G,B,D,E,eta,mu,w,bias,p,cb,h,active,target,q,err,delta);
        rc=cudaGetLastError();if(rc!=cudaSuccess)return int(rc);
    }
    return 0;
}
