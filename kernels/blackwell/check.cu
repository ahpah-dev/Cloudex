// Standalone parity and timing checks. See check.py for the local reference kernels.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <random>

#define CU(expr) do { auto status=(expr); if(status != cudaSuccess) { \
 std::fprintf(stderr,"%s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(status)); std::exit(2); } } while(0)
#define ggml_cuda_shfl(v,k,w) __shfl_sync(0xffffffffu,v,k,w)
#define ggml_cuda_shfl_xor(v,k,w) __shfl_xor_sync(0xffffffffu,v,k,w)
#define ggml_cuda_pdl_sync()
#define ggml_cuda_pdl_lc()
#define GGML_CUDA_RESTRICT __restrict__
#include "reference.cuh"
#include "cloudex-reduce.cuh"

template<class T> T * mem(int count) {
    T * p;
    CU(cudaMallocManaged(&p, count * sizeof(T)));
    return p;
}
cudaStream_t bench;
template<class F> double time_us(F launch) {
    cudaEvent_t start,stop;
    CU(cudaEventCreate(&start)); CU(cudaEventCreate(&stop));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CU(cudaStreamBeginCapture(bench, cudaStreamCaptureModeThreadLocal));
    for(int i=0;i<128;i++) launch();
    CU(cudaStreamEndCapture(bench,&graph));
    CU(cudaGraphInstantiate(&exec,graph,0));
    for(int i=0;i<8;i++) CU(cudaGraphLaunch(exec,bench));
    CU(cudaEventRecord(start,bench));
    for(int i=0;i<32;i++) CU(cudaGraphLaunch(exec,bench));
    CU(cudaEventRecord(stop,bench)); CU(cudaEventSynchronize(stop));
    float ms;
    CU(cudaEventElapsedTime(&ms,start,stop));
    CU(cudaGraphExecDestroy(exec));CU(cudaGraphDestroy(graph));
    CU(cudaEventDestroy(start)); CU(cudaEventDestroy(stop));
    return 1000.0*ms/4096;
}
static void equal(const void * a,const void * b,size_t size,const char * name) {
    if(std::memcmp(a,b,size)) {std::fprintf(stderr,"Mismatch %s\n",name);std::exit(1);}
}
int main() {
    CU(cudaStreamCreateWithFlags(&bench,cudaStreamNonBlocking));
    cudaDeviceProp info;
    CU(cudaGetDeviceProperties(&info,0));
    std::printf("%s, SM%d%d\n",info.name,info.major,info.minor);
    std::mt19937 rng(716);
    std::uniform_real_distribution<float> sample(-3.0f,3.0f);
    constexpr int N=4096*8;
    float * x=mem<float>(8*N), * w=mem<float>(64), * s=mem<float>(64);
    float * a=mem<float>(N), * b=mem<float>(N);
    for(int i=0;i<8*N;++i) x[i]=sample(rng);
    for(int i=0;i<64;++i) {w[i]=sample(rng);s[i]=sample(rng);}
    for(int width : {2048, 2049, 2560, 4096}) for(int n=1;n<=8;n++) for(bool scale : {true,false}) {
        auto base=[&](){moe_weighted_reduction_f32<<<dim3(n,(width+255)/256),256,0,bench>>>(x,scale?s:nullptr,w,a,width,8);};
        auto fast=[&](){
            if(scale) cloudex_mix8<true><<<dim3((width+63)/64,n),64,0,bench>>>(x,s,w,b,width);
            else cloudex_mix8<false><<<dim3((width+63)/64,n),64,0,bench>>>(x,nullptr,w,b,width);
        };
        base();fast();CU(cudaDeviceSynchronize());
        for(int t=0;t<n*width;t++) if(a[t]!=b[t]){
            std::printf("width=%d n=%d scaled=%d col=%d expected=%a got=%a\n",width,n,int(scale),t,a[t],b[t]);
            for(int i=0;i<8;++i) std::printf("%a,%a,%a\n",x[(t/width*8+i)*width+t%width],s[t/width*8+i],w[t/width*8+i]);
            break;
        }
        equal(a,b,n*width*sizeof(float),"mix8");
        if(width==2048 && (n==1||n==5) && !scale)
            std::printf("mix8 %d baseline %.3f us optimized %.3f us\n",n,time_us(base),time_us(fast));
    }
    constexpr int layers=4, experts=256, slots=128, state_size=8+3*slots;
    int * ids=mem<int>(64), * map[2], * state[2], * dst[2];
    for(int j=0;j<2;++j){
        map[j]=mem<int>(layers*experts);state[j]=mem<int>(state_size);dst[j]=mem<int>(200);
        std::memset(map[j],255,layers*experts*4);
        std::memset(state[j],0,state_size*4);
        std::memset(state[j]+8,255,slots*4);
        std::memset(dst[j],0,200*4);
    }
    for(int i=0;i<500;++i){
        int n=8+8*(rng()%8), layer=i%layers;
        if(i==250)state[0][1]=state[1][1]=-1;
        for(int k=0;k<n;k++) ids[k]=(i%3==0)?k%7:int(rng()%260)-2;
        moe_cache_assign<false><<<1,32,n*8,bench>>>(ids,map[0],state[0],dst[0],n,8,experts,layer,slots);
        moe_cache_assign<true><<<1,32,n*8,bench>>>(ids,map[1],state[1],dst[1],n,8,experts,layer,slots);
        CU(cudaDeviceSynchronize());
        equal(dst[0],dst[1],200*4,"routing");
        equal(map[0],map[1],layers*experts*4,"map");
        equal(state[0],state[1],state_size*4,"state");
    }
    for(int n : {8,40}){
        auto base=[&](){moe_cache_assign<false><<<1,32,n*8,bench>>>(ids,map[0],state[0],dst[0],n,8,experts,0,slots);};
        auto fast=[&](){moe_cache_assign<true><<<1,32,n*8,bench>>>(ids,map[1],state[1],dst[1],n,8,experts,0,slots);};
        std::printf("assign %d baseline %.3f us optimized %.3f us\n",n,time_us(base),time_us(fast));
    }
    moe_cache_fetch_args args[2]={};
    constexpr int bytes=131079;
    for(int k=0;k<3;k++){
        char * input=mem<char>(bytes*6);
        for(int j=0;j<bytes*6;++j)input[j]=char(rng());
        for(int i=0;i<2;++i){
            args[i].src[k]=input;
            args[i].dst[k]=mem<char>(bytes*6);
            args[i].nb[k]=k==0?bytes:k==1?65536:16384;
            std::memset(args[i].dst[k],0,bytes*6);
        }
    }
    for(int fill : {0,1,3,6}) {
        int * list=dst[0];
        list[40]=fill;
        for(int i=0;i<fill;i++){list[48+i]=i;list[88+i]=5-i;}
        moe_cache_fetch<<<dim3(40,3,3),256>>>(list,40,8,args[0],65536);
        cloudex_fill<<<96,256>>>(list,40,8,args[1],3,9);
        CU(cudaDeviceSynchronize());
        for(int k=0;k<3;++k) equal(args[0].dst[k],args[1].dst[k],bytes*6,"fill");
    }
    // Keep the dispatch counter in device memory like the actual ggml buffer.
    int * dispatch;
    CU(cudaMalloc(&dispatch,200*sizeof(int)));
    CU(cudaMemset(dispatch,0,200*sizeof(int)));
    auto ref=[&](){moe_cache_fetch<<<dim3(40,3,16),256,0,bench>>>(dispatch,40,8,args[0],65536);};
    auto opt=[&](){cloudex_fill<<<96,256,0,bench>>>(dispatch,40,8,args[1],3,64);};
    CU(cudaDeviceSynchronize());
    std::printf("all-hit copy baseline %.3f us optimized %.3f us\n",time_us(ref),time_us(opt));
    CU(cudaFree(dispatch));
    CU(cudaStreamDestroy(bench));
    std::puts("PASS bitwise output, cache state, routing, and copies");
}