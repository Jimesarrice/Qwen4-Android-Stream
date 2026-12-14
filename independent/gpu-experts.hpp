#pragma once
#include "hetero-cl.hpp"
#include "shape.h"
#include <array>

// Keep one hot panel set per layer. Submit one gathered GEMM per selected
// expert before the DSP tile loop. Only immutable, already filled slots qualify.
class GpuExperts : private HeteroCL {
    struct Cached { cl_mem buffer=nullptr; int id=-1; };
    std::array<Cached,40> cache{};
    cl_kernel quant,project,activate;
    cl_mem input,q,scales,gu,middle,result;
    std::vector<float> gather,output,prob,ref;
    std::vector<int> rows;
    std::vector<uint8_t> staging;
    int slot=-1, calls=0, hits=0, edges=0, candidates=0, max_load=0;
    double submit_s=0,wait_s=0,merge_s=0,upload_s=0;
    bool check=getenv("QSTREAM_GPU_CHECK");
public:
    GpuExperts() {
        static_assert(PANEL_BYTES==2816 && PANEL_MATRIX==360448 && HIDDEN==2048 && WIDTH==512);
        compile(R"CLC(
#pragma OPENCL FP_CONTRACT OFF
// Identical activation block sizes and halfway convention to the HVX path.
__kernel void quantize(__global const float *x,__global char *q,__global float *scale) {
    int i=get_local_id(0), b=get_group_id(0), off=b*256+i*4;
    __local float peak[64];
    float4 v=vload4(0,x+off), a=fabs(v);
    peak[i]=fmax(fmax(a.x,a.y),fmax(a.z,a.w));
    barrier(CLK_LOCAL_MEM_FENCE);
    for(int j=32;j;j>>=1) {
        if(i<j) peak[i]=fmax(peak[i],peak[i+j]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float step=peak[0]>0.f?peak[0]/127.f:1.f;
    if(!i) scale[b]=step;
    vstore4(convert_char4_sat(round(v*(1.f/step))),0,q+off);
}
__kernel void gemm(__global const uchar *weights,__global const char *q,__global const float *sc,
                   __global float *y,int blocks,int width,int offset) {
    int r=get_global_id(1), o=get_global_id(0), lane=o%32;
    float sum=0;
    for(int b=0;b<blocks;b++) {
        int a=r*blocks+b;
        __global const uchar *p=weights+offset+((o/32)*blocks+b)*2816;
        int dot=0,bias=0;
        for(int g=0;g<16;g++) {
            uint packed=((__global const uint *)p)[g*32+lane];
            int sm=p[2048+g*32+lane];
            int4 d=0,z=0;
            char16 vals=vload16(g,q+a*256);
            for(int j=0;j<4;j++) {
                int4 v=convert_int4(vals.s0123);
                d+=v*convert_int4(as_uchar4((packed>>(j*2)) & 0x03030303u));
                z+=v;
                vals=vals.s456789abcdef0123;
            }
            dot+=(d.x+d.y+d.z+d.w)*(sm&15);
            bias+=(z.x+z.y+z.z+z.w)*(sm>>4);
        }
        __global const float *f=(__global const float *)(p+2560);
        sum+=(dot*f[lane]+bias*f[lane+32])*sc[a];
    }
    y[r*width+o]=sum;
}
__kernel void silu(__global const float *gu,__global float *mid) {
    int i=get_global_id(0),r=get_global_id(1);
    float gate=gu[r*1024+i];
    mid[r*512+i]=(gate/(1.f+exp(-gate)))*gu[r*1024+512+i];
}
)CLC");
        quant=make("quantize"); project=make("gemm"); activate=make("silu");
        input=alloc(128*HIDDEN*4); q=alloc(128*HIDDEN); scales=alloc(128*8*4);
        gu=alloc(128*1024*4); middle=alloc(128*WIDTH*4); result=alloc(128*HIDDEN*4);
        staging.resize(PANEL_EXPERT);
    }
    ~GpuExperts() { finishQueue(queue); }
    bool checking() const { return check; }
    int selected_slot() const { return slot; }
    void reference(int begin,int end,const float *data) {
        std::copy_n(data,(end-begin)*HIDDEN,ref.data()+begin*HIDDEN);
    }
    int start(int layer,const std::vector<Vec>& x,const std::vector<Route>& routes,
              const std::array<bool,EXPERTS>& resident,const std::array<int,EXPERTS>& slots,
              const uint8_t *slab,int stride) {
        auto begin=Timer::now();
        auto &w=cache.at(layer);
        if(x.size()>128 || stride!=PANEL_EXPERT) throw std::logic_error("expert dimensions");
        int count[EXPERTS]={};
        for(auto &r:routes) for(int e:r.ids) ++count[e];
        int best=-1,score=0;
        ++candidates;
        for(int e=0;e<EXPERTS;e++) {
            max_load=std::max(max_load,count[e]);
            if(!resident[e] || count[e]<16) continue;
            // Charge a cold panel transfer 16 rows to avoid cache thrash.
            int value=count[e]-(e==w.id?0:16);
            if(value>score) { score=value; best=e; }
        }
        if(best<0) return -1;
        slot=slots[best];
        rows.clear(); prob.clear(); gather.clear();
        for(int r=0;r<int(x.size());r++) for(int k=0;k<TOP;k++) if(routes[r].ids[k]==best) {
            rows.push_back(r); prob.push_back(routes[r].probability[k]);
            gather.insert(gather.end(),x[r].begin(),x[r].begin()+HIDDEN);
        }
        int n=rows.size();
        if(n>int(x.size())) throw std::logic_error("duplicate expert");
        if(check) ref.resize(x.size()*HIDDEN);
        output.resize(n*HIDDEN);
        if(!w.buffer) w.buffer=alloc(PANEL_EXPERT);
        if(w.id!=best) {
            auto t=Timer::now();
            std::copy_n(slab+size_t(slot)*stride,PANEL_EXPERT,staging.data());
            put(w.buffer,0,PANEL_EXPERT,staging.data());
            upload_s+=since(t);
            w.id=best;
        } else ++hits;
        put(input,0,gather.size()*4,gather.data());
        launch(quant,n*8*64,1,64,input,q,scales);
        launch(project,1024,n,64,w.buffer,q,scales,gu,8,1024,0);
        launch(activate,512,n,64,gu,middle);
        launch(quant,n*2*64,1,64,middle,q,scales);
        launch(project,2048,n,64,w.buffer,q,scales,result,2,2048,2*PANEL_MATRIX);
        ok(flushQueue(queue));
        submit_s+=since(begin); calls++; edges+=n;
        return best;
    }
    void merge(std::vector<Vec>& out) {
        auto t=Timer::now();
        get(result,output.size()*4,output.data());
        wait_s+=since(t);
        t=Timer::now();
        for(size_t i=0;i<rows.size();i++) {
            float *v=out[rows[i]].data();
            for(int d=0;d<HIDDEN;d++) v[d]+=prob[i]*output[i*HIDDEN+d];
            if(check) compare(v,ref.data()+rows[i]*HIDDEN,HIDDEN,"expert_merge");
        }
        merge_s+=since(t);
    }
    void report(const char *phase) const {
        fprintf(stderr,"%s gpu_experts eligible_layers=%d calls=%d edges=%d max_load=%d hits=%d upload_bytes=%lld submit_s=%.6f upload_host_s=%.6f wait_read_s=%.6f merge_s=%.6f\n",
                phase,candidates,calls,edges,max_load,hits,1LL*(calls-hits)*PANEL_EXPERT,submit_s,upload_s,wait_s,merge_s);
    }
};
