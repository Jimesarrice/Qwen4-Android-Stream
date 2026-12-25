#pragma once
#include "hetero-cl.hpp"
#include "gqa-q8.hpp"
#include <cstring>

// Head 0..7 share KV0, 8..15 share KV1. Only mirror KV0 on the GPU.
class SplitGqa : private HeteroCL {
    struct History { cl_mem k=nullptr, v=nullptr; int end=0; };
    std::map<const q8_gqa::Cache*,History> history;
    cl_kernel score,soft,value;
    cl_mem query,logits,result;
    int capacity,calls=0;
    double cpu=0,wait=0,submit=0;
    bool check=getenv("QSTREAM_GPU_CHECK");
public:
    explicit SplitGqa(int window):capacity(window) {
        compile(R"CLC(
typedef struct { char data[256]; float s; } Head;
__kernel void scores(__global const Head *q,__global const Head *k,__global float *p,int start,int pitch) {
    int t=get_global_id(0), u=get_global_id(1);
    if(t>start+u/8) return;
    int4 a=0;
    for(int j=0;j<256;j+=16) {
        char16 x=vload16(0,q[u].data+j), y=vload16(0,k[t].data+j);
        short16 z=convert_short16(x)*convert_short16(y);
        a+=convert_int4(z.s0123)+convert_int4(z.s4567)+convert_int4(z.s89ab)+convert_int4(z.scdef);
    }
    p[u*pitch+t]=(a.x+a.y+a.z+a.w)*(q[u].s*0.0625f*k[t].s);
}
__kernel void softmax(__global float *p,__global const Head *v,int start,int pitch) {
    int i=get_local_id(0),u=get_global_id(1),n=start+u/8+1;
    p+=u*pitch;
    __local float a[128];
    float mx=-INFINITY;
    for(int t=i;t<n;t+=128) mx=fmax(mx,p[t]);
    a[i]=mx; barrier(CLK_LOCAL_MEM_FENCE);
    for(int j=64;j;j>>=1) {
        if(i<j) a[i]=fmax(a[i],a[i+j]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    mx=a[0]; barrier(CLK_LOCAL_MEM_FENCE);
    float den=0;
    for(int t=i;t<n;t+=128) {
        float w=exp(p[t]-mx); den+=w; p[t]=w*v[t].s;
    }
    a[i]=den; barrier(CLK_LOCAL_MEM_FENCE);
    for(int j=64;j;j>>=1) {
        if(i<j) a[i]+=a[i+j];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(i==0) p[pitch-1]=1.f/a[0];
}
__kernel void weighted(__global const float *p,__global const Head *v,__global float *y,int start,int pitch) {
    int i=get_global_id(0),u=get_global_id(1);
    p+=u*pitch;
    float4 sum=0;
    for(int t=0;t<=start+u/8;t++) sum=fma(convert_float4(vload4(i,v[t].data)),(float4)(p[t]),sum);
    vstore4(sum*p[pitch-1],i,y+u*256);
}
)CLC");
        score=make("scores"); soft=make("softmax"); value=make("weighted");
        query=alloc(128*8*260); result=alloc(128*8*256*4);
        logits=alloc(128*8*(capacity+1)*4);
    }
    template<class Rows,class Gate>
    void run(const Rows &q,const q8_gqa::Cache &kv,int start,Rows &y,Gate gate) {
        auto begin=Timer::now();
        int n=q.size(),pitch=start+n+1;
        auto &h=history[&kv];
        if(n>128 || start+n>capacity || start!=h.end) throw std::runtime_error("GPU KV discontinuity");
        if(!h.k) {h.k=alloc(capacity*260); h.v=alloc(capacity*260);}
        std::vector<q8_gqa::Head> packed(n*8);
        std::vector<q8_gqa::Head> kv_stage(n*2);
        std::vector<float> data(n*2048);
        for(int i=0;i<n*8;i++) packed[i]=q8_gqa::pack(q[i/8].data()+(i%8)*512);
        for(int i=0;i<n;i++) {
            std::memcpy(kv_stage[i].data,kv.key_data(0,start+i),q8_gqa::dim);
            kv_stage[i].scale=kv.key_scale(0,start+i);
            std::memcpy(kv_stage[n+i].data,kv.value_data(0,start+i),q8_gqa::dim);
            kv_stage[n+i].scale=kv.value_scale(0,start+i);
        }
        try {
            put(h.k,start*260,n*260,kv_stage.data());
            put(h.v,start*260,n*260,kv_stage.data()+n);
            put(query,0,n*8*260,packed.data());
            launch(score,((start+n+63)/64)*64,n*8,64,query,h.k,logits,start,pitch);
            launch(soft,128,n*8,128,logits,h.v,start,pitch);
            launch(value,64,n*8,64,logits,h.v,result,start,pitch);
            ok(flushQueue(queue));
            submit+=since(begin);
            auto parallel=Timer::now();
#pragma omp parallel for schedule(static)
            for(int i=0;i<2*n;i++) {
                int r=i/2,head=8+4*(i%2);
                q8_gqa::Head z[4];
                for(int j=0;j<4;j++) z[j]=q8_gqa::pack(q[r].data()+512*(head+j));
                q8_gqa::group4(z,kv,start+r+1,1,y[r].data()+head*256);
                for(int j=0;j<4;j++) gate(r,head+j);
            }
            cpu+=since(parallel);
            auto read=Timer::now();
            get(result,data.size()*4,data.data());
            wait+=since(read);
        } catch (...) { finishQueue(queue); throw; }
        if(check) {
            for(int r=0;r<n;r++) {
                float ref[2048];
                for(int j=0;j<8;j+=4) {
                    q8_gqa::Head z[4];
                    std::copy_n(packed.data()+8*r+j,4,z);
                    q8_gqa::group4(z,kv,start+r+1,0,ref+j*256);
                }
                compare(data.data()+2048*r,ref,2048,"gqa");
            }
        }
        h.end+=n; calls++;
#pragma omp parallel for schedule(static)
        for(int r=0;r<n;r++) {
            std::copy_n(data.data()+r*2048,2048,y[r].data());
            for(int j=0;j<8;j++) gate(r,j);
        }
    }
    void report(const char *phase) const {
        fprintf(stderr,"%s gpu_gqa calls=%d submit_s=%.6f cpu_half_s=%.6f wait_read_s=%.6f\n",phase,calls,submit,cpu,wait);
    }
};
