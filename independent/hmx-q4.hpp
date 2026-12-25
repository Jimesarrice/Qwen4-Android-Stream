#pragma once
#include "batch.hpp"
#include "worker.hpp"
#include <memory>
#include <map>
#include <chrono>

// Shared Q4_0 panels. A 32x32 tile has one vector of duplicated scales
// followed by four vectors of 64 halfwords with four nibbles per halfword.
class HmxQ4 {
    static constexpr int K=2048, N=12288, bytes=N/32*(K/32)*640;
    using Time=std::chrono::steady_clock;
    struct Buffer {
        unsigned char *p=nullptr;
        int capacity=0;
        Buffer()=default;
        Buffer(const Buffer&)=delete;
        ~Buffer(){if(p) rpcmem_free(p);}
        void reserve(int n) {
            if (capacity>=n) return;
            auto next=(unsigned char *)rpcmem_alloc_def(n);
            if (!next) throw std::bad_alloc();
            if (p) rpcmem_free(p);
            p=next; capacity=n;
        }
    };
    std::map<const void*,Buffer> weights;
    Buffer input,output;
    remote_handle64 handle;
    std::unique_ptr<ExpertWorker> dispatch;
    static void pack(const Tensor &w, unsigned char *dst) {
#pragma omp parallel for schedule(static)
        for(int tile=0;tile<w.rows/32;++tile) {
            for(int b=0;b<K/32;++b) {
                auto d=(uint16_t *)(dst+(tile*(K/32)+b)*640);
                for(int c=0;c<32;++c) {
                    auto p=w.data+((32*tile+c)*(K/32)+b)*18;
                    memcpy(d+2*c,p,2);
                    d[2*c+1]=d[2*c];
                    for(int j=0;j<8;++j) {
                        for(int lane=0;lane<2;++lane) {
                            int k=(j%4)*4+lane, s=(j/4)*4;
                            int u=(p[2+k]>>s)&15, v=(p[4+k]>>s)&15;
                            auto &word=d[64*(1+j/2)+2*c+lane];
                            uint16_t pair=u|(v<<4);
                            if(j%2) word|=pair<<8;
                            else word=pair;
                        }
                    }
                }
            }
        }
    }
public:
    int64 us[3]{};
    double rpc_ms=0,pack_ms=0;
    size_t calls=0;
    double total_rpc_ms=0, total_pack_ms=0;
    static constexpr long reserve_kib=30L*bytes/1024+4096;
    double local_ms=0, overlap_ms=0;
    size_t overlaps=0;
    explicit HmxQ4(remote_handle64 h,bool parallel=false):handle(h) {
        if(parallel) dispatch=std::make_unique<ExpertWorker>();
    }
    bool can_overlap() const {return bool(dispatch);}
    void project(const Tensor &qkv,const Tensor &gate,const BatchRows &x,BatchRows &y,BatchRows &z,
                 std::function<void()> prepare={}) {
        int m=int(x.size());
        if(m<=0 || m>1024 || m%32 || qkv.kind!=2 || gate.kind!=2 ||
           qkv.cols!=K || gate.cols!=K || qkv.rows!=8192 || gate.rows!=4096)
            throw std::runtime_error("unsupported Q4 HMX geometry");
        for(const auto &row:x) if(row.size()!=K) throw std::runtime_error("bad Q4 HMX input");
        auto &panel=weights[qkv.data];
        pack_ms=0;
        if(!panel.p) {
            auto begin=Time::now();
            panel.reserve(bytes);
            pack(qkv,panel.p);
            pack(gate,panel.p+bytes*2/3);
            pack_ms=std::chrono::duration<double,std::milli>(Time::now()-begin).count();
        }
        input.reserve(m*K*2);
        output.reserve(m*N*2);
        auto in=(__fp16*)input.p;
#pragma omp parallel for schedule(static)
        for(int r=0;r<m;r+=2) {
            for(int j=0;j<K;j+=8) {
                float16x8x2_t pair;
                for(int i=0;i<2;++i) {
                    auto row=x[r+i].data()+j;
                    pair.val[i]=vcombine_f16(vcvt_f16_f32(vld1q_f32(row)),vcvt_f16_f32(vld1q_f32(row+4)));
                }
                vst2q_f16(in+(r/32)*32*K+(j/32)*1024+(r%32)*32+(j%32)*2,pair);
            }
        }
        Time::time_point rb,re;
        auto rpc=[&] {
            rb=Time::now();
            int rc=qstream_hmx_q4(handle,panel.p,bytes,input.p,m*K*2,m,output.p,m*N*2,us,3);
            re=Time::now();
            if(rc) throw std::runtime_error("Q4 HMX RPC error "+std::to_string(rc));
        };
        auto allocate=[&]{ y.assign(m,Vec(8192)); z.assign(m,Vec(4096)); };
        if(prepare && dispatch) {
            Time::time_point cb,ce;
            // RPC touches only the packed buffers. Join even on host failure.
            dispatch->overlap(rpc,[&]{
                cb=Time::now();
                allocate();
                prepare();
                ce=Time::now();
            });
            ++overlaps;
            local_ms+=std::chrono::duration<double,std::milli>(ce-cb).count();
            overlap_ms+=std::max(0.,std::chrono::duration<double,std::milli>(
                                std::min(re,ce)-std::max(rb,cb)).count());
        } else {
            rpc();
            allocate();
            if(prepare) prepare();
        }
        rpc_ms=std::chrono::duration<double,std::milli>(re-rb).count();
        ++calls;
        total_rpc_ms+=rpc_ms;
        total_pack_ms+=pack_ms;
        auto out=(const __fp16*)output.p;
#pragma omp parallel for schedule(static)
        for(int rt=0;rt<m/32;++rt) {
            for(int c=0;c<N;c+=32) {
                const auto tile=out+((c/32)*(m/32)+rt)*1024;
                auto dst=(c<8192?y:z).data()+rt*32;
                for(int r=0;r<32;r+=2) {
                    for(int j=0;j<32;j+=8) {
                        auto pair=vld2q_f16(tile+r*32+j*2);
                        for(int i=0;i<2;++i) {
                            float *p=dst[r+i].data()+c%8192+j;
                            vst1q_f32(p,vcvt_f32_f16(vget_low_f16(pair.val[i])));
                            vst1q_f32(p+4,vcvt_f32_f16(vget_high_f16(pair.val[i])));
                        }
                    }
                }
            }
        }
    }
};
