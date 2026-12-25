#include "expert-layout.hpp"
#include "qstream.h"
#include "remote.h"
#include "rpcmem.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <chrono>
#include <vector>

static void check(bool ok,const char *msg) {
    if(!ok) throw std::runtime_error(msg);
}
static int index_in(int r,int c,int k) {
    return r/32*32*k+c/32*1024+(r%32)/2*64+(c%32)*2+r%2;
}
static float coeff(const uint8_t *w,int k,int col,int j) {
    auto p=w+(col/32*(k/256)+j/256)*PANEL_BYTES;
    int lane=col%32,g=j%256/16;
    auto d=(const float *)(p+2560);
    int f=p[2048+32*g+lane];
    int q=(p[g*128+lane*4+j%4]>>(2*(j%16/4)))&3;
    return (f&15)*q*d[lane]+(f>>4)*d[32+lane];
}
int main(int argc,char **argv) {
    if(argc!=2) return 2;
    try {
        int fd=open(argv[1],O_RDONLY);
        check(fd>=0,"file");
        auto w=(uint8_t *)rpcmem_alloc_def(PANEL_EXPERT);
        auto x=(__fp16 *)rpcmem_alloc_def(512*2048*2);
        auto y=(__fp16 *)rpcmem_alloc_def(512*2048*2);
        check(w && x && y,"allocation");
        remote_rpc_control_unsigned_module cfg{3,1};
        check(!remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE,&cfg,sizeof cfg),"session");
        remote_handle64 h;
        check(!qstream_open(qstream_URI "&_dom=cdsp",&h),"open");
        check(!qstream_power_mode(h,2),"power");
        int passed=0;
        for(int id:{0,37,191}) {
            read_expert(fd,id,w,nullptr,true);
            for(int k:{512,2048}) {
                auto weights=k==2048?w:w+2*PANEL_MATRIX;
                int n=k==2048?1024:2048;
                for(int i=0;i<512*k;++i)
                    x[i]=(int(((unsigned(i)+id)*2654435761u)>>16)-32768)/32768.f;
                for(int rows:{32,64,128,256,512}) {
                    int64 us[3];
                    std::vector<double> wall;
                    std::vector<int64> t[3];
                    for(int i=0;i<12;++i) {
                        auto start=std::chrono::steady_clock::now();
                        int rc=qstream_hmx_q2_probe(h,weights,n/32*(k/256)*PANEL_BYTES,
                            (uint8_t*)x,rows*k*2,k,rows,(uint8_t*)y,rows*n*2,us,3);
                        double dt=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
                        if(rc) {fprintf(stderr,"k=%d rows=%d rc=%d\n",k,rows,rc);return 3;}
                        if(i) {
                            wall.push_back(dt);
                            for(int a=0;a<3;++a) t[a].push_back(us[a]);
                        }
                    }
                    double err=0,energy=0;
                    for(int i=0;i<rows*n;++i) check(std::isfinite(float(y[i])),"nonfinite output");
                    // Sample all output columns at two rows, and two columns
                    // per remaining row. Check against independent FP32 panel decoding.
                    for(int r=0;r<rows;++r) for(int c=0;c<n;++c) {
                        if(r!=0 && r!=rows-1 && (c+r*53)%(n/2)) continue;
                        double ref=0;
                        for(int j=0;j<k;++j) ref+=double(coeff(weights,k,c,j))*x[index_in(r,j,k)];
                        double out=y[(c/32*(rows/32)+r/32)*1024+(r%32)/2*64+(c%32)*2+r%2];
                        err+=(ref-out)*(ref-out);
                        energy+=ref*ref;
                    }
                    double rel=sqrt(err/energy);
                    for(auto &v:t) std::sort(v.begin(),v.end());
                    std::sort(wall.begin(),wall.end());
                    printf("id=%d k=%d rows=%d dsp=%lld wait=%lld math=%lld wall=%.1f l2=%.7f\n",
                       id,k,rows,(long long)t[0][5],(long long)t[1][5],(long long)t[2][5],wall[5],rel);
                    fflush(stdout);
                    check(rel<0.005,"reference mismatch");
                    ++passed;
                }
            }
            for(int rows:{32,64,128,256,512}) {
                int64 us[4];
                std::vector<double> wall;
                std::vector<int64> t[4];
                for(int i=0;i<12;++i) {
                    auto start=std::chrono::steady_clock::now();
                    int rc=qstream_hmx_q2_ffn(h,w,PANEL_EXPERT,(uint8_t*)x,rows*4096,rows,(uint8_t*)y,rows*4096,us,4);
                    double dt=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
                    if(rc) {fprintf(stderr,"ffn rows=%d rc=%d\n",rows,rc);return 4;}
                    if(i) {
                        wall.push_back(dt);
                        for(int a=0;a<4;++a) t[a].push_back(us[a]);
                    }
                }
                double err=0,energy=0;
                for(int i=0;i<rows*2048;++i) check(std::isfinite(float(y[i])),"nonfinite ffn");
                for(int r:{0,rows-1}) {
                    double gu[1024]={};
                    for(int c=0;c<1024;++c) for(int j=0;j<2048;++j)
                        gu[c]+=double(coeff(w,2048,c,j))*x[index_in(r,j,2048)];
                    for(int j=0;j<512;++j) gu[j]=gu[j]/(1.+exp(-gu[j]))*gu[j+512];
                    for(int c=0;c<2048;++c) {
                        double ref=0;
                        for(int j=0;j<512;++j) ref+=double(coeff(w+2*PANEL_MATRIX,512,c,j))*gu[j];
                        double out=y[(c/32*(rows/32)+r/32)*1024+(r%32)/2*64+(c%32)*2+r%2];
                        err+=(ref-out)*(ref-out);
                        energy+=ref*ref;
                    }
                }
                double rel=sqrt(err/energy);
                for(auto &v:t) std::sort(v.begin(),v.end());
                std::sort(wall.begin(),wall.end());
                printf("ffn id=%d rows=%d dsp=%lld gate_up=%lld act=%lld down=%lld wall=%.1f l2=%.7f\n",
                       id,rows,(long long)t[0][5],(long long)t[1][5],(long long)t[2][5],(long long)t[3][5],wall[5],rel);
                fflush(stdout);
                check(rel<0.01,"ffn mismatch");
                ++passed;
            }
        }
        check(!qstream_close(h),"close");
        close(fd);
        rpcmem_free(w); rpcmem_free(x); rpcmem_free(y);
        printf("passed=%d\n",passed);
        return 0;
    } catch(const std::exception &e) {
        fprintf(stderr,"%s\n",e.what());return 1;
    }
}
