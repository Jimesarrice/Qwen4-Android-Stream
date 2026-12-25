// Replay deterministic float activations against real Q2 panels.
// Reference: consecutive eight-row RPCs with identical route ranks.
#include "expert-layout.hpp"
#include "qstream.h"
#include "remote.h"
#include "rpcmem.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <vector>

static void require(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}

int main(int argc, char **argv) {
    const bool silu = argc == 3 && !strcmp(argv[2],"--vector-silu");
    const bool hybrid = argc == 3 && !strcmp(argv[2],"--hybrid");
    const bool bench = hybrid || silu || (argc == 3 && !strcmp(argv[2],"--pair-scalar"));
    const int flag = silu ? PANEL_VECTOR_SILU : PANEL_PAIR_SCALAR;
    if (argc != 2 && !bench) return 2;
    try {
        constexpr int slots = FD_BLOCK_SLOTS, bytes = slots * PANEL_EXPERT;
        int fd = open(argv[1], O_RDONLY);
        require(fd >= 0, "cannot open layer");
        auto weights = static_cast<unsigned char *>(rpcmem_alloc_def(bytes));
        require(weights != nullptr, "panel allocation");
        for (int id = 0; id < slots; ++id)
            read_expert(fd, id, weights + id * PANEL_EXPERT, nullptr, true);
        close(fd);
        remote_rpc_control_unsigned_module cfg{3, 1};
        require(!remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &cfg, sizeof cfg), "session");
        remote_handle64 h;
        require(!qstream_open(qstream_URI "&_dom=cdsp", &h), "open");
        require(!qstream_expert_options(h, 1, 1) && !qstream_panel_dma(h), "DMA queue");
        if (bench) require(!qstream_power_mode(h,2),"burst");
        constexpr int flags = PANEL_PAIRDOT | PANEL_TRIPLES;
        std::vector<int> route(EXPERT_MAX_EDGES);
        std::vector<float> prob(EXPERT_MAX_EDGES), input(EXPERT_MAX_ROWS * HIDDEN);
        std::vector<float> ref(input.size()), out(input.size());
        for (int i = 0; i < int(input.size()); ++i)
            input[i] = (int((unsigned(i) * 2654435761u) >> 16) - 32768) / 16384.f;
        for (int i = 0; i < EXPERT_MAX_EDGES; ++i)
            prob[i] = (1 + (i % TOP)) / 36.f;
        auto call = [&](int start, int rows, float *dst) {
            return qstream_mapped_block(h, weights, bytes, PANEL_EXPERT, route.data() + start*TOP,
                rows*TOP, prob.data() + start*TOP, rows*TOP, input.data() + start*HIDDEN,
                rows*HIDDEN, dst + start*HIDDEN, rows*HIDDEN);
        };
        int passed = 0;
        if (hybrid) {
            const int base=flags | PANEL_VECTOR_SILU | PANEL_QUANT_TEAM;
            int64 a[EXPERT_DETAILS],b[EXPERT_DETAILS];
            for (int mode : {128,64,48,33,32,31,0,-1,-2}) {
                int freq[EXPERTS]={};
                for (int r=0;r<128;++r) for (int k=0;k<TOP;++k) {
                    int rank=(k+r)%TOP;
                    int e=mode==128 ? rank : mode==0 ? (8*r+rank)%100 :
                          mode<0 ? (rank==0 ? 0 : 1+(7*r+rank-1)%(127+(mode==-2))) :
                          (r<mode ? rank : 8+(8*(r-mode)+rank)%96);
                    route[r*TOP+k]=e;
                    ++freq[e];
                }
                require(!qstream_panel_options(h,base,1) && !call(0,128,ref.data()),"reference");
                for (int threshold : {32,48,64}) {
                    int groups=0,edges=0,padded=0;
                    if (std::count_if(freq,freq+EXPERTS,[](int f){return f>0;})<=128)
                        for (int f : freq) if(f>=threshold) {
                            ++groups; edges+=f; padded+=(f+31)&~31;
                        }
                    for (int it=0;it<12;++it) {
                        bool on=it%4==1 || it%4==2;
                        require(!qstream_panel_options(h,base | (on ? threshold<<PANEL_HMX_SHIFT : 0),1),"hybrid options");
                        require(!qstream_expert_detail(h,a,EXPERT_DETAILS),"before");
                        require(!call(0,128,out.data()),"hybrid call");
                        require(!qstream_expert_detail(h,b,EXPERT_DETAILS),"after");
                        for(int i=0;i<EXPERT_DETAILS;++i) b[i]-=a[i];
                        auto q=b+4+PANEL_MAX_GROUP;
                        require(q[0]==on*groups && q[1]==on*edges && q[2]==on*padded,"incorrect routing");
                        double norm=0,diff=0;
                        for(int i=0;i<int(ref.size());++i) {
                            double d=out[i]-ref[i]; diff+=d*d; norm+=double(ref[i])*ref[i];
                        }
                        double err=sqrt(diff/norm);
                        printf("test=%d threshold=%d on=%d it=%d groups=%lld edges=%lld padded=%lld work=%lld hmx=%lld pack=%lld scatter=%lld err=%.8g\n",
                            mode,threshold,on,it,q[0],q[1],q[2],b[1],q[8],q[3],q[7],err);
                        require(on && groups ? err<0.05 : err==0.,"hybrid numerical error");
                        ++passed;
                    }
                }
            }
            require(!qstream_panel_options(h,base | (32<<PANEL_HMX_SHIFT),1),"negative options");
            route.back()=route[EXPERT_MAX_EDGES-2];
            require(call(0,128,out.data())!=0,"duplicate");
            route.back()=slots;
            require(call(0,128,out.data())!=0,"bad slot");
            require(!qstream_close(h),"close");
            rpcmem_free(weights);
            printf("passed=%d rejected=2\n",passed);
            return 0;
        }
        for (int mode = 0; mode < 3; ++mode) {
            // Shared experts, irregular partial groups, then every FD slot.
            for (int i = 0; i < EXPERT_MAX_EDGES; ++i)
                route[i] = mode == 0 ? (i + i/TOP) % TOP : mode == 1 ? (i * 7) % 31 : i % slots;
            require(!qstream_panel_options(h, flags, 1), "reference options");
            for (int i = 0; i < EXPERT_MAX_ROWS; i += 8)
                require(!call(i, 8, ref.data()), "reference RPC");
            for (int test = 0; test < (bench ? 7 : 5); ++test) {
                const int serial = test == 1;
                const int wide = test == 2 || test == 4 || test == 6;
                const int team = test >= 3 && test <= 4;
                const int scalar = test >= 5;
                require(!qstream_panel_options(h, flags | (serial ? PANEL_SERIAL_PAIR : 0) |
                                                (team ? PANEL_QUANT_TEAM : 0) |
                                                (scalar ? flag : 0) |
                                                (wide ? PANEL_GROUP16 : 0), 1), "options");
                double worst = 0;
                for (int rows : {9,10,11,12,13,14,15,16,17,31,32,33,63,64,65,97,127,128}) {
                    if (serial && rows > 16) break;
                    std::fill(out.begin(), out.end(), NAN);
                    require(!call(0, rows, out.data()), "wide RPC");
                    double norm = 0, diff = 0;
                    for (int i = 0; i < rows * HIDDEN; ++i) {
                        double delta = double(out[i]) - ref[i];
                        norm += double(ref[i]) * ref[i];
                        diff += delta * delta;
                    }
                    require(std::isfinite(diff) && std::isfinite(norm) && norm > 0, "nonfinite or empty");
                    worst = std::max(worst, std::sqrt(diff / norm));
                    ++passed;
                }
                printf("pattern=%d serial=%d group16=%d team=%d scalar=%d max_rows=%d max_relative_l2=%.10g\n", mode, serial, wide, team, scalar, serial ? 16 : EXPERT_MAX_ROWS, worst);
                if (scalar && !silu) require(worst == 0., "scalar pair differs");
                require(worst < (silu && scalar ? 0.01 : 1.e-5), "wide output differs");
            }
            if (bench) {
                // Interleave variants within a single session. DSP counters
                // exclude RPC transport, allocation and the comparison itself.
                for (int i=0; i<20; ++i) {
                    bool scalar = (i%4 == 1 || i%4 == 2);
                    require(!qstream_panel_options(h,flags | (scalar ? flag : 0),1),"bench options");
                    int64 before[3], after[3];
                    require(!qstream_expert_detail(h,before,3),"before");
                    require(!call(0,128,out.data()),"bench call");
                    require(!qstream_expert_detail(h,after,3),"after");
                    if(!silu || !scalar) require(out==ref,"bench output differs");
                    printf("bench pattern=%d scalar=%d i=%d setup=%lld workers=%lld merge=%lld\n",
                           mode,int(scalar),i,(long long)(after[0]-before[0]),
                           (long long)(after[1]-before[1]),(long long)(after[2]-before[2]));
                }
            }
        }
        int64 bins[4 + PANEL_MAX_GROUP];
        require(!qstream_expert_detail(h, bins, 4 + PANEL_MAX_GROUP) && bins[18] > 0 && bins[11] > 0 &&
                bins[19] == 6*(32+33+63+64+65+97+127+128), "group counters");
        printf("groups8=%lld groups16=%lld\n", (long long)bins[10], (long long)bins[18]);
        require(!qstream_panel_options(h, flags | PANEL_GROUP16, 1), "negative test options");
        route.back() = route[EXPERT_MAX_EDGES-2];
        require(call(0, EXPERT_MAX_ROWS, out.data()) != 0, "duplicate expert accepted");
        route.back() = slots;
        require(call(0, EXPERT_MAX_ROWS, out.data()) != 0, "out-of-range slot accepted");
        // The compact backend uses global slot IDs, outside the FD slot domain.
        std::vector<unsigned char> zeros(TOP * EXPERT_BYTES, 0);
        int global[TOP];
        for (int i = 0; i < TOP; ++i) global[i] = 4096 - TOP + i;
        require(!qstream_block(h, zeros.data(), int(zeros.size()), global, TOP, global, TOP,
                               prob.data(), TOP, input.data(), HIDDEN, out.data(), HIDDEN),
                "packed high slots rejected");
        for (int i = 0; i < HIDDEN; ++i) require(out[i] == 0.f, "packed output");
        printf("packed_slots=4088..4095 passed\n");
        require(!qstream_close(h), "close");
        rpcmem_free(weights);
        printf("passed=%d rejected=2\n", passed);
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
