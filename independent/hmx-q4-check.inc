// Runs inside Engine to use exactly its embedding, HC and I8MM dispatch.
void check_q4(const std::vector<int> &ids) {
    check(ids.size()>=1024 && projection_i8mm && block_hc && block_q4,"missing Q4 test inputs");
    HmxQ4 dsp(handle);
    auto &q=t("blk.0.attn_qkv.weight"), &g=t("blk.0.attn_gate.weight");
    for(int m:{128,256,512,1024}) {
        BatchRows hidden(m,Vec(4*HIDDEN)),inj;
        for(int i=0;i<m;++i) {
            auto v=t("token_embd.weight").row(ids[i]);
            for(int j=0;j<4;++j) std::copy(v.begin(),v.end(),hidden[i].begin()+j*HIDDEN);
        }
        auto x=mixes("blk.0.hc_attn",hidden,inj);
        for(int rep=0;rep<=6;++rep) {
            BatchRows a,b,y,z;
            auto cpu=[&]{
                auto start=Clock::now();
                LayerInput input(x,true);
                a=input.project(q);
                b=input.project(g);
                return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            };
            auto hmx=[&]{
                auto start=Clock::now();
                dsp.project(q,g,x,y,z);
                return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            };
            double ref=0,test=0;
            if(rep%2){test=hmx(); ref=cpu();}
            else {ref=cpu(); test=hmx();}
            double diff=0,energy=0;
            for(int r=0;r<m;++r) for(int col=0;col<12288;++col) {
                double val=col<8192?a[r][col]:b[r][col-8192];
                double err=val-(col<8192?y[r][col]:z[r][col-8192]);
                diff+=err*err; energy+=val*val;
            }
            double rel=std::sqrt(diff/energy);
            printf("rows=%d rep=%d cpu_ms=%.4f hmx_ms=%.4f pack_ms=%.4f rpc_ms=%.4f dsp_us=%lld wait_us=%lld compute_us=%lld rel=%.8f\n",
                m,rep,ref,test,dsp.pack_ms,dsp.rpc_ms,(long long)dsp.us[0],(long long)dsp.us[1],(long long)dsp.us[2],rel);
            fflush(stdout);
            check(rel<0.025,"Q4 projection differs from I8MM");
            if(!rep) {
                for(int kind=0;kind<2;++kind) {
                    auto &w=kind?g:q;
                    auto &out=kind?z:y;
                    double ss=0,ee=0;
                    for(int i=0;i<512;++i) {
                        int r=(i*71+i/9)%m, c=(i*947+i/5)%w.rows;
                        auto v=w.row(c);
                        double expected=std::inner_product(v.begin(),v.end(),x[r].begin(),0.);
                        double error=expected-out[r][c];
                        ss+=expected*expected; ee+=error*error;
                    }
                    printf("sample rows=%d gate=%d fp_rel=%.8f\n",m,kind,std::sqrt(ee/ss));
                    check(std::sqrt(ee/ss)<0.005,"Q4 FP reference mismatch");
                }
            }
        }
    }
}
