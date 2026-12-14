#include "gqa.hpp"
#include "gqa-exact.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
int main() {
    std::mt19937 r(76); volatile float sink=0;
    for(int n : {128,2048,65536,131072}) {
        std::vector<float> k(size_t(n)*512), v(k.size()), q(16*512), a(4096), b(4096);
        auto fill=[&](std::vector<float>& x){for(float& y:x)y=float(int(r()&65535)-32768)/32768.f;};
        fill(k);fill(v);fill(q);
        auto begin=std::chrono::steady_clock::now();
#pragma omp parallel for schedule(static)
        for(int h=0;h<16;++h)gqa_head(q.data()+h*512,k.data(),v.data(),n,h,a.data()+h*256);
        auto mid=std::chrono::steady_clock::now();
#pragma omp parallel for schedule(static)
        for(int pair=0;pair<8;++pair)exact_gqa::group<2>(q.data()+pair*1024,512,k.data(),v.data(),n,pair*2,b.data()+pair*512);
        auto end=std::chrono::steady_clock::now();
        double err=0,base=0,mx=0; size_t different=0;
        for(int i=0;i<4096;++i){double d=double(a[i])-b[i];err+=d*d;base+=double(a[i])*a[i];mx=std::max(mx,std::abs(d));different+=a[i]!=b[i];}
        sink+=a[0]+b[0];
        printf("n=%d max_abs=%.9g rel_l2=%.9g different=%zu/%d ref_ms=%.3f exact_ms=%.3f speedup=%.2f\\n",n,mx,sqrt(err/base),different,4096,std::chrono::duration<double,std::milli>(mid-begin).count(),std::chrono::duration<double,std::milli>(end-mid).count(),std::chrono::duration<double,std::milli>(mid-begin).count()/std::chrono::duration<double,std::milli>(end-mid).count());
    }
}
