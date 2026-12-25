#include "gqa-q8-i8mm.hpp"
#include <chrono>
#include <cstdio>
#include <omp.h>
#include <random>
#include <stdexcept>

using Row = std::vector<float>;
using Rows = std::vector<Row>;
using Clock = std::chrono::steady_clock;

static void test(int context, int n, int repeats, bool spike = false) {
    std::mt19937 rng(41);
    auto fill = [&](Row &row) {
        for (float &x : row) x = (int(rng() >> 16)-32768)/32768.f;
    };
    Row key(512), value(512);
    Rows q(n, Row(8192)), ref(n, Row(4096)), candidate=ref, tiled=ref;
    for (auto &row : q) fill(row);
    q8_gqa::Cache kv;
    kv.reserve(context);
    for (int i=0; i<context; ++i) {
        fill(key);
        fill(value);
        if (spike) {
            std::fill(key.begin(),key.end(), i==context-1 ? 100.f : 0.f);
            std::fill(value.begin(),value.end(), i==context-1 ? 8.f : 0.f);
        }
        kv.append(key.data(),value.data());
    }
    if (spike) for (auto &r : q) std::fill(r.begin(),r.end(),1.f);
    auto execute = [&](int mode) {
        auto start = Clock::now();
        auto finish=[](int,int){};
        if (mode==2) q8_gqa::scan_vtile(q,512,kv,context-n,tiled,finish);
        else if (mode==1) q8_gqa::scan_i8mm(q,512,kv,context-n,candidate,finish);
        else q8_gqa::scan_group4(q,512,kv,context-n,ref,finish);
        return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    };
    execute(false);
    execute(true);
    execute(2);
    if (ref!=candidate || ref!=tiled) throw std::runtime_error("Q8 output mismatch");
    if (spike && (candidate.front()[0]!=0 || candidate.back()[0]<7.9f))
        throw std::runtime_error("causal mask failed");
    double original=0,i8mm=0;
    for (int i=0; i<repeats; ++i) {
        if (i%2) i8mm+=execute(true);
        original+=execute(2);
        if (!(i%2)) i8mm+=execute(true);
    }
    printf("context=%d rows=%d spike=%d exact=1 repeats=%d tiled_ms=%.4f i8mm_ms=%.4f\n",
           context,n,spike,repeats,original/std::max(1,repeats),i8mm/std::max(1,repeats));
}
int main() {
    omp_set_num_threads(6);
    test(1,1,0);
    test(2,2,0,true); test(8,8,0,true); test(15,8,0,true); test(17,16,0,true);
    test(65,5,0); test(65,7,0,true); test(32769,5,0);
    test(130,4,0,true);
    test(257,127,0);
    test(32768,3,0);
    for (int n : {4096,8192,15360,32768}) test(n,128,4);
}
