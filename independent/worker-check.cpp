#include <array>
#include <atomic>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include "demand-readers.hpp"
int main() {
    DemandReaders pool(4);
    std::array<std::atomic<int>,4096> count{};
    for(int rep=0;rep<100;++rep) {
        for(auto &x:count)x.store(0,std::memory_order_relaxed);
        pool.read(count.size(),[&](int i,int){std::this_thread::yield();count[i].fetch_add(1,std::memory_order_relaxed);});
        for(auto &x:count)if(x.load()!=1)throw std::runtime_error("missing/duplicate reader task");
    }
    bool caught=false;
    try{pool.read(count.size(),[&](int i,int){if(i==17)throw std::runtime_error("expected");});}
    catch(const std::runtime_error&){caught=true;}
    if(!caught)throw std::runtime_error("worker exception not propagated");
    for(auto &x:count)x.store(0);
    pool.read(count.size(),[&](int i,int){count[i].fetch_add(1);});
    for(auto &x:count)if(x.load()!=1)throw std::runtime_error("pool failed after exception");
    puts("PASS readers=4 iterations=100 tasks=4096 exception=recovered");
}
