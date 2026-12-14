#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
using Row = std::array<float, 2048>;
using Blob = std::vector<char>;
struct Sample {
    Row input, reference;
    std::array<float, 8> mix;
    std::array<std::array<Blob, 3>, 8> weights;
    explicit Sample(const char *path) {
        std::ifstream f(path, std::ios::binary);
        f.exceptions(std::ios::badbit | std::ios::failbit);
        f.read(reinterpret_cast<char *>(input.data()), sizeof(input));
        f.read(reinterpret_cast<char *>(mix.data()), sizeof(mix));
        for (auto &expert : weights) for (auto &bytes : expert) {
            bytes.resize(ggml_row_size(GGML_TYPE_Q4_0, 2048) * 512);
            f.read(bytes.data(), bytes.size());
        }
        f.read(reinterpret_cast<char *>(reference.data()), sizeof(reference));
    }
};

struct Lane {
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend{nullptr, ggml_backend_free};
    Context weights{ggml_init({1<<20,nullptr,true}), ggml_free}, ops{ggml_init({1<<20,nullptr,true}), ggml_free};
    Buffer wb{nullptr, ggml_backend_buffer_free}, scratch{nullptr, ggml_backend_buffer_free};
    ggml_tensor *input;
    ggml_cgraph *graph;
    std::vector<std::array<ggml_tensor *, 3>> slots;
    std::vector<ggml_tensor *> outputs;
    int first;
    Lane(const std::string &name, int begin, int end) : first(begin) {
        if (name == "HTP0" || name == "GPU") {
            auto reg = ggml_backend_load(name == "HTP0" ? "./npu/libggml-hexagon.so" : "./gpu/libggml-opencl.so");
            if (!reg || !ggml_backend_reg_dev_count(reg)) throw std::runtime_error("missing backend "+name);
            auto device = ggml_backend_reg_dev_get(reg, 0);
            std::fprintf(stderr, "%s: %s\n", name.c_str(), ggml_backend_dev_description(device));
            backend.reset(ggml_backend_dev_init(device, nullptr));
        } else if (name == "CPU") {
            backend.reset(ggml_backend_init_by_name("CPU", nullptr));
            if (!backend) throw std::runtime_error("CPU init");
            auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
            auto threads = (ggml_backend_set_n_threads_t)ggml_backend_reg_get_proc_address(reg,"ggml_backend_set_n_threads");
            if (!threads) throw std::runtime_error("CPU threads");
            threads(backend.get(), 4);
        }
        if (!backend || !ops || !weights) throw std::runtime_error("initialization failed "+name);
        input = ggml_new_tensor_2d(ops.get(), GGML_TYPE_F32, 2048, 1);
        graph = ggml_new_graph_custom(ops.get(), 128, false);
        for (int e = begin; e < end; ++e) {
            std::array<ggml_tensor *,3> w;
            for (int p=0; p<3; ++p) w[p]=ggml_new_tensor_2d(weights.get(), GGML_TYPE_Q4_0,
                    p==2 ? 512 : 2048, p==2 ? 2048 : 512);
            slots.push_back(w);
            auto gate=ggml_mul_mat(ops.get(),w[0],input);
            auto up=ggml_mul_mat(ops.get(),w[1],input);
            auto act=ggml_swiglu_split(ops.get(),gate,up);
            auto out=ggml_mul_mat(ops.get(),w[2],act);
            for (auto *node : {gate,up,act,out})
                if (!ggml_backend_supports_op(backend.get(),node)) throw std::runtime_error("unsupported "+name+" "+ggml_op_desc(node));
            outputs.push_back(out);
            ggml_build_forward_expand(graph,out);
        }
        wb.reset(ggml_backend_alloc_ctx_tensors(weights.get(), backend.get()));
        scratch.reset(ggml_backend_alloc_ctx_tensors(ops.get(), backend.get()));
        if (!wb || !scratch) throw std::runtime_error("allocation failed");
        ggml_backend_buffer_set_usage(wb.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    void load(const Sample &s, int mode=1) {
        for (size_t i=0; i<slots.size(); ++i) for (int p=0; p<3; ++p) {
            if (mode==2 && first+i!=7) continue;
            auto *w=slots[i][p];
            const auto &data=s.weights[first+i][p];
            if (ggml_backend_buffer_init_tensor(wb.get(),w)!=GGML_STATUS_SUCCESS) throw std::runtime_error("reset slot");
            ggml_backend_tensor_set(w,data.data(),0,data.size());
        }
        ggml_backend_synchronize(backend.get());
    }
    void run(const Sample &s, int reload, std::array<Row,8> &out) {
        if (reload && (reload==1 || first+slots.size()==8)) load(s,reload);
        ggml_backend_tensor_set(input,s.input.data(),0,sizeof(Row));
        if (ggml_backend_graph_compute(backend.get(),graph)!=GGML_STATUS_SUCCESS) throw std::runtime_error("compute failed");
        ggml_backend_synchronize(backend.get());
        for (size_t i=0; i<outputs.size(); ++i) ggml_backend_tensor_get(outputs[i],out[first+i].data(),0,sizeof(Row));
    }
};

static double millis(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}

int main(int argc, char **argv) try {
    if (argc!=6) throw std::runtime_error("split-probe sample first_backend second_backend first_slots parallel");
    Sample s(argv[1]);
    int count=std::stoi(argv[4]);
    if (count<1 || count>8) throw std::runtime_error("invalid slot count");
    const bool parallel=std::stoi(argv[5])!=0 && count<8;
    ggml_backend_load_all_from_path(".");
    Lane a(argv[2],0,count);
    std::unique_ptr<Lane> b;
    if (count<8) b=std::make_unique<Lane>(argv[3],count,8);
    a.load(s);
    if (b) b->load(s);
    std::array<Row,8> outputs;
    std::mutex mutex;
    std::condition_variable cv;
    bool pending=false, done=false, stop=false;
    int reload=0;
    Clock::time_point b0,b1;
    auto run_b=[&] { b0=Clock::now(); b->run(s,reload,outputs); b1=Clock::now(); };
    std::thread worker;
    if (parallel) worker=std::thread([&] {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv.wait(lock,[&]{return pending || stop;});
            if (stop) return;
            pending=false;
            lock.unlock();
            run_b();
            lock.lock();
            done=true;
            cv.notify_one();
        }
    });
    bool valid=true;
    constexpr int modes[]={0,2,1,1,2,0};
    for (int i=0; i<36; ++i) {
        reload=modes[i%6];
        auto start=Clock::now();
        if (parallel) {
            std::lock_guard<std::mutex> lock(mutex);
            done=false; pending=true; cv.notify_one();
        }
        auto a0=Clock::now();
        a.run(s,reload,outputs);
        auto a1=Clock::now();
        if (parallel) {
            std::unique_lock<std::mutex> lock(mutex);
            cv.wait(lock,[&]{return done;});
        } else if (b) run_b();
        Row y{};
        for (int e=0; e<8; ++e) for (size_t j=0; j<y.size(); ++j) y[j]+=s.mix[e]*outputs[e][j];
        auto end=Clock::now();
        double err=0,norm=0;
        for (size_t j=0;j<y.size();++j) {
            double diff=double(y[j])-s.reference[j];
            err+=diff*diff; norm+=double(s.reference[j])*s.reference[j];
        }
        double rel=std::sqrt(err/norm);
        valid=valid && std::isfinite(rel) && rel<0.05;
        if (i>=6) std::printf("{\"repeat\":%d,\"reload\":%d,\"wall_ms\":%.6f,\"overlap_ms\":%.6f,\"relative_l2\":%.8g}\n",
            i,reload,millis(start,end),b?std::max(0.,millis(std::max(a0,b0),std::min(a1,b1))):0.,rel);
    }
    if (parallel) {
        { std::lock_guard<std::mutex> lock(mutex); stop=true; cv.notify_one(); }
        worker.join();
    }
    return valid?0:2;
} catch(const std::exception &e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
