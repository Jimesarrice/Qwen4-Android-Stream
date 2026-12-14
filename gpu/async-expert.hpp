#pragma once
#include "expert-dispatch.hpp"
#include <condition_variable>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>

// One optional decode job per resident expert. Copy the input before the CPU graph advances.
class AsyncExpert {
    using Row = std::array<float, 2048>;
    ggml_backend_t backend;
    std::array<ggml_tensor *,3> weights;
    std::mutex &backend_lock;
    std::mutex mutex;
    std::condition_variable cv;
    enum State { idle, queued, running, ready };
    State state=idle;
    bool stop=false;
    const void *key=nullptr;
    Row input{}, output{};
    std::exception_ptr error;
    std::thread worker;

    void loop() {
        std::unique_ptr<ExpertDispatch> graph;
        std::unique_lock<std::mutex> guard(mutex);
        for (;;) {
            cv.wait(guard,[&]{return stop || state==queued;});
            if (stop) break;
            state=running;
            guard.unlock();
            std::exception_ptr failure;
            try {
                std::lock_guard<std::mutex> device_guard(backend_lock);
                if (!graph) graph=std::make_unique<ExpertDispatch>(backend,weights,1);
                graph->run(input.data(),output.data());
            } catch (...) { failure=std::current_exception(); }
            guard.lock();
            error=failure;
            state=ready;
            cv.notify_all();
        }
    }
public:
    AsyncExpert(ggml_backend_t b, const std::array<ggml_tensor *,3> &w, std::mutex &lock)
        : backend(b), weights(w), backend_lock(lock), worker(&AsyncExpert::loop,this) {}
    ~AsyncExpert() {
        { std::lock_guard<std::mutex> guard(mutex); stop=true; cv.notify_all(); }
        worker.join();
    }
    void submit(const void *owner, const void *src) {
        std::lock_guard<std::mutex> guard(mutex);
        if (state==queued || state==running) return;
        key=owner;
        std::memcpy(input.data(),src,sizeof(input));
        state=queued;
        cv.notify_all();
    }
    bool take(const void *owner, const void *src, Row &dst) {
        std::unique_lock<std::mutex> guard(mutex);
        auto matches=[&]{return state!=idle && key==owner && !std::memcmp(input.data(),src,sizeof(input));};
        if (!matches()) return false;
        cv.wait(guard,[&]{return state==ready || !matches();});
        if (!matches()) return false;
        state=idle;
        if (error) std::rethrow_exception(error);
        dst=output;
        return true;
    }
};
