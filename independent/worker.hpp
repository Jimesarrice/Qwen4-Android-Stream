#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>

// At most one expert dispatch in flight. Exceptions cross back to the caller
// before it advances the layer or uses the shared RPC buffers again.
class ExpertWorker {
    std::mutex lock;
    std::condition_variable cv;
    bool stop = false, ready = false;
    std::atomic<bool> busy{false};
    std::function<void()> task;
    std::exception_ptr failure;
    std::thread thread;
    void loop() {
        std::unique_lock<std::mutex> guard(lock);
        while (true) {
            cv.wait(guard, [&] { return ready || stop; });
            if (stop)
                return;
            auto work = std::move(task);
            ready = false;
            guard.unlock();
            std::exception_ptr error;
            try {
                work();
            } catch (...) {
                error = std::current_exception();
            }
            guard.lock();
            failure = error;
            busy.store(false, std::memory_order_release);
            cv.notify_all();
        }
    }

  public:
    ExpertWorker() : thread([this] { loop(); }) {}
    ~ExpertWorker() {
        {
            std::lock_guard<std::mutex> guard(lock);
            stop = true;
            cv.notify_all();
        }
        thread.join();
    }
    // Single submitting thread, exactly one wait per successful submit.
    template <class F> void submit(F work) {
        std::lock_guard<std::mutex> guard(lock);
        failure = nullptr;
        task = std::move(work);
        ready = true;
        busy.store(true, std::memory_order_relaxed);
        cv.notify_one();
    }
    // Only the submitter polls. Keep the mutex for exception transfer and
    // the predicate for a completion racing the timeout.
    bool wait(int spin_us = 0) {
        bool polled = false;
        if (spin_us > 0) {
            using Timer = std::chrono::steady_clock;
            const auto until = Timer::now() + std::chrono::microseconds(spin_us);
            do {
                for (int i = 0; i < 64; ++i) {
                    if (!busy.load(std::memory_order_acquire)) {
                        polled = true;
                        break;
                    }
                }
            } while (!polled && Timer::now() < until);
        }
        std::unique_lock<std::mutex> guard(lock);
        cv.wait(guard, [&] { return !busy.load(std::memory_order_relaxed); });
        if (failure)
            std::rethrow_exception(failure);
        return polled;
    }
    template <class F, class G> bool overlap(F work, G local, int spin_us = 0) {
        submit(std::move(work));
        std::exception_ptr local_error;
        try {
            local();
        } catch (...) {
            local_error = std::current_exception();
        }
        const bool polled = wait(spin_us);
        if (local_error)
            std::rethrow_exception(local_error);
        return polled;
    }
};
