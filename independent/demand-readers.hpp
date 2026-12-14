#pragma once
#include "worker.hpp"
#include <algorithm>
#include <atomic>
#include <memory>
#include <stdexcept>
#include <vector>

// The dispatch thread also reads. Give each active helper one slot before
// letting faster readers claim additional slots. Each owns its repack scratch.
class DemandReaders {
    std::vector<std::unique_ptr<ExpertWorker>> helpers;
  public:
    explicit DemandReaders(int width) {
        if (width < 2 || width > 8) throw std::invalid_argument("reader pool needs 2..8 readers");
        for (int i = 1; i < width; ++i) helpers.emplace_back(new ExpertWorker);
    }
    template <class Fill> void read(int count, Fill fill) {
        if (count < 1) return;
        const int active = std::min(count, 1 + int(helpers.size()));
        std::atomic<int> next{active};
        auto work = [&](int worker) {
            for (int i = worker; i < count; i = next.fetch_add(1, std::memory_order_relaxed))
                fill(i, worker);
        };
        std::exception_ptr failure;
        int sent = 0;
        try {
            for (; sent < active - 1; ++sent)
                helpers[sent]->submit([&, id = sent + 1] { work(id); });
            work(0);
        } catch (...) { failure = std::current_exception(); }
        // Drain on all exits. The buffers and lambda captures belong to the
        // current layer and cannot be reused or discarded while reads run.
        for (int i = 0; i < sent; ++i) {
            try { helpers[i]->wait(); }
            catch (...) { if (!failure) failure = std::current_exception(); }
        }
        if (failure) std::rethrow_exception(failure);
    }
};
