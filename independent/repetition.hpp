#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

// Request-local history. Speculative rows inspect a hypothetical prefix without
// mutating the committed history, so rejected draft tokens never leak to later rounds.
class RepetitionHistory {
    std::vector<int> history;
    int window;
  public:
    const float penalty;
    RepetitionHistory(float value = 1.f, int last_n = 64) : window(last_n), penalty(value) {
        if (!std::isfinite(value) || value < 1.f || value > 1.5f || last_n < 1 || last_n > 4096)
            throw std::runtime_error("invalid repetition penalty");
    }
    bool enabled() const { return penalty != 1.f; }
    void observe(int id) {
        history.push_back(id);
        if (int(history.size()) > window) history.erase(history.begin());
    }
    void seed(const std::vector<int> &ids) {
        history.assign(ids.end() - std::min(ids.size(), size_t(window)), ids.end());
    }
    std::vector<uint8_t> masks(int vocab, const std::vector<int> &trial, int rows) const {
        if (vocab < 1 || rows < 1 || rows > 8 || (!trial.empty() && int(trial.size()) != rows))
            throw std::runtime_error("invalid repetition mask shape");
        std::vector<uint8_t> result(vocab, 0);
        auto prefix = history;
        for (int row = 0; row < rows; ++row) {
            // trial[0] is the anchor already present at the end of history.
            if (row > 0) {
                prefix.push_back(trial[row]);
                if (int(prefix.size()) > window) prefix.erase(prefix.begin());
            }
            for (int id : prefix) {
                if (id < 0 || id >= vocab) throw std::runtime_error("invalid history token");
                result[id] |= uint8_t(1u << row);
            }
        }
        return result;
    }
    static float adjust(float logit, float penalty) {
        return logit <= 0.f ? logit * penalty : logit / penalty;
    }
};
