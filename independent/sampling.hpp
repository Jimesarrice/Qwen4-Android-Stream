#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

// Counter-based draws are keyed by the absolute predicted position. Rejected
// speculative suffixes never advance a shared generator or change later draws.
struct TargetSampling {
    float temperature = 0.f;
    int top_k = 20;
    double top_p = .95;
    uint64_t seed = 42;
    bool enabled() const { return temperature > 0.f; }
    static uint64_t mix(uint64_t x) {
        x += UINT64_C(0x9e3779b97f4a7c15);
        x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
        return x ^ (x >> 31);
    }
    double uniform(uint64_t position) const {
        return double(mix(seed ^ mix(position)) >> 11) * 0x1.0p-53;
    }
    struct Candidate { float value; int id; };
    static bool better(const Candidate &a, const Candidate &b) {
        return a.value != b.value ? a.value > b.value : a.id < b.id;
    }
    int draw(const float *logits, int count, uint64_t position) const {
        if (!enabled() || !std::isfinite(temperature) || top_k < 1 ||
            top_k > 128 || top_k > count || !(top_p > 0. && top_p <= 1.))
            throw std::runtime_error("invalid target sampling configuration");
        std::vector<Candidate> heap;
        heap.reserve(top_k);
        for (int id = 0; id < count; ++id) {
            if (!std::isfinite(logits[id])) continue;
            Candidate c{logits[id], id};
            if (int(heap.size()) < top_k) {
                heap.push_back(c);
                std::push_heap(heap.begin(), heap.end(), better);
            } else if (better(c, heap.front())) {
                std::pop_heap(heap.begin(), heap.end(), better);
                heap.back() = c;
                std::push_heap(heap.begin(), heap.end(), better);
            }
        }
        if (heap.empty()) throw std::runtime_error("no finite target logits");
        std::sort(heap.begin(), heap.end(), better);
        std::vector<double> weights(heap.size());
        double sum = 0.;
        for (size_t i = 0; i < heap.size(); ++i) {
            weights[i] = std::exp((double(heap[i].value) - heap[0].value) / temperature);
            sum += weights[i];
        }
        double kept = 0.;
        size_t end = 0;
        do { kept += weights[end++]; } while (end < heap.size() && kept < top_p * sum);
        double draw = uniform(position) * kept;
        for (size_t i = 0; i < end; ++i) {
            draw -= weights[i];
            if (draw < 0.) return heap[i].id;
        }
        return heap[end-1].id;
    }
};
