#pragma once
#include "shape.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

// KiB throughout. Supports both uniform and entropy-aware per-layer slot budgets.
struct MemoryPolicy {
    static constexpr long per_layer_slot = PANEL_EXPERT / 1024; // 1056 KiB per expert slot
    static constexpr long slot = 40L * per_layer_slot;          // 42240 KiB (41.25 MiB) for 1 slot across 40 layers
    static constexpr long MiB = 1024L;
    static constexpr int floor_slots = 128; // two arbitrary eight-row tiles
    static constexpr int ceiling = 256;
    static_assert(PANEL_EXPERT % 1024 == 0 && ceiling <= FD_BLOCK_SLOTS);
    int cap = 0, low_samples = 0, samples = 0, shrinks = 0;
    std::array<int, 40> layer_caps{};
    int total_slots = 0;
    int min_layer_cap = 0;
    int max_layer_cap = 0;
    bool non_uniform = false;
    // Calibrated per-layer routing dispersion weights for Qwen4-35B-A3B (higher = more dispersed -> needs more slots).
    static constexpr std::array<int, 40> entropy_weights = {
        236, 220, 232, 212, 204, 180, 152, 148, 148, 160,
        144, 148, 176, 188, 204, 152, 156, 176, 188, 156,
        136, 136, 184, 152, 132, 128, 160, 144, 132, 140,
        124, 144, 136, 132, 156, 144, 152, 160, 168, 216
    };
    // Keep enough room for the file-backed verifier even at short windows.
    // A small KV reservation must not buy another 660 MiB of pinned experts.
    bool protect_verifier = false;
    static int headroom_mib(bool dense, bool protect, long kv_kib) {
        if (!dense) return 2304;
        return protect ? std::max(1408, 2048 - int(kv_kib / MiB)) : 1408;
    }
    long bytes_per_token = 0;
    int window = 0;
    long remaining(int pos) const {
        return (long(std::max(0, window - pos)) * bytes_per_token + 1023) / 1024;
    }
    long expert_reserve_kib() const {
        return long(total_slots) * per_layer_slot;
    }
    void set_uniform(int c) {
        cap = c;
        layer_caps.fill(c);
        total_slots = 40 * c;
        min_layer_cap = max_layer_cap = c;
        non_uniform = false;
    }
    // Distribute `avg_cap * 40` total slots across 40 layers proportional to calibrated routing entropy.
    // Every layer stays within [min_cap, max_cap] and is a multiple of 8 slots.
    void build_non_uniform(int avg_cap, int min_cap = floor_slots, int max_cap = ceiling) {
        avg_cap = std::clamp(avg_cap, min_cap, max_cap);
        if (avg_cap >= max_cap || avg_cap <= min_cap) {
            set_uniform(avg_cap);
            return;
        }
        const int target_total = avg_cap * 40;
        double sum_w = 0.0;
        for (int w : entropy_weights) sum_w += double(w);
        const double mean_w = sum_w / 40.0;
        double gain = 1.0;
        if (const char *g_env = getenv("QSTREAM_ENTROPY_GAIN")) {
            double g = std::atof(g_env);
            if (g >= 0.0 && g <= 2.5) gain = g;
        }
        std::array<double, 40> raw{};
        std::array<int, 40> caps{};
        int cur_total = 0;
        for (int l = 0; l < 40; ++l) {
            double v = double(avg_cap) + gain * (double(entropy_weights[l]) - mean_w) * (double(avg_cap) / mean_w);
            int c = int(std::lround(v / 8.0)) * 8;
            c = std::clamp(c, min_cap, max_cap);
            raw[l] = v;
            caps[l] = c;
            cur_total += c;
        }
        // Adjust in 8-slot steps to match target_total closely without violating [min_cap, max_cap].
        while (cur_total < target_total) {
            int best = -1;
            double best_err = -1e9;
            for (int l = 0; l < 40; ++l) {
                if (caps[l] + 8 > max_cap) continue;
                double err = raw[l] - double(caps[l]);
                if (err > best_err) { best_err = err; best = l; }
            }
            if (best < 0) break;
            caps[best] += 8;
            cur_total += 8;
        }
        while (cur_total > target_total) {
            int best = -1;
            double best_err = 1e9;
            for (int l = 0; l < 40; ++l) {
                if (caps[l] - 8 < min_cap) continue;
                double err = raw[l] - double(caps[l]);
                if (err < best_err) { best_err = err; best = l; }
            }
            if (best < 0) break;
            caps[best] -= 8;
            cur_total -= 8;
        }
        layer_caps = caps;
        total_slots = cur_total;
        min_layer_cap = *std::min_element(caps.begin(), caps.end());
        max_layer_cap = *std::max_element(caps.begin(), caps.end());
        cap = cur_total / 40;
        non_uniform = (min_layer_cap != max_layer_cap);
    }
    int start(long available, int context, long kv_bytes, int maximum = ceiling,
              int os_headroom_mib = 2304, bool protect = false) {
        protect_verifier = protect;
        low_samples = samples = shrinks = 0;
        window = context;
        bytes_per_token = kv_bytes;
        if (available < 0) throw std::runtime_error("auto slots need MemAvailable");
        const long budget = available - remaining(0) - long(os_headroom_mib) * MiB;
        if (budget < floor_slots * slot)
            throw std::runtime_error("insufficient available RAM for 128 streamed slots and KV reserve");
        // Phase 8A: Non-uniform entropy-aware allocation when QSTREAM_ENTROPY_SLOTS is enabled.
        // Keeps strict headroom (>= 1.80 GiB avail_min) while exploiting available RAM on 16GB devices.
        const bool want_entropy = getenv("QSTREAM_ENTROPY_SLOTS") != nullptr;
        if (want_entropy) {
            const long budget_256 = available - remaining(0) - long(os_headroom_mib) * MiB;
            if (maximum == ceiling && budget_256 >= ceiling * slot + 1536 * MiB) {
                set_uniform(ceiling);
                return cap;
            }
            // `available` already has static reserves (HMX dense, draft, QSA, stage) subtracted.
            // Keep >= 1984 MiB OS headroom on top of remaining(0) and cap initial prefill avg <= 144
            // when total budget cannot afford 256-slot residency, ensuring avail_min >= 2.0 GiB
            // (well above the 1.80 GiB gate) regardless of HC quantization format.
            long extra_os_mib = 1984L;
            if (const char *h_env = getenv("QSTREAM_ENTROPY_HEADROOM_MIB")) {
                long h = std::atol(h_env);
                if (h >= 1024 && h <= 4096) extra_os_mib = h;
            }
            const long usable = available - remaining(0) - extra_os_mib * MiB;
            // On partial-residency devices (< 256 slots), require at least +1280 MiB extra margin
            // before crossing 144 avg slots so peak prefill avail_min stays >= 2.0 GiB.
            const int default_cap = (usable >= 160 * slot + 1280 * MiB) ? maximum : 144;
            int max_avg = int(std::clamp<long>(usable / slot / 8 * 8, floor_slots, std::min(maximum, default_cap)));
            if (const char *forced = getenv("QSTREAM_ENTROPY_AVG")) {
                int f = std::atoi(forced);
                if (f >= floor_slots && f <= ceiling) max_avg = std::min(max_avg, f);
            }
            if (const char *cap_env = getenv("QSTREAM_ENTROPY_MAX_AVG")) {
                int m = std::atoi(cap_env);
                if (m >= floor_slots && m <= ceiling) max_avg = std::min(max_avg, m);
            }
            int min_l = floor_slots;
            if (const char *min_env = getenv("QSTREAM_ENTROPY_MIN_LAYER")) {
                int v = std::atoi(min_env);
                if (v >= 64 && v <= floor_slots && v % 8 == 0) min_l = v;
            }
            build_non_uniform(max_avg, min_l, ceiling);
            return cap;
        }
        // A transient high MemAvailable sample can clear 160 by a few MiB.
        // Leave an extra page-cache margin before crossing this boundary.
        const int limit = protect && budget < 160 * slot + 512 * MiB ? 144 :
                          budget >= ceiling * slot + 1536 * MiB ? ceiling :
                          budget >= 208 * slot + 3072 * MiB ? 208 :
                          budget >= 192 * slot + 1536 * MiB ? 192 : 176;
        int selected = int(std::min<long>(std::min(maximum, limit), budget / slot / 16 * 16));
        set_uniform(selected);
        return cap;
    }
    int observe(long available, int pos) {
        ++samples;
        if (available < 0) { low_samples = 0; return cap; }
        const long free = available - remaining(pos);
        // The full future KV allocation is a separate constraint from
        // present page-cache pressure. React before the 1.80 GiB floor.
        const long raw_low = protect_verifier ? 1920 * MiB : 0;
        const long kv_low = (protect_verifier ? 1408 : 1536) * MiB;
        if (free >= kv_low && available >= raw_low) { low_samples = 0; return cap; }
        if (++low_samples < 2 && free >= 768 * MiB &&
            (!protect_verifier || available >= 1844 * MiB)) return cap;
        low_samples = 0;
        const long group = 16 * slot;
        const long deficit = protect_verifier ?
            std::max(2112 * MiB - available, 1792 * MiB - free) : 2048 * MiB - free;
        const int drop = int((deficit + group - 1) / group) * 16;
        const int next = std::max(floor_slots, cap - drop);
        if (free + (cap - next) * slot < 768 * MiB)
            throw std::runtime_error("critical memory pressure at minimum streamed capacity");
        if (next < cap) {
            ++shrinks;
            if (non_uniform) build_non_uniform(next, floor_slots, ceiling);
            else set_uniform(next);
        }
        return cap;
    }
};
