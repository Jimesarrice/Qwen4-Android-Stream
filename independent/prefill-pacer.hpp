#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

// Opt-in lab mode. Only the forward caller sleeps, after the layer's join.
class PrefillPacer {
    using Timer = std::chrono::steady_clock;
    struct Zone {
        std::string name;
        int fd;
        explicit Zone(const std::string &path, const std::string &type)
            : name(type), fd(open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
            if (fd < 0) throw std::runtime_error("cannot monitor " + name);
        }
        Zone(const Zone &) = delete;
        ~Zone() { close(fd); }
        int read_mc() const {
            char buf[32]{};
            auto n = pread(fd, buf, sizeof(buf)-1, 0);
            char *end = nullptr;
            long value = std::strtol(buf, &end, 10);
            if (n <= 0 || (*end && *end != '\n') || value <= 0 || value >= 150000)
                throw std::runtime_error("invalid sensor " + name);
            return int(value);
        }
    };
    std::vector<std::unique_ptr<Zone>> zones;
    int peak = 0, samples = 0, waits = 0, triggers = 0;
    std::string hottest;
    double read_s = 0, wait_s = 0;
    Timer::time_point due{};
    bool active = false;
    int sample() {
        auto begin = Timer::now();
        int mc = 0;
        for (auto &z : zones) {
            mc = std::max(mc, z->read_mc());
            if (mc > peak) { peak = mc; hottest = z->name; }
        }
        ++samples;
        read_s += std::chrono::duration<double>(Timer::now()-begin).count();
        if (mc >= 90000) {
            report();
            throw std::runtime_error("prefill thermal stop");
        }
        return mc;
    }
    void pause_ms(int ms) {
        auto begin = Timer::now();
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        wait_s += std::chrono::duration<double>(Timer::now()-begin).count();
        ++waits;
    }
public:
    PrefillPacer() {
        const std::string root = "/sys/class/thermal/";
        std::unique_ptr<DIR, decltype(&closedir)> dir(opendir(root.c_str()), closedir);
        if (!dir) throw std::runtime_error("thermal zones unavailable");
        bool cpu = false, dsp = false;
        while (auto *entry = readdir(dir.get())) {
            if (std::string(entry->d_name).find("thermal_zone") != 0) continue;
            const auto path = root + entry->d_name;
            std::string type;
            std::ifstream(path+"/type") >> type;
            if (type.find("hw-trip") != std::string::npos) continue;
            bool c = type.find("cpu-") == 0, d = type.find("nsph") == 0;
            if (!c && !d && type.find("qmx-") != 0 && type.find("gpuss-") != 0 && type != "ddr") continue;
            zones.emplace_back(std::make_unique<Zone>(path+"/temp",type));
            cpu |= c;
            dsp |= d;
        }
        if (!cpu || !dsp) throw std::runtime_error("missing CPU/DSP sensors");
        sample();
        fprintf(stderr, "pacer enabled zones=%zu soft_mC=60000 hard_mC=90000\n",zones.size());
    }
    void tick() {
        if (Timer::now() < due) return;
        int mc = sample();
        if (!active && mc >= 60000) { active = true; ++triggers; }
        if (mc >= 80000) {
            auto deadline = Timer::now()+std::chrono::seconds(10);
            do {
                if (Timer::now() >= deadline) throw std::runtime_error("prefill cooldown timeout");
                pause_ms(40);
                mc = sample();
            } while (mc > 70000);
        }
        if (mc <= 56000) active = false;
        if (active) pause_ms(1 + std::max(0,mc-60000)/1000);
        due = Timer::now() + std::chrono::milliseconds(active ? 10 : 35);
    }
    void report(const char *phase = "prefill") const {
        fprintf(stderr,"%s pacer samples=%d triggers=%d waits=%d wait_s=%.6f read_s=%.6f peak_mC=%d zone=%s\n",
                phase,samples,triggers,waits,wait_s,read_s,peak,hottest.c_str());
    }
};
