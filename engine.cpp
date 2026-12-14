#include "gguf.h"
#ifdef Q4_ANDROID_SERVICE
#include "ggml-backend.h"
#include "server.h"
#include <jni.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <signal.h>
#include <sys/prctl.h>
#include <unistd.h>

namespace fs = std::filesystem;
using Header = std::unique_ptr<gguf_context, decltype(&gguf_free)>;
constexpr int64_t MiB = 1 << 20;

static Header header(const fs::path &path) {
    Header h(gguf_init_from_file(path.c_str(), {true, nullptr}), gguf_free);
    if (!h) throw std::runtime_error("Cannot read GGUF header: " + path.string());
    return h;
}

static uint32_t integer(const gguf_context *h, const char *key, bool optional = false) {
    auto id = gguf_find_key(h, key);
    if (id < 0 && optional) return 0;
    if (id >= 0) {
        switch (gguf_get_kv_type(h, id)) {
            case GGUF_TYPE_UINT16: return gguf_get_val_u16(h, id);
            case GGUF_TYPE_UINT32: return gguf_get_val_u32(h, id);
            default: break;
        }
    }
    throw std::runtime_error(std::string("Missing or invalid GGUF field ") + key);
}

struct Weights { uint64_t dense = 0, expert = 0, rows = 0; bool minicpm = false; };

struct DraftWeights { uint64_t bytes = 0; uint32_t block_size = 0; };

static DraftWeights inspect_dflash(const fs::path &path) {
    auto h = header(path);
    auto arch = gguf_find_key(h.get(), "general.architecture");
    if (arch < 0 || gguf_get_kv_type(h.get(), arch) != GGUF_TYPE_STRING ||
            std::string(gguf_get_val_str(h.get(), arch)) != "dflash")
        throw std::runtime_error("Q4_DFLASH_DRAFT must point to a DFlash GGUF");
    const auto block_size = integer(h.get(), "dflash.block_size");
    if (block_size < 2 || block_size > 64)
        throw std::runtime_error("DFlash draft has an unsupported block size");
    return {fs::file_size(path), block_size};
}

static Weights inspect(const fs::path &first) {
    const std::string suffix = "-00001-of-00002.gguf";
    std::string path = first.string();
    auto h = header(first);
    auto k = gguf_find_key(h.get(), "general.architecture");
    if (k < 0 || gguf_get_kv_type(h.get(), k) != GGUF_TYPE_STRING) throw std::runtime_error("Missing architecture");
    std::string arch = gguf_get_val_str(h.get(), k);
    Weights w;
    w.minicpm = arch == "qwen35moe" && first.filename() == "MiniCPM-V-4_7-35B-A3B-IQ3_XS.gguf";
    if (!w.minicpm && (arch != "qwen4exp" || path.size() < suffix.size() ||
            path.compare(path.size()-suffix.size(), suffix.size(), suffix) != 0))
        throw std::runtime_error("Expected Qwen4 first shard or MiniCPM-V 4.7 IQ3_XS");
    auto field = [&](const char *key, bool optional = false) {
        return integer(h.get(), (arch + "." + key).c_str(), optional);
    };
    if (field("block_count") != 40 + field("nextn_predict_layers", true) ||
        field("embedding_length") != 2048 || field("expert_count") != 256 || field("expert_used_count") != 8)
        throw std::runtime_error("Unexpected model geometry");
    for (int shard = 0; shard < (w.minicpm ? 1 : 2); ++shard) {
        if (shard) {
            path.replace(path.size()-suffix.size(), suffix.size(), "-00002-of-00002.gguf");
            h = header(path);
        }
        if (!w.minicpm && (integer(h.get(), "split.count") != 2 || integer(h.get(), "split.no") != static_cast<unsigned>(shard)))
            throw std::runtime_error("Unexpected GGUF split numbering");
        auto bytes = fs::file_size(path);
        auto start = gguf_get_data_offset(h.get());
        for (int64_t i = 0; i < gguf_get_n_tensors(h.get()); ++i) {
            std::string name = gguf_get_tensor_name(h.get(), i);
            auto offset = gguf_get_tensor_offset(h.get(), i);
            auto length = gguf_get_tensor_size(h.get(), i);
            if (start > bytes || offset > bytes-start || length > bytes-start-offset)
                throw std::runtime_error("Truncated tensor: " + name);
            if (shard == 1 && (gguf_get_n_tensors(h.get()) != 1 || name != "per_layer_token_embd.weight"))
                throw std::runtime_error("Expected a dedicated PLE second shard");
            if (name == "per_layer_token_embd.weight" || name == "token_embd.weight") w.rows += length;
            else if (name.find("_exps.weight") != std::string::npos) w.expert += length;
            else w.dense += length;
        }
        if (gguf_get_n_tensors(h.get()) == 0) throw std::runtime_error("Empty GGUF shard");
    }
    if (!w.expert) throw std::runtime_error("Missing routed expert tensors");
    return w;
}

static int64_t available_mib() {
    std::ifstream in("/proc/meminfo");
    for (std::string line; std::getline(in, line);) {
        std::istringstream fields(line);
        std::string key;
        int64_t kib;
        if (fields >> key >> kib && key == "MemAvailable:") return kib / 1024;
    }
    throw std::runtime_error("Missing MemAvailable in /proc/meminfo");
}

static int run_engine(int argc, char **argv, const char *service_libs = nullptr) try {
    const char *app_dir = getenv("Q4_APP_STATE_DIR");
    if (app_dir && !service_libs) {
        const char *parent = getenv("Q4_APP_PARENT_PID");
        if (!parent || prctl(PR_SET_PDEATHSIG, SIGKILL) == -1 ||
            std::to_string(getppid()) != parent)
            throw std::runtime_error("App process unavailable");
    }
    if (argc < 3 || argc > 4) throw std::runtime_error("Usage: qwen4-stream plan|serve FIRST.gguf [--baseline|--npu|--npu-wide|--hybrid]");
    std::string mode = argv[1];
    bool baseline = argc == 4 && std::string(argv[3]) == "--baseline";
    bool gpu = argc == 4 && std::string(argv[3]) == "--hybrid";
    bool wide = gpu || (argc == 4 && std::string(argv[3]) == "--npu-wide");
    bool npu = wide || (argc == 4 && std::string(argv[3]) == "--npu");
    if ((argc == 4 && !baseline && !npu) || (mode != "plan" && mode != "serve")) throw std::runtime_error("Invalid option");
    auto model = fs::canonical(argv[2]);
    auto w = inspect(model);
    if (w.minicpm && gpu) throw std::runtime_error("GPU PLE is specific to Qwen4; choose CPU or NPU");
    fs::path dflash_path;
    DraftWeights dflash;
    const char *dflash_env = getenv("Q4_DFLASH_DRAFT");
    if (dflash_env && *dflash_env) {
        if (!gpu || w.minicpm)
            throw std::runtime_error("Q4_DFLASH_DRAFT requires Qwen4 --hybrid mode");
        dflash_path = fs::canonical(dflash_env);
        dflash = inspect_dflash(dflash_path);
    }
    int dflash_n_max = 0;
    if (const char *dev = getenv("Q4_DFLASH_DEVICE")) {
        if (dflash_path.empty() || (strcmp(dev, "cpu") && strcmp(dev, "htp") && strcmp(dev, "htp-cpu-selector")))
            throw std::runtime_error("Q4_DFLASH_DEVICE expects cpu, htp or htp-cpu-selector with Q4_DFLASH_DRAFT");
    }
    if (!dflash_path.empty()) {
        dflash_n_max = std::min<int>(3, dflash.block_size - 1);
        if (const char *nmax = getenv("Q4_DFLASH_N_MAX")) {
            size_t end = 0;
            dflash_n_max = std::stoi(nmax, &end);
            if (end != strlen(nmax) || dflash_n_max < 1 || dflash_n_max >= dflash.block_size)
                throw std::runtime_error("Q4_DFLASH_N_MAX must be between 1 and block_size - 1");
        }
    }
    fs::path projector;
    if (w.minicpm) projector = fs::canonical(model.parent_path() / "mmproj-model-f16.gguf");
    auto avail = available_mib();
    // Reserve space for Android, the recurrent state, attention KV and scratch buffers.
    const int row_window = 64;
    int ubatch = w.minicpm ? 128 : wide ? 64 : 16;
    if (gpu) {
        if (const char *width = getenv("Q4_HYBRID_UBATCH")) {
            if (strcmp(width, "256") == 0) ubatch = 256;
            else if (strcmp(width, "128") == 0) ubatch = 128;
            else if (strcmp(width, "64") != 0)
                throw std::runtime_error("Q4_HYBRID_UBATCH must be 64, 128 or 256");
        }
    }
    auto spare = avail - static_cast<int64_t>((w.dense + MiB-1)/MiB)
                 - static_cast<int64_t>((dflash.bytes + MiB-1)/MiB) - 2304 - row_window - (gpu ? 64 : 0)
                 - (ubatch >= 128 ? 4 * ubatch : 0);
    if (w.minicpm) spare -= static_cast<int64_t>((fs::file_size(projector) + MiB-1)/MiB) + 384;
    int cache = (baseline || spare < 1500) ? 0 : static_cast<int>(std::min<int64_t>(spare / 128 * 128, 5120));
    if (const char *cap = getenv("Q4_CACHE_CAP_MIB")) {
        size_t end = 0;
        int limit = std::stoi(cap, &end);
        if (end != strlen(cap) || limit < 0 || limit > 5120)
            throw std::runtime_error("Q4_CACHE_CAP_MIB must be between 0 and 5120");
        cache = std::min(cache, limit);
    }
    if (cache < 1500) cache = 0;
    const char *ahead = getenv("Q4_PREFETCH_EXPERTS");
    bool adaptive = ahead && !strcmp(ahead, "adaptive");
    if (ahead && !adaptive && strcmp(ahead, "1") && strcmp(ahead, "2"))
        throw std::runtime_error("Q4_PREFETCH_EXPERTS expects 1, 2 or adaptive");
    bool prefetch = ahead && cache > 0;
    std::cerr << (w.minicpm ? "minicpm_v47:" : "q4_lite:") << " dense=" << w.dense/MiB << " routed=" << w.expert/MiB << " row_tables=" << w.rows/MiB
              << " available=" << avail << " expert_cache=" << cache << " row_window=" << (baseline ? 0 : row_window)
              << " MiB, output=" << (npu ? "HTP0" : "CPU") << " ubatch=" << ubatch
              << " ple=" << (gpu ? "Adreno-requested" : "CPU") << " two_wave=" << (wide && cache > 0)
              << " prefetch=" << (prefetch ? ahead : "off");
    if (!dflash_path.empty())
        std::cerr << " dflash=" << dflash_path.filename().string() << " dflash_n_max=" << dflash_n_max
                  << " dflash_mib=" << (dflash.bytes + MiB-1) / MiB;
    std::cerr << "\n";
    if (mode == "plan") return 0;
    if (spare < 0) throw std::runtime_error("Insufficient available memory for dense weights and working buffers");
    auto bin = service_libs ? fs::canonical(service_libs) : fs::canonical("/proc/self/exe").parent_path();
    auto state = app_dir ? fs::canonical(app_dir) : bin / "state";
    if (gpu) setenv("Q4_GPU_PLE", "1", 1);
    else unsetenv("Q4_GPU_PLE");
    if (!gpu || w.minicpm) unsetenv("Q4_HTP_QKV");
    if (!gpu || w.minicpm) unsetenv("Q4_HTP_TRUNK");
    unsetenv("Q4_HTP_MODULE");
    if (npu) {
        auto drivers = app_dir ? state / "dsp" : bin / "npu";
        auto module = fs::canonical(app_dir ? bin / "libqwen4-htp-host.so" : drivers / "libggml-hexagon.so");
        setenv("Q4_HTP_MODULE", module.c_str(), 1);
        setenv("ADSP_LIBRARY_PATH", drivers.c_str(), 1);
        setenv("GGML_HEXAGON_DEVICES", "HTP0", 1);
    }
    fs::create_directories(state);
    fs::current_path(bin);
    std::string threads = "4";
    const char *draft = nullptr;
    if (gpu && !w.minicpm) {
        if (const char *value = getenv("Q4_DECODE_THREADS")) {
            if (strcmp(value, "4") && strcmp(value, "6") && strcmp(value, "8"))
                throw std::runtime_error("Q4_DECODE_THREADS expects 4, 6 or 8");
            threads = value;
        }
        draft = getenv("Q4_MTP_WIDTH");
        if (draft && strcmp(draft, "1") && strcmp(draft, "2"))
            throw std::runtime_error("Q4_MTP_WIDTH expects 1 or 2");
        std::cerr << "q4-decode: threads=" << threads << " batch_threads=4 mtp_width=" << (draft ? draft : "0") << "\n";
    }
    std::vector<std::string> args = {(bin/"libbmoe-server.so").string(), "-m", model.string(), "--moe-stream",
        "--no-auto", "--cache-mb", std::to_string(cache), "--dense-weights", "mmap", "--io-threads", "4",
        "--threads", threads, "--ctx-size", "2048", "--ubatch", std::to_string(ubatch), "--overlap", "--host", "127.0.0.1",
        "--port", app_dir ? "0" : "18766", "--no-think", "--chat-only", "--data-dir", state.string(), "--models-dir", model.parent_path().string()};
    if (app_dir) args.insert(args.end(), {"--api-key-file", (state / "key").string()});
    if (threads != "4") args.insert(args.end(), {"--threads-batch", "4"});
    if (!w.minicpm) {
        if (const char *io = getenv("Q4_EXPERT_IO")) {
            if (!strcmp(io, "buffered")) args.emplace_back("--no-odirect");
            else if (strcmp(io, "direct")) throw std::runtime_error("Q4_EXPERT_IO expects direct or buffered");
        }
        if (const char *ms = getenv("Q4_WORKER_WAIT_MS")) {
            if (!*ms || strspn(ms, "0123456789") != strlen(ms) || strlen(ms) > 3 || atoi(ms) > 200)
                throw std::runtime_error("Q4_WORKER_WAIT_MS expects 0..200");
        }
    }
    if (!dflash_path.empty()) {
        args.insert(args.end(), {"--dflash", "--draft-model", dflash_path.string(),
                                 "--draft", std::to_string(dflash_n_max)});
    } else if (draft) {
        args.insert(args.end(), {"--mtp", "--draft", draft});
    }
    if (w.minicpm) args.insert(args.end(), {"--mmproj", projector.string(), "--image-max-tokens", "128"});
    else args.insert(args.end(), {"--dense-mapped", "per_layer_token_embd.weight"});
    if (prefetch) args.insert(args.end(), {"--predict-prefetch", "--predict-spec-max", adaptive ? "1" : ahead});
    if (wide && cache > 0) args.emplace_back("--io-two-wave");
    if (npu && getenv("GGML_HEXAGON_PROFILE")) args.emplace_back("--llama-debug");
    if (!baseline) args.insert(args.end(), {"--row-stream", "--row-stream-mb", std::to_string(row_window)});
    std::vector<char *> pointers;
    for (auto &arg : args) pointers.push_back(arg.data());
    pointers.push_back(nullptr);
#ifdef Q4_ANDROID_SERVICE
    // /proc/self/exe points to app_process64 in the bound service. Find the
    // packaged, scored CPU variants beside the JNI library before server init.
    ggml_backend_load_all_from_path(bin.c_str());
    return bmoe::server::run(static_cast<int>(args.size()), pointers.data());
#else
    execv(pointers.front(), pointers.data());
    throw std::runtime_error(std::string("execv: ")+std::strerror(errno));
#endif
} catch (const std::exception &e) {
    std::cerr << "qwen4-stream: " << e.what() << '\n';
    return 1;
}

#ifdef Q4_ANDROID_SERVICE
extern "C" JNIEXPORT void JNICALL
Java_dev_qwen4_streamchat_NpuService_serve(JNIEnv *env, jclass, jstring libs, jstring state,
                                           jstring model, jint log_fd, jboolean gpu) {
    if (dup2(log_fd, STDOUT_FILENO) == -1 || dup2(log_fd, STDERR_FILENO) == -1) return;
    const char *dir = env->GetStringUTFChars(libs, nullptr);
    const char *data = env->GetStringUTFChars(state, nullptr);
    const char *file = env->GetStringUTFChars(model, nullptr);
    if (!dir || !data || !file) return;
    setenv("Q4_APP_STATE_DIR", data, 1);
#ifdef Q4_PROFILE_APK_NPU
    setenv("GGML_HEXAGON_PROFILE", "1", 1);
#endif
    std::string path(file);
    char name[] = "qwen4-stream", command[] = "serve", npu_mode[] = "--npu-wide", hybrid_mode[] = "--hybrid";
    char *argv[] = {name, command, path.data(), gpu ? hybrid_mode : npu_mode};
    run_engine(4, argv, dir);
    env->ReleaseStringUTFChars(model, file);
    env->ReleaseStringUTFChars(state, data);
    env->ReleaseStringUTFChars(libs, dir);
}
#else
int main(int argc, char **argv) { return run_engine(argc, argv); }
#endif



