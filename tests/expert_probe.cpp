#include "ggml.h"
#include "../gpu/expert-dispatch.hpp"
#include <cstring>
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
static std::vector<char> read_bytes(const std::string &name, size_t count, size_t offset = 0) {
    std::vector<char> data(count);
    std::ifstream file(name, std::ios::binary);
    if (!file.seekg(offset) || !file.read(data.data(), count)) throw std::runtime_error(name);
    return data;
}
static void save(const std::string &name, const void *data, size_t bytes) {
    if (!std::ofstream(name, std::ios::binary).write(static_cast<const char *>(data), bytes))
        throw std::runtime_error(name);
}

static void prepare(const std::string &prefix, int layer) {
    for (int p = 0; p < 3; ++p) {
        int cols = p == 2 ? 512 : 2048, rows = p == 2 ? 2048 : 512;
        auto raw = read_bytes(prefix + (p == 2 ? ".down_proj" : ".gate_up_proj"),
                              size_t(cols) * rows * 2, p == 1 ? size_t(cols) * rows * 2 : 0);
        std::vector<float> fp(cols * rows);
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(raw.data()), fp.data(), fp.size());
        auto type = p < 2 ? GGML_TYPE_Q3_K : layer == 0 ? GGML_TYPE_Q5_K : GGML_TYPE_Q4_K;
        std::vector<char> quant(ggml_row_size(type, cols) * rows);
        if (ggml_quantize_chunk(type, fp.data(), quant.data(), 0, rows, cols, nullptr) != quant.size())
            throw std::runtime_error("quantization size mismatch");
        save(prefix + ".q" + std::to_string(p), quant.data(), quant.size());
    }
}

int main(int argc, char **argv) try {
    if (argc != 5 && argc != 6) throw std::runtime_error("expert-probe DIRECTORY LAYER BACKEND WIDTH [Q4_0_FFN_DIM]");
    const int layer = std::stoi(argv[2]), n = std::stoi(argv[4]);
    const bool paired = argc == 6 && std::string(argv[5]) == "paired";
    if ((paired ? (layer != 3 && layer != 18) : (layer != 0 && layer != 8)) || n < 1 || n > 128)
        throw std::runtime_error("invalid shape");
    const std::string name = argv[3], prefix = std::string(argv[1]) + "/layer" + argv[2];
    const bool q40 = argc == 6;
    const int inner = q40 && !paired ? std::stoi(argv[5]) : 512;
    if (q40 && ((name != "CPU" && name != "HTP0") || inner < 32 || inner > 512 || inner % 32))
        throw std::runtime_error("invalid Q4_0 expert shape or backend");
    if (name == "prepare") { prepare(prefix, layer); return 0; }
    ggml_backend_load_all_from_path(".");
    if ((name == "HTP0" || name == "HTP0-IQ") && !ggml_backend_load("./npu/libggml-hexagon.so"))
        throw std::runtime_error("Hexagon registration failed");
    const bool iq = name == "CPU-IQ" || name == "HTP0-IQ";
    const bool cpu = name == "CPU" || name == "CPU-IQ";
    auto backend = ggml_backend_init_by_name(cpu ? "CPU" : "HTP0", nullptr);
    if (!backend) throw std::runtime_error("backend unavailable: " + name);
    auto dev = ggml_backend_get_device(backend);
    if (cpu) {
        auto reg = ggml_backend_dev_backend_reg(dev);
        auto threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (!threads) throw std::runtime_error("cannot set CPU threads");
        threads(backend, 4);
    }
    auto weights = ggml_init({1 << 20, nullptr, true});
    auto ctx = ggml_init({1 << 20, nullptr, true});
    auto down_type = q40 ? GGML_TYPE_Q4_0 : layer == 0 ? GGML_TYPE_Q5_K : GGML_TYPE_Q4_K;
    const auto gate_type = q40 ? GGML_TYPE_Q4_0 : iq ? (layer == 0 ? GGML_TYPE_IQ2_S : GGML_TYPE_IQ3_XXS) : GGML_TYPE_Q3_K;
    if (iq) down_type = layer == 0 ? GGML_TYPE_IQ3_XXS : GGML_TYPE_IQ3_S;
    std::array<ggml_tensor *, 3> w = {ggml_new_tensor_2d(weights, gate_type, 2048, inner),
                                      ggml_new_tensor_2d(weights, gate_type, 2048, inner),
                                      ggml_new_tensor_2d(weights, down_type, inner, 2048)};
    if (paired) {
        auto wb = ggml_backend_alloc_ctx_tensors(weights, backend);
        GGML_ASSERT(wb);
        ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (int i = 0; i < 3; ++i) {
            auto blob = read_bytes(prefix + (layer == 3 ? ".expert158.q" : ".expert24.q") + std::to_string(i), ggml_nbytes(w[i]));
            ggml_backend_tensor_set(w[i], blob.data(), 0, blob.size());
        }
        ggml_backend_synchronize(backend);
        std::vector<float> inputs(n*2048), output(n*2048), fresh(2048);
        auto raw = read_bytes(prefix + ".f32", inputs.size()*sizeof(float));
        std::memcpy(inputs.data(), raw.data(), raw.size());
        {
            ExpertDispatch cached(backend, w, 1);
            cached.run(inputs.data(), fresh.data());
            for (int row=0; row<n; ++row) {
                auto *src = &inputs[row*2048], *dst = &output[row*2048];
                double times[2];
                for (int run=0; run<2; ++run) {
                    int reuse = (row+run)%2;
                    auto start = Clock::now();
                    if (reuse) cached.run(src, dst);
                    else {
                        ExpertDispatch transient(backend, w, 1);
                        transient.run(src, fresh.data());
                    }
                    times[reuse] = ms(start);
                }
                GGML_ASSERT(std::memcmp(dst, fresh.data(), 2048*sizeof(float)) == 0);
                std::printf("{\"row\":%d,\"fresh_ms\":%.6f,\"reuse_ms\":%.6f}\n", row, times[0], times[1]);
            }
        }
        save(prefix+"."+name+".paired", output.data(), output.size()*sizeof(float));
        ggml_backend_buffer_free(wb);
        ggml_free(ctx); ggml_free(weights); ggml_backend_free(backend);
        return 0;
    }
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, n);
    auto gate = ggml_mul_mat(ctx, w[0], x);
    auto up = ggml_mul_mat(ctx, w[1], x);
    auto act = ggml_swiglu_split(ctx, gate, up);
    auto out = ggml_mul_mat(ctx, w[2], act);
    auto graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, out);
    auto wb = ggml_backend_alloc_ctx_tensors(weights, backend);
    auto ab = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!wb || !ab) throw std::runtime_error("allocation failed");
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (auto *op : {gate, up, act, out})
        if (!ggml_backend_dev_supports_op(dev, op))
            throw std::runtime_error(std::string("unsupported operation ") + ggml_op_desc(op));
    auto input = read_bytes(prefix + ".input", ggml_nbytes(x));
    std::vector<float> output(2048 * n);
    std::array<std::vector<char>, 3> bytes;
    auto read = [&]() {
        for (int i = 0; i < 3; ++i) bytes[i] = read_bytes(prefix + (iq ? ".iq" : ".q") + std::to_string(i), ggml_nbytes(w[i]));
    };
    auto upload = [&]() {
        for (int i = 0; i < 3; ++i) {
            // set_tensor copies raw blocks. Reinitialize the idle slot so Hexagon will
            // tile them again after a previous dispatch tiled the same tensor in place.
            if (ggml_backend_buffer_init_tensor(wb, w[i]) != GGML_STATUS_SUCCESS)
                throw std::runtime_error("cannot reset expert slot");
            ggml_backend_tensor_set(w[i], bytes[i].data(), 0, bytes[i].size());
        }
        ggml_backend_synchronize(backend);
    };
    auto compute = [&](ggml_cgraph *g) {
        if (ggml_backend_graph_compute(backend, g) != GGML_STATUS_SUCCESS) throw std::runtime_error("graph failed");
        ggml_backend_synchronize(backend);
    };
    read(); upload();
    ggml_backend_tensor_set(x, input.data(), 0, input.size());
    compute(graph);
    for (int trial = 0; trial < 8; ++trial) {
        bool reload = trial % 2 != 0;
        auto start = Clock::now();
        double read_ms = 0, upload_ms = 0;
        if (reload) {
            read();
            read_ms = ms(start);
            auto t = Clock::now();
            upload();
            upload_ms = ms(t);
        }
        auto t = Clock::now();
        ggml_backend_tensor_set(x, input.data(), 0, input.size());
        compute(graph);
        ggml_backend_tensor_get(out, output.data(), 0, ggml_nbytes(out));
        double run_ms = ms(t), total_ms = ms(start);
        if (trial >= 6) {
            save(prefix + "." + name + "." + argv[4] + (reload ? ".reload" : ".hot"),
                 output.data(), ggml_nbytes(out));
        }
        std::printf("{\"layer\":%d,\"backend\":\"%s\",\"width\":%d,\"repeat\":%d,\"reload\":%s,"
                    "\"read_ms\":%.6f,\"upload_ms\":%.6f,\"roundtrip_ms\":%.6f,\"total_ms\":%.6f}\n",
                    layer, name.c_str(), n, trial, reload ? "true" : "false", read_ms, upload_ms, run_ms, total_ms);
    }
    // Measure individual operations separately so extra barriers never enter the whole-graph timer.
    for (auto *op : {gate, up, act, out}) {
        auto isolated = ggml_new_graph_custom(ctx, 32, false);
        ggml_graph_add_node(isolated, op);
        compute(isolated);
        auto t = Clock::now();
        for (int i=0; i<4; ++i) compute(isolated);
        std::printf("{\"layer\":%d,\"backend\":\"%s\",\"width\":%d,\"phase\":\"%s\",\"ms\":%.6f}\n",
                    layer,name.c_str(),n,op==gate?"gate":op==up?"up":op==act?"swiglu":"down",ms(t)/4);
    }
    ggml_backend_buffer_free(ab); ggml_backend_buffer_free(wb);
    ggml_free(ctx); ggml_free(weights); ggml_backend_free(backend);
    return 0;
} catch (const std::exception &e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
