#include "expert-layout.hpp"
#include <cerrno>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

// Create a separate device-side weight pack. The format marker is published
// only after every shard has been flushed and closed.
int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: qstream-pack source-shard-directory new-output-directory\n");
        return 2;
    }
    try {
        const std::string src = argv[1], out = argv[2];
        if (mkdir(out.c_str(), 0755))
            throw std::runtime_error("cannot create a new output directory: " + std::string(strerror(errno)));
        std::vector<uint8_t> input(EXPERT_BYTES), panel(PANEL_EXPERT);
        for (int layer = 0; layer < 40; ++layer) {
            char stem[40];
            snprintf(stem, sizeof(stem), "/layer_%03d", layer);
            std::ifstream in(src + stem + ".bin", std::ios::binary);
            std::ofstream packed(out + stem + ".qsp", std::ios::binary);
            if (!in || !packed)
                throw std::runtime_error("cannot open shard " + std::to_string(layer));
            for (int e = 0; e < EXPERTS; ++e) {
                if (!in.read(reinterpret_cast<char *>(input.data()), EXPERT_BYTES))
                    throw std::runtime_error("truncated source shard");
                repack_expert_panels(input.data(), panel.data());
                if (!packed.write(reinterpret_cast<char *>(panel.data()), PANEL_EXPERT))
                    throw std::runtime_error("error writing panel shard");
            }
            if (in.peek() != EOF || in.bad())
                throw std::runtime_error("unexpected end of source shard");
            packed.close();
            if (!packed)
                throw std::runtime_error("error closing panel shard");
            fprintf(stderr, "packed %d/40\n", layer + 1);
        }
        std::ofstream marker(out + "/layout.txt");
        marker << "qstream-q2-panels-v1 " << PANEL_EXPERT << " 40 256\n";
        marker.close();
        if (!marker)
            throw std::runtime_error("error writing format marker");
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
