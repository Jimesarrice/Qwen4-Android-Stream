#include "bmoe/expert_layout.h"
#include <cstdio>
#include <vector>

int main() {
    using namespace bmoe;
    std::vector<TensorExtent> tensors;
    for (int layer = 0; layer <= 40; ++layer) {
        auto prefix = "blk." + std::to_string(layer) + ".";
        tensors.push_back({prefix+"ffn_down_exps.weight",256});
        if (layer < 8) tensors.push_back({prefix+"ffn_gate_up_exps.weight",256});
        else {
            tensors.push_back({prefix+"ffn_gate_exps.weight",256});
            tensors.push_back({prefix+"ffn_up_exps.weight",256});
        }
    }
    auto layout = discover_expert_layout(tensors,256);
    if (!layout.ok || layout.n_slots != 3) return 1;
    int il = -1;
    if (layout.slot_of("blk.7.ffn_gate_up_exps.weight",il)!=1 || il!=7 ||
        layout.slot_of("blk.8.ffn_gate_up_exps.weight",il)!=-1 ||
        layout.slot_of("blk.7.ffn_up_exps.weight",il)!=-1 ||
        layout.slot_of("blk.8.ffn_up_exps.weight",il)!=2 || il!=8) return 1;
    tensors.pop_back();
    if (discover_expert_layout(tensors,256).ok) return 1;
    std::puts("Eight paired layers (0..7), 33 split layers, slot lookup and missing final projection: passed");
}
