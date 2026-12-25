#include "platform-policy.h"
#include <cassert>
#include <cstdio>

int main() {
    const char *names[] = {"SM8550", "SM8650", "SM8750", "SM8850"};
    const int arches[] = {73, 75, 79, 81};
    const unsigned encoded[] = {0x73, 0x75, 0x79, 0x81};
    for (int i = 0; i < 4; ++i) {
        assert(qstream_arch_from_soc(names[i]) == arches[i]);
        assert(qstream_decode_arch(encoded[i]) == arches[i]);
        assert(qstream_supported_arch(arches[i]));
    }
    assert(qstream_arch_from_soc("Qualcomm SM8750-AB") == 79);
    assert(qstream_arch_from_soc("SM88500") == 0);
    assert(qstream_arch_from_soc("XSM8850") == 0);
    assert(qstream_arch_from_soc(nullptr) == 0);
    assert(!qstream_supported_arch(82));
    puts("PLATFORM_POLICY_PASS");
}
