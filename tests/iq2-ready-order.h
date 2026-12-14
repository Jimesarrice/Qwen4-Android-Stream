#pragma once
#include <stdint.h>

struct ggml_tensor;
typedef uint32_t (*q4_ready_query)(const struct ggml_tensor *, const uint8_t *, int, void *);
#ifdef __cplusplus
extern "C" {
#endif
void q4_set_ready_query(q4_ready_query query);
#ifdef __cplusplus
}
#endif
