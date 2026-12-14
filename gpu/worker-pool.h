#pragma once

#ifdef __cplusplus
extern "C" {
#endif
struct ggml_threadpool *q4_worker_pool_new(int threads, int wait_ms);
#ifdef __cplusplus
}
#endif
