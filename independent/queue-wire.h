#pragma once
#include <stdint.h>
#include <dspqueue.h>
#include "shape.h"

// Only fixed-width values cross the ARM64/Hexagon boundary. The two
// activation descriptors are separate from this inline control message.
typedef struct {
    uint32_t seq;
    int32_t slab_fd, bytes, stride, dirty_count, edges;
    int dirty[8*TOP], route[8*TOP];
    float probability[8*TOP];
} BlockRequest;
typedef struct {
    uint32_t seq;
    int32_t status;
    uint32_t service_us;
} BlockReply;
typedef char BlockWireSizeCheck[(sizeof(int)==4 && sizeof(BlockRequest)==792 && sizeof(BlockReply)==12) ? 1 : -1];
enum { BLOCK_COHERENT = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT };
#pragma weak dspqueue_close
#pragma weak dspqueue_write
