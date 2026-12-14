#pragma once
#include "qstream.h"
typedef struct {
    unsigned id;
    unsigned char *base;
    int columns;
} HmxMemory;
HmxMemory *qstream_hmx_memory(remote_handle64 handle);
void qstream_release_hmx(HmxMemory *memory);
