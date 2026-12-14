#pragma once
#include "queue-wire.h"
#include "qstream.h"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdio>
#pragma weak dspqueue_create
#pragma weak dspqueue_export
#pragma weak dspqueue_read

// One outstanding layer per session. A successful response transfers output
// ownership back to ARM and permits the next slab update.
class BlockChannel {
    remote_handle64 handle;
    dspqueue_t queue{};
    uint32_t sequence = 0;
    unsigned long long service_us = 0;
    static constexpr uint32_t timeout = 5000000;
    static void check(int rc, const char *stage) {
        if (rc) throw std::runtime_error(std::string("DSP queue ") + stage + " rc=" + std::to_string(rc));
    }
  public:
    explicit BlockChannel(remote_handle64 h) : handle(h) {
        if (!dspqueue_create || !dspqueue_export || !dspqueue_write || !dspqueue_read || !dspqueue_close)
            throw std::runtime_error("DSP queue unavailable");
        check(dspqueue_create(3, 0, 16384, 4096, nullptr, nullptr, nullptr, &queue), "create");
        uint64_t id = 0;
        int rc = dspqueue_export(queue, &id);
        if (!rc) rc = qstream_attach_queue(h, id);
        if (rc) {
            dspqueue_close(queue);
            check(rc, "export/import");
        }
        fprintf(stderr, "dsp_queue ready=1 packet=%zu\n", sizeof(BlockRequest));
    }
    BlockChannel(const BlockChannel &) = delete;
    BlockChannel &operator=(const BlockChannel &) = delete;
    ~BlockChannel() {
        int dsp = qstream_detach_queue(handle);
        int host = dsp ? -1 : dspqueue_close(queue);
        fprintf(stderr, "dsp_queue sent=%u detach=%d close=%d\n", sequence, dsp, host);
        // A failed detach cannot prove the DSP has stopped accessing slabs.
        if (dsp) std::_Exit(1);
    }
    void report(const char *phase) const {
        fprintf(stderr, "%s channel calls=%u service_us=%llu\n", phase, sequence, service_us);
    }
    int submit(int slab, int bytes, int stride, const std::vector<int> &dirty,
               const std::vector<int> &routes, const float *prob, int input, int output) {
        if (dirty.size()>64 || routes.empty() || routes.size()>64 || routes.size()%TOP)
            throw std::invalid_argument("invalid block request");
        BlockRequest req{};
        req.seq = ++sequence;
        req.slab_fd = slab;
        req.bytes = bytes;
        req.stride = stride;
        req.dirty_count = dirty.size();
        req.edges = routes.size();
        std::copy(dirty.begin(),dirty.end(),req.dirty);
        std::copy(routes.begin(),routes.end(),req.route);
        std::copy_n(prob,req.edges,req.probability);
        const uint32_t size = req.edges / TOP * HIDDEN * sizeof(float);
        dspqueue_buffer buf[2]{};
        buf[0].fd = input;
        buf[0].size = buf[1].size = size;
        buf[0].flags = BLOCK_COHERENT;
        buf[1].fd = output;
        check(dspqueue_write(queue, 0, 2, buf, sizeof req, reinterpret_cast<uint8_t *>(&req), timeout), "write");
        BlockReply reply{};
        uint32_t flags, count, length;
        dspqueue_buffer result{};
        check(dspqueue_read(queue, &flags, 1, &count, &result, sizeof reply, &length,
                            reinterpret_cast<uint8_t *>(&reply), timeout), "read");
        if (length != sizeof reply || reply.seq != sequence) throw std::runtime_error("bad DSP reply");
        if (reply.status) return reply.status;
        if (count != 1 || result.fd != uint32_t(output) || result.offset || result.size != size)
            throw std::runtime_error("bad DSP output descriptor");
        service_us += reply.service_us;
        return 0;
    }
};
