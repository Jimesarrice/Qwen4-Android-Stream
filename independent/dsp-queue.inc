/* Single-producer batch scheduler for the session's prefill kernels.
 * Logical callback partitions are unchanged. Each persistent lane executes
 * every nth callback, then publishes its own completion epoch. Idle lanes
 * spin for a bounded interval before sleeping on a QuRT futex.
 */
#include "worker_pool.h"
#include "qurt_thread.h"
#include "qurt_futex.h"
#include "qurt_hvx.h"
#include <assert.h>
#include <limits.h>

enum { QSTREAM_QUEUE_MAX = 8, QSTREAM_QUEUE_STACK = 64 * 1024 };
enum {
    QSTREAM_QUEUE_MOE = 1,
    QSTREAM_QUEUE_GDN = 2,
    QSTREAM_QUEUE_GQA = 4,
    QSTREAM_QUEUE_DENSE = 8,
    QSTREAM_QUEUE_VALID = 15,
};
typedef struct QstreamWorkQueue QstreamWorkQueue;
typedef struct {
    worker_synctoken_t fallback;
    QstreamWorkQueue *queue;
    int expected, submitted;
    unsigned epoch;
} QstreamToken;
typedef struct __attribute__((aligned(128))) {
    QstreamWorkQueue *queue;
    qurt_thread_t thread;
    void *stack;
    unsigned done;
    int lane;
} QstreamLane;
struct QstreamWorkQueue {
    unsigned epoch;
    int stopping, sleeping, lanes, spin;
    QstreamToken *batch;
    worker_pool_job_t jobs[QSTREAM_QUEUE_MAX];
    QstreamLane lane[QSTREAM_QUEUE_MAX];
    unsigned long long batches;
};
typedef struct {
    worker_pool_context_t fallback;
    QstreamWorkQueue *queue;
} QstreamPool;

extern worker_pool_context_t qstream_hmx_workers(remote_handle64 h);

static inline void qstream_pause(void) {
    asm volatile("pause(#32)" ::: "memory");
}

static void qstream_lane_main(void *opaque) {
    QstreamLane *lane = opaque;
    QstreamWorkQueue *q = lane->queue;
    unsigned seen = 0;
    for (;;) {
        unsigned next = seen;
        int spin = 0;
        while ((next = __atomic_load_n(&q->epoch, __ATOMIC_ACQUIRE)) == seen &&
               !__atomic_load_n(&q->stopping, __ATOMIC_ACQUIRE)) {
            if (++spin < q->spin) {
                qstream_pause();
            } else {
                qurt_hvx_unlock();
                __atomic_add_fetch(&q->sleeping, 1, __ATOMIC_SEQ_CST);
                if (__atomic_load_n(&q->epoch, __ATOMIC_SEQ_CST) == seen &&
                    !__atomic_load_n(&q->stopping, __ATOMIC_ACQUIRE))
                    qurt_futex_wait(&q->epoch, (int)seen);
                __atomic_sub_fetch(&q->sleeping, 1, __ATOMIC_SEQ_CST);
                spin = 0;
            }
        }
        if (__atomic_load_n(&q->stopping, __ATOMIC_ACQUIRE)) break;
        const int count = q->batch->expected;
        for (int i = lane->lane; i < count; i += q->lanes)
            q->jobs[i].fptr(q->jobs[i].dptr);
        seen = next;
        __atomic_store_n(&lane->done, seen, __ATOMIC_RELEASE);
    }
    qurt_hvx_unlock();
    qurt_thread_exit(0);
}

static void qstream_queue_drain(QstreamWorkQueue *q) {
    if (!q || !q->batch) return;
    const unsigned epoch = q->batch->epoch;
    assert(q->batch->submitted == q->batch->expected);
    for (int i = 0; i < q->lanes; ++i)
        while (__atomic_load_n(&q->lane[i].done, __ATOMIC_ACQUIRE) != epoch)
            qstream_pause();
    q->batch = NULL;
}

static void qstream_queue_destroy(QstreamWorkQueue *q) {
    if (!q) return;
    qstream_queue_drain(q);
    __atomic_store_n(&q->stopping, 1, __ATOMIC_RELEASE);
    __atomic_add_fetch(&q->epoch, 1, __ATOMIC_SEQ_CST);
    qurt_futex_wake(&q->epoch, INT_MAX);
    for (int i = 0; i < q->lanes; ++i) {
        int status = 0;
        qurt_thread_join(q->lane[i].thread, &status);
        free(q->lane[i].stack);
    }
    free(q);
}

static QstreamWorkQueue *qstream_queue_create(int lanes, int spin) {
    QstreamWorkQueue *q = memalign(128, sizeof(*q));
    if (!q) return NULL;
    memset(q, 0, sizeof(*q));
    q->spin = spin;
    const int priority = qurt_thread_get_priority(qurt_thread_get_id());
    for (int i = 0; i < lanes; ++i) {
        QstreamLane *lane = q->lane + i;
        lane->queue = q;
        lane->lane = i;
        lane->stack = memalign(128, QSTREAM_QUEUE_STACK);
        if (!lane->stack) { qstream_queue_destroy(q); return NULL; }
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_name(&attr, "qstream-prefill");
        qurt_thread_attr_set_stack_addr(&attr, lane->stack);
        qurt_thread_attr_set_stack_size(&attr, QSTREAM_QUEUE_STACK);
        qurt_thread_attr_set_priority(&attr, priority);
        if (qurt_thread_create(&lane->thread, &attr, qstream_lane_main, lane)) {
            free(lane->stack);
            qstream_queue_destroy(q);
            return NULL;
        }
        ++q->lanes;
    }
    return q;
}

int qstream_prefill_queue_config(remote_handle64 h, int workers, int spin) {
    if ((workers != 0 && workers != 4 && workers != 6 && workers != 8) || spin < 1 || spin > 65536)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem) return 22;
    qstream_queue_destroy(mem->schedule);
    mem->schedule = NULL;
    if (workers) {
        mem->schedule = qstream_queue_create(workers, spin);
        if (!mem->schedule) return 12;
    }
    return 0;
}

int qstream_prefill_queue_stats(remote_handle64 h, int64 *stats, int length) {
    if (length != 3) return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    QstreamWorkQueue *q = mem ? mem->schedule : NULL;
    stats[0] = q ? q->batches : 0;
    stats[1] = q ? q->lanes : 0;
    stats[2] = q ? __atomic_load_n(&q->sleeping, __ATOMIC_ACQUIRE) : 0;
    return 0;
}

static inline QstreamPool qstream_pool(remote_handle64 h) {
    HmxMemory *mem = qstream_hmx_memory(h);
    return (QstreamPool){qstream_hmx_workers(h), (mem->schedule_scope & QSTREAM_QUEUE_DENSE) ? mem->schedule : NULL};
}
static inline QstreamPool qstream_moe_pool(remote_handle64 h) {
    HmxMemory *mem = qstream_hmx_memory(h);
    return (QstreamPool){qstream_hmx_workers(h), (mem->schedule_scope & QSTREAM_QUEUE_MOE) ? mem->schedule : NULL};
}
static inline QstreamPool qstream_gdn_pool(remote_handle64 h) {
    HmxMemory *mem = qstream_hmx_memory(h);
    return (QstreamPool){qstream_hmx_workers(h), (mem->schedule_scope & QSTREAM_QUEUE_GDN) ? mem->schedule : NULL};
}
static inline QstreamPool qstream_gqa_pool(remote_handle64 h) {
    HmxMemory *mem = qstream_hmx_memory(h);
    return (QstreamPool){qstream_hmx_workers(h), (mem->schedule_scope & QSTREAM_QUEUE_GQA) ? mem->schedule : NULL};
}
int qstream_prefill_queue_scope(remote_handle64 h, int scope) {
    if (scope < 0 || (scope & ~QSTREAM_QUEUE_VALID)) return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem) return 22;
    qstream_queue_drain(mem->schedule);
    mem->schedule_scope = scope;
    return 0;
}

/* A session-persistent HMX consumer lets HVX preparation/softmax overlap a
 * queued HMX tile.  It sleeps (and releases the HMX reservation) between
 * bursts, so it does not spin or hold the accelerator outside an RPC. */
enum { QSTREAM_HMXQ_CAP = 8, QSTREAM_HMXQ_STACK = 64 * 1024 };
typedef void (*QstreamHmxFn)(void *);
typedef struct {
    QstreamHmxFn fn;
    void *arg;
} QstreamHmxJob;
typedef struct {
    HmxMemory *memory;
    qurt_thread_t thread;
    void *stack;
    QstreamHmxJob jobs[QSTREAM_HMXQ_CAP];
    compute_res_hmx_mutex_t mutex;
    unsigned write_seq, read_seq, complete_seq, wake_seq, sleeping, stopping;
    int locked, modern, error;
} QstreamHmxQueue;

static void qstream_hmxq_unlock(QstreamHmxQueue *q) {
    if (!q->locked) return;
    if (q->modern) {
        q->mutex.unlock(q->mutex.mutex);
        HAP_compute_res_hmx_unlock3(q->memory->id, HAP_COMPUTE_RES_HMX_NON_SHARED, &q->mutex);
    } else
        HAP_compute_res_hmx_unlock(q->memory->id);
    q->locked = 0;
}

static void qstream_hmxq_main(void *opaque) {
    QstreamHmxQueue *q = opaque;
    for (;;) {
        unsigned read = __atomic_load_n(&q->read_seq, __ATOMIC_ACQUIRE);
        unsigned write = __atomic_load_n(&q->write_seq, __ATOMIC_ACQUIRE);
        if (read == write) {
            qstream_hmxq_unlock(q);
            qurt_hvx_unlock();
            const unsigned seen = __atomic_load_n(&q->wake_seq, __ATOMIC_ACQUIRE);
            __atomic_store_n(&q->sleeping, 1, __ATOMIC_SEQ_CST);
            if (__atomic_load_n(&q->read_seq, __ATOMIC_ACQUIRE) ==
                    __atomic_load_n(&q->write_seq, __ATOMIC_ACQUIRE) &&
                !__atomic_load_n(&q->stopping, __ATOMIC_ACQUIRE) &&
                __atomic_load_n(&q->wake_seq, __ATOMIC_SEQ_CST) == seen)
                qurt_futex_wait(&q->wake_seq, (int)seen);
            __atomic_store_n(&q->sleeping, 0, __ATOMIC_RELEASE);
            if (__atomic_load_n(&q->stopping, __ATOMIC_ACQUIRE)) break;
            continue;
        }

        if (!q->locked && !q->error) {
            int rc = HAP_compute_res_hmx_lock(q->memory->id);
            q->modern = rc != 0;
            if (q->modern)
                rc = HAP_compute_res_hmx_lock3(q->memory->id, HAP_COMPUTE_RES_HMX_NON_SHARED,
                                               &q->mutex, 100000);
            if (rc) q->error = rc;
            else {
                if (q->modern) q->mutex.lock(q->mutex.mutex);
                q->locked = 1;
            }
        }

        QstreamHmxJob job = q->jobs[read & (QSTREAM_HMXQ_CAP - 1)];
        if (!q->error && job.fn) job.fn(job.arg);
        __atomic_store_n(&q->complete_seq, read + 1, __ATOMIC_RELEASE);
        __atomic_store_n(&q->read_seq, read + 1, __ATOMIC_RELEASE);
    }
    qstream_hmxq_unlock(q);
    qurt_hvx_unlock();
    qurt_thread_exit(0);
}

static void qstream_hmxq_destroy(HmxMemory *memory) {
    QstreamHmxQueue *q = memory ? (QstreamHmxQueue *)memory->hmx_async : NULL;
    if (!q) return;
    while (__atomic_load_n(&q->read_seq, __ATOMIC_ACQUIRE) !=
           __atomic_load_n(&q->write_seq, __ATOMIC_ACQUIRE)) qstream_pause();
    __atomic_store_n(&q->stopping, 1, __ATOMIC_RELEASE);
    __atomic_add_fetch(&q->wake_seq, 1, __ATOMIC_SEQ_CST);
    qurt_futex_wake(&q->wake_seq, INT_MAX);
    int status = 0;
    qurt_thread_join(q->thread, &status);
    free(q->stack);
    free(q);
    memory->hmx_async = NULL;
}

static int qstream_hmxq_ensure(HmxMemory *memory) {
    if (memory->hmx_async) return 0;
    if (!memory->id) return 22;
    QstreamHmxQueue *q = memalign(128, sizeof(*q));
    if (!q) return 12;
    memset(q, 0, sizeof(*q));
    q->memory = memory;
    q->stack = memalign(128, QSTREAM_HMXQ_STACK);
    if (!q->stack) { free(q); return 12; }
    qurt_thread_attr_t attr;
    qurt_thread_attr_init(&attr);
    qurt_thread_attr_set_name(&attr, "qstream-hmx");
    qurt_thread_attr_set_stack_addr(&attr, q->stack);
    qurt_thread_attr_set_stack_size(&attr, QSTREAM_HMXQ_STACK);
    qurt_thread_attr_set_priority(&attr, qurt_thread_get_priority(qurt_thread_get_id()));
    if (qurt_thread_create(&q->thread, &attr, qstream_hmxq_main, q)) {
        free(q->stack); free(q); return 12;
    }
    memory->hmx_async = q;
    return 0;
}

static int qstream_hmxq_submit(HmxMemory *memory, QstreamHmxFn fn, void *arg, unsigned *ticket) {
    QstreamHmxQueue *q = memory ? (QstreamHmxQueue *)memory->hmx_async : NULL;
    if (!q || !fn || !ticket) return 22;
    if (q->error) return q->error;
    unsigned write = __atomic_load_n(&q->write_seq, __ATOMIC_RELAXED);
    while ((unsigned)(write - __atomic_load_n(&q->read_seq, __ATOMIC_ACQUIRE)) >= QSTREAM_HMXQ_CAP) {
        qstream_pause();
        if (q->error) return q->error;
        write = __atomic_load_n(&q->write_seq, __ATOMIC_RELAXED);
    }
    q->jobs[write & (QSTREAM_HMXQ_CAP - 1)] = (QstreamHmxJob){fn, arg};
    *ticket = write + 1;
    __atomic_store_n(&q->write_seq, write + 1, __ATOMIC_RELEASE);
    __atomic_add_fetch(&q->wake_seq, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&q->sleeping, __ATOMIC_SEQ_CST)) qurt_futex_wake(&q->wake_seq, 1);
    return 0;
}

static int qstream_hmxq_wait(HmxMemory *memory, unsigned ticket) {
    QstreamHmxQueue *q = memory ? (QstreamHmxQueue *)memory->hmx_async : NULL;
    if (!q) return 22;
    while ((int32_t)(__atomic_load_n(&q->complete_seq, __ATOMIC_ACQUIRE) - ticket) < 0)
        qstream_pause();
    return q->error;
}
static int qstream_hmxq_drain(HmxMemory *memory) {
    QstreamHmxQueue *q = memory ? (QstreamHmxQueue *)memory->hmx_async : NULL;
    if (!q) return 0;
    const unsigned ticket = __atomic_load_n(&q->write_seq, __ATOMIC_ACQUIRE);
    if (ticket) {
        const int rc = qstream_hmxq_wait(memory, ticket);
        if (rc) return rc;
    }
    return q->error;
}
static inline void qstream_token_init(QstreamPool pool, QstreamToken *t, int n) {
    qstream_queue_drain(pool.queue);
    t->queue = pool.queue;
    t->expected = n;
    t->submitted = 0;
    if (!pool.queue) { worker_pool_synctoken_init(&t->fallback, n); return; }
    assert(n > 0 && n <= QSTREAM_QUEUE_MAX);
    t->epoch = __atomic_load_n(&pool.queue->epoch, __ATOMIC_RELAXED) + 1;
    pool.queue->batch = t;
}
static inline void qstream_token_done(QstreamToken *t) {
    if (!t->queue) worker_pool_synctoken_jobdone(&t->fallback);
}
static inline int qstream_submit(QstreamPool pool, worker_pool_job_t job) {
    if (!pool.queue) return worker_pool_submit(pool.fallback, job);
    QstreamWorkQueue *q = pool.queue;
    QstreamToken *t = q->batch;
    assert(t && t->submitted < t->expected);
    q->jobs[t->submitted++] = job;
    if (t->submitted == t->expected) {
        ++q->batches;
        __atomic_store_n(&q->epoch, t->epoch, __ATOMIC_SEQ_CST);
        if (__atomic_load_n(&q->sleeping, __ATOMIC_SEQ_CST))
            qurt_futex_wake(&q->epoch, INT_MAX);
    }
    return 0;
}
static inline void qstream_token_wait(QstreamToken *t) {
    if (!t->queue) worker_pool_synctoken_wait(&t->fallback);
    else qstream_queue_drain(t->queue);
}
int qstream_run_workers(remote_handle64 h, void (*fn)(void *), void *arg_array, size_t arg_stride, int count) {
    if (!fn || count < 1 || count > QSTREAM_QUEUE_MAX) return 0;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || !mem->schedule || !(mem->schedule_scope & QSTREAM_QUEUE_MOE)) return 0;
    QstreamPool pool = {qstream_hmx_workers(h), (QstreamWorkQueue *)mem->schedule};
    QstreamToken done;
    qstream_token_init(pool, &done, count);
    unsigned char *base = (unsigned char *)arg_array;
    for (int i = 0; i < count; ++i)
        qstream_submit(pool, (worker_pool_job_t){fn, base + (size_t)i * arg_stride});
    qstream_token_wait(&done);
    return 1;
}
