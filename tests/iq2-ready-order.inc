// Run on worker zero before the existing activation/metadata barrier.
// sequence[0] holds the count, followed by unique, valid expert IDs.
uint8_t sorted[8];
int count = 0;
for (int e = 0; e < n_as; ++e)
    if (matrix_row_counts[e]) sorted[count++] = (uint8_t)e;
uint32_t mask = 0;
if (q4_ready_order == 2)
    mask = q4_query(src0, sorted, count, g_expert_ready_hook_data);
sequence[0] = (uint8_t)count;
int written = 0;
for (int pass = 1; pass >= 0; --pass)
    for (int i = 0; i < count; ++i)
        if (((mask >> i) & 1u) == (unsigned)pass)
            sequence[1 + written++] = sorted[i];
static atomic_bool observed[2];
if (!atomic_load_explicit(&observed[0], memory_order_relaxed) &&
    !atomic_exchange_explicit(&observed[0], true, memory_order_relaxed))
    fprintf(stderr, "q4-ready: active mode=%d\n", q4_ready_order);
if (q4_ready_order == 2 && memcmp(sequence + 1, sorted, count) &&
    !atomic_load_explicit(&observed[1], memory_order_relaxed) &&
    !atomic_exchange_explicit(&observed[1], true, memory_order_relaxed))
    fprintf(stderr, "q4-ready: changed expert order\n");
