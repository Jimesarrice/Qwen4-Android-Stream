// Diagnostic only. Accumulate one coordinator's intervals across CPU subgraphs.
// The layer-zero gate bounds complete decode passes, including time outside CPU nodes.
static bool q4_clock_enabled;
__attribute__((constructor)) static void q4_clock_init(void) {
    q4_clock_enabled = getenv("Q4_NODE_CLOCK") != NULL;
}
static _Thread_local struct {
    int gates;
    int64_t start, us[GGML_OP_COUNT], expert_us[GGML_TYPE_COUNT], ple_us;
    unsigned count[GGML_OP_COUNT], experts[GGML_TYPE_COUNT], ple_count;
    struct {
        char name[GGML_MAX_NAME];
        enum ggml_type type;
        unsigned count;
        int64_t us;
    } named[128];
    unsigned named_count;
} q4_clock;

static int64_t q4_clock_begin(const struct ggml_tensor *node) {
    if (q4_clock.gates >= 41) return 0;
    if (node->op == GGML_OP_MUL_MAT_ID && node->src[2]->ne[1] == 1 &&
            strcmp(node->src[0]->name, "blk.0.ffn_gate_exps.weight") == 0) {
        ++q4_clock.gates;
        if (q4_clock.gates == 33) q4_clock.start = ggml_time_us();
        if (q4_clock.gates == 41) {
            fprintf(stderr, "q4-clock: passes=8 wall_us=%" PRId64 "\n", ggml_time_us() - q4_clock.start);
            for (int i = 0; i < GGML_OP_COUNT; ++i) if (q4_clock.count[i])
                fprintf(stderr, "q4-clock: op=%s count=%u us=%" PRId64 "\n", ggml_op_name(i), q4_clock.count[i], q4_clock.us[i]);
            for (int i = 0; i < GGML_TYPE_COUNT; ++i) if (q4_clock.experts[i])
                fprintf(stderr, "q4-clock: expert=%s count=%u us=%" PRId64 "\n", ggml_type_name(i), q4_clock.experts[i], q4_clock.expert_us[i]);
            fprintf(stderr, "q4-clock: ple_count=%u us=%" PRId64 "\n", q4_clock.ple_count, q4_clock.ple_us);
            for (unsigned i = 0; i < q4_clock.named_count; ++i)
                fprintf(stderr, "q4-clock: name=%s type=%s count=%u us=%" PRId64 "\n",
                        q4_clock.named[i].name, ggml_type_name(q4_clock.named[i].type),
                        q4_clock.named[i].count,
                        q4_clock.named[i].us);
            return 0;
        }
    }
    return q4_clock.gates >= 33 ? ggml_time_us() : 0;
}
static void q4_clock_end(const struct ggml_tensor *node, int64_t start) {
    int64_t dt = ggml_time_us() - start;
    ++q4_clock.count[node->op];
    q4_clock.us[node->op] += dt;
    if (node->op == GGML_OP_MUL_MAT_ID) {
        ++q4_clock.experts[node->src[0]->type];
        q4_clock.expert_us[node->src[0]->type] += dt;
    }
    if (node->op == GGML_OP_MUL_MAT) {
        const struct ggml_tensor *weight = node->src[0];
        const char *name = weight->name;
        if (strncmp(name, "blk.", 4) == 0) {
            const char *suffix = strchr(name + 4, '.');
            if (suffix) name = suffix + 1;
        }
        if (!*name) name = "(unnamed)";
        unsigned slot = 0;
        for (; slot < q4_clock.named_count; ++slot)
            if (q4_clock.named[slot].type == weight->type && strcmp(q4_clock.named[slot].name, name) == 0) break;
        if (slot == q4_clock.named_count && slot < sizeof(q4_clock.named)/sizeof(q4_clock.named[0])) {
            q4_clock.named[slot].type = weight->type;
            strncpy(q4_clock.named[slot].name, name, GGML_MAX_NAME - 1);
            q4_clock.named[slot].name[GGML_MAX_NAME - 1] = 0;
            ++q4_clock.named_count;
        }
        if (slot < q4_clock.named_count) {
            ++q4_clock.named[slot].count;
            q4_clock.named[slot].us += dt;
        }
    }
    if (strcmp(node->name, "qwen4.ple_gpu_key_value") == 0) {
        ++q4_clock.ple_count;
        q4_clock.ple_us += dt;
    }
}
