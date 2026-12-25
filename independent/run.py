"""Run a question through the independent Android binary and stream decoded text."""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from tokenizers import Tokenizer
from qwen4_codec import load_qwen4_codec

ROOT=Path(__file__).resolve().parent
DEFAULT_MODEL=ROOT.parent/"models/mobi-qwen4-q2k/models/qwen4-les-hexagon.gguf"
DEFAULT_TOKENIZER=ROOT.parent/"models/upstream/Qwen4-35B-A3B-meta/tiktoken.model"
DEVICE="/data/local/tmp/qstream-run"

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass

def encode_question(tokenizer,question):
    text=("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
          "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
          f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think></think>")
    if hasattr(tokenizer, "encode_ids"):
        return tokenizer.encode_ids(text, allow_special=True)
    return tokenizer.encode(text,add_special_tokens=False).ids

def command_line():
    p=argparse.ArgumentParser()
    p.add_argument("question",nargs="?")
    p.add_argument("--prompt-ids",type=Path,help="read an exact input sequence of whitespace-separated token IDs")
    p.add_argument("--tiled-gqa",action="store_true",help="use experimental online-softmax grouped SIMD attention")
    p.add_argument("--exact-gqa",action="store_true",help="use grouped SIMD attention preserving reference reduction order")
    p.add_argument("--q8-kv",action="store_true",help="store attention K/V cache as per-head symmetric Q8")
    p.add_argument("--q8-group",action="store_true",help="experimental: share each Q8 KV scan across four query heads during multi-row prefill; decode keeps pair parallelism")
    p.add_argument("--q8-two-queries",action="store_true",help="share Q8 KV loads across adjacent prefill queries and four heads")
    p.add_argument("--q8-i8mm",action="store_true",help="experimental: scan all eight Q8 heads per KV head with I8MM during multi-row prefill")
    p.add_argument("--q8-vtile",action="store_true",help="share expanded Q8 values across four queries during I8MM prefill up to 32768 tokens")
    p.add_argument("--q8-fast-exp",action="store_true",help="use a vectorized polynomial exponential in Q8 attention softmax")
    p.add_argument("--q8-prefetch",type=int,choices=(4,8,16),help="experimental: prefetch grouped Q8 KV streams by this many tokens")
    p.add_argument("--qsa",action="store_true",help="enable exact Qwen4 Lightning QSA sparse block indexer (top-2048 tokens) for GQA")
    p.add_argument("--lookahead-eval",action="store_true",help="measure next-layer router recall; does not prefetch or change outputs")
    p.add_argument("--lookahead-prefetch",action="store_true",help="experimentally prefetch decode-only next-layer experts into mapped cache slots")
    p.add_argument("--lookahead-multirow",action="store_true",help="opt in to rank-interleaved lookahead across draft-verification batches of up to 8 rows")
    p.add_argument("--lookahead-auto",action="store_true",help="choose lookahead K and multirow policy from the selected expert-cache capacity")
    p.add_argument("--lookahead-k",type=int,choices=range(1,33),default=None,help="number of top predicted experts to prefetch (default 8)")
    p.add_argument("--prefill-chunk",type=int,choices=(8,16,32,64,128),default=8,help="logical prompt batch, with eight-row projection and expert tiles")
    p.add_argument("--dense-chunk",type=int,choices=(256,512,1024),help="larger prompt batch, with expert scheduling kept at 128 rows")
    p.add_argument("--prefill-stream",action="store_true",help="read one queue per layer when all required slots fit")
    p.add_argument("--next-chunk",action="store_true",help="prepare the next prompt's token and PLE embeddings on a worker")
    p.add_argument("--prefill-hot",type=int,choices=(0,8,16,32,48,64,80),help="predict the next layer on the first prompt chunk, 0 measures only")
    p.add_argument("--prefill-head-ahead",action="store_true",help="pack the shared Q4 vocabulary during first-chunk DSP work")
    p.add_argument("--prefill-ahead",action="store_true",help="read the next tile's exact routes during the current DSP call")
    p.add_argument("--fd-reuse", action="store_true", help="keep one DSP slab mapped across the two overlap phases")
    p.add_argument("--fd-overlap", choices=("decode", "all"), help="compute pinned hits during direct reads on synchronous fd-block")
    p.add_argument("--hit-overlap",action="store_true",help="during multi-row prefill, overlap mapped expert-cache hit compute with staging reads for misses (experimental)")
    p.add_argument("--validate-hit-overlap",action="store_true",help="compare the first overlapped block with the full mapped-block result (diagnostic)")
    p.add_argument("--window",type=int,help="reserve and enforce this many KV positions with --long-context")
    p.add_argument("--long-context",action="store_true",help="enable the experimental long-context test path")
    p.add_argument("--adb",default=shutil.which("adb") or "D:/Program Files/Android/Sdk/platform-tools/adb.exe")
    p.add_argument("--serial",default=os.environ.get("ANDROID_SERIAL"))
    p.add_argument("--root",default="/data/local/tmp/mobiq4/qwen4",help="device model directory")
    p.add_argument("--build-dir",type=Path,default=ROOT/"build")
    p.add_argument("--model",type=Path,default=DEFAULT_MODEL)
    p.add_argument("--tokenizer",type=Path,default=DEFAULT_TOKENIZER)
    p.add_argument("--draft-steps",type=int,choices=range(1,8),default=5)
    p.add_argument("--moe-decode-topk",type=int,choices=range(1,9),default=8,
                   help="experimental lossy MoE decode pruning; fewer experts trade output quality for speed")
    p.add_argument("--adapt-draft",action="store_true",help="adapt verifier depth to acceptance, using --draft-steps as ceiling")
    p.add_argument("--draft-low-floor",action="store_true",help="experimental v81 long-input adaptive draft minimum of 1; requires --draft and --adapt-draft")
    p.add_argument("--qsa-serial-select",action="store_true",help="use single-row QSA selection for verification")
    p.add_argument("--qsa-parallel-select",action="store_true",help="parallelize QSA verification over disjoint 256-block slices")
    p.add_argument("--qsa-pair-verify",action="store_true",help="use the two-head decode kernel during sparse verification")
    p.add_argument("--check-decode-head",type=int,default=0,choices=range(257),help="opt-in CPU/DSP argmax comparison on the same real target features")
    p.add_argument("--trace-rows",type=int,default=0,choices=range(33),help="diagnostic hashes for the first N decode positions")
    p.add_argument("--verify-scalar-silu",action="store_true",help="match the single-row DSP SiLU during batched verification")
    p.add_argument("--skip-resident-predictor",action="store_true",help="skip lookahead on completely populated expert layers")
    p.add_argument("--moe-dma-stage",action="store_true",help="defer staged cache invalidation until HVX reads weights")
    p.add_argument("--threads",type=int,choices=range(1,17),default=6)
    p.add_argument("--parallel-pack",action="store_true",help="quantize and transpose candidate blocks by column")
    p.add_argument("--layer-pack",action="store_true",help="use a single activation packing team per prefill layer input")
    p.add_argument("--route-tiles", action="store_true", help="use paired FP32 router rows for widths 4, 6 and 8")
    p.add_argument("--direct-pairs", action="store_true", help="quantize candidate activations directly into the i8mm layout")
    p.add_argument("--q2-tiles",action="store_true",help="decode groups of four Q2_K scales together")
    p.add_argument("--packed-i8mm",action="store_true",help="interleave cached Q4 panels for vocabulary and draft on i8mm CPUs")
    p.add_argument("--q4-i8mm",action="store_true",help="use ARM i8mm paired rows for large Q4 candidate projections")
    p.add_argument("--projection-weight",type=int,default=100,help="first two pinned threads relative to 100 on the other four (100..175)")
    p.add_argument("--compute-cpus",help="comma-separated CPU IDs in OpenMP thread order, main thread first")
    p.add_argument("--process-cpus",help="limit the entire Android process including helper threads to these CPU IDs")
    p.add_argument("--omp-no-yield",action="store_true",help="request busy polling without scheduler yields in LLVM OpenMP (experimental)")
    p.add_argument("--omp-block-ms",type=int,help="OpenMP worker spin time in milliseconds after a parallel region")
    p.add_argument("--prefill-pacer",action="store_true",help="experimental layer-boundary thermal pacing on SM8850")
    p.add_argument("--decode-pacer",action="store_true",help="continue SM8850 thermal pacing through decode")
    p.add_argument("--trace-draft",action="store_true",help="record draft IDs and round boundaries without enabling phase timers")
    p.add_argument("--trace-decode-rounds",action="store_true",help="record per-round draft, target verification, acceptance, commit and total timings")
    p.add_argument("--profile",action="store_true",help="print cumulative timings for target phases")
    p.add_argument("--detached",action="store_true",help="run remotely detached so temporary ADB disconnects do not terminate long benchmarks")
    p.add_argument("--new",type=int,default=128)
    p.add_argument("--advise-missing",action="store_true",help="advise contiguous runs of confirmed expert misses before demand reads")
    p.add_argument("--reader-pool",action="store_true",help="use 2..8 persistent demand readers for expert blocks")
    p.add_argument("--readers",type=int,choices=range(1,9),default=1,help="maximum concurrent expert cache fills")
    p.add_argument("--slots",type=int,help="fixed slots (default 48), or upper bound for --auto-memory (default 208)")
    p.add_argument("--rpc-qos", choices=("off","pm","adaptive","poll"), default="off")
    p.add_argument("--rpc-poll-us", type=int, help="sync RPC polling budget, 1..10000 us (default 1500)")
    p.add_argument("--dsp-power", choices=("awake", "burst"), help="request a session-only DSP power profile")
    p.add_argument("--dsp-queue", action="store_true", help="send fd-block requests via a persistent DSP queue")
    p.add_argument("--rpc-shared-io", action="store_true", help="reuse statically mapped RPC activations on fd-block")
    p.add_argument("--delayed-fd",action="store_true",help="map each FD on the DSP only while running that layer")
    p.add_argument("--backend",choices=["compact","slab","block","mapped-block","fd-block"],default="slab")
    p.add_argument("--group-queue",action="store_true",help="have DSP workers drain a shared expert queue")
    p.add_argument("--group16",action="store_true",help="reuse each expert DMA stripe for up to 16 routed rows")
    p.add_argument("--quant-team",action="store_true",help="parallel DSP input quantization on expert batches of 32+ rows")
    p.add_argument("--hmx",action="store_true",help="experimental batched QKV matrix engine")
    p.add_argument("--hmx-q4",action="store_true",help="experimental compressed HMX QKV + gate projection for full 32-row prefill tiles")
    p.add_argument("--hmx-q4-overlap",action="store_true",help="run GDN alpha/beta on CPU during HMX Q4 RPC")
    p.add_argument("--prefill-workers",type=int,choices=(0,4,6,8),default=0,help="experimental persistent DSP batch workers, 0 uses Qualcomm worker pool; defaults to MoE-only scope")
    p.add_argument("--prefill-spin",type=int,default=4096,help="bounded DSP worker polling iterations before futex sleep")
    p.add_argument("--prefill-moe-queue",action="store_true",help="restrict persistent workers to MoE prefill, keeping other kernels on the default pool")
    p.add_argument("--prefill-queue-mask",type=int,choices=range(16),help="experimental queue scope mask: MoE=1, GDN=2, GQA=4, dense=8")
    p.add_argument("--gqa-query-rows",type=int,choices=(16,32,64),default=64,help="QSA prefill query grouping, preserves every per-query selected KV token")
    p.add_argument("--hmx-dense",action="store_true",help="offload dense Q4/Q2/F16 projections and 4-stream HC mix to Hexagon v81 HMX")
    p.add_argument("--hmx-dense-min",type=int,default=32,help="minimum batch rows for dense HMX offload (default 32)")
    p.add_argument("--hvx-narrow",action="store_true",help="experimental 1..8 row HVX Q4 projections using pre-mapped HMX arenas")
    p.add_argument("--hmx-dense-overlap",action="store_true",help="overlap CPU GDN alpha/beta with HMX GDN QKV+gate")
    p.add_argument("--check-hmx-dense",action="store_true",help="run HmxDense accuracy and latency self-check")
    p.add_argument("--moe-prefill",action="store_true",help="enable unified 1024-row pipelined HMX+HVX MoE prefill with ping-pong staging")
    p.add_argument("--moe-cold-ahead",action="store_true",help="preload the next layer into existing slots during the first DSP-state chunk")
    p.add_argument("--moe-cold-rebalance",action="store_true",help="promote hot experts on the second chunk using the previous chunk's routing frequencies")
    p.add_argument("--moe-cold-copy",action="store_true",help="copy hot experts from staging after the cold RPC instead of rereading them")
    p.add_argument("--moe-hmx-min",type=int,default=1,help="minimum rows per expert for HMX offload in --moe-prefill (default 1)")
    p.add_argument("--check-moe-prefill",action="store_true",help="verify --moe-prefill kernel accuracy at rows={128,1024} and exit")
    p.add_argument("--check-gdn-prefill",action="store_true",help="verify fused HMX chunked GDN prefill accuracy and exit")
    p.add_argument("--no-gdn-prefill",action="store_true",help="disable fused HMX chunked GDN prefill")
    p.add_argument("--check-gqa-prefill",action="store_true",help="verify fused HMX QSA Flash Attention prefill accuracy and exit")
    p.add_argument("--no-gqa-prefill",action="store_true",help="disable fused HMX QSA Flash Attention prefill")
    p.add_argument("--no-dsp-qsa",action="store_true",help="disable full-DSP GQA+QSA prefill pipeline")
    p.add_argument("--no-resident-gdn-state",action="store_true",help="disable resident DSP GDN state arena")
    p.add_argument("--no-dsp-ple",action="store_true",help="disable DSP blk.1 PLE offload")
    p.add_argument("--entropy-slots",action="store_true",help="enable per-layer entropy-aware non-uniform expert cache allocation")
    p.add_argument("--entropy-avg",type=int,default=None,help="cap average slots per layer under --entropy-slots")
    p.add_argument("--entropy-min-layer",type=int,default=None,help="minimum per-layer slots under --entropy-slots (default 128)")
    p.add_argument("--entropy-headroom-mib",type=int,default=None,help="OS headroom MiB for --entropy-slots auto budget")
    p.add_argument("--no-shexp-fusion",action="store_true",help="disable shared expert fusion in --moe-prefill")
    p.add_argument("--scalar-state",action="store_true",help="keep scalar GDN reductions")
    p.add_argument("--fast-activations",action="store_true",help="use interpolated SiLU on the DSP")
    p.add_argument("--packed-experts",help="device directory produced by qstream-pack")
    p.add_argument("--vector-weights",action="store_true",help="align compact Q2_K weights for HVX on cache admission")
    p.add_argument("--batch-draft-attn",action="store_true",help="batch draft K/V, attention heads and output projection")
    p.add_argument("--pack-draft",action="store_true",help="cache four-row Q4 panels for draft proposal matrices")
    p.add_argument("--batch-draft-head",action="store_true",help="share the target vocabulary panels with the draft")
    p.add_argument("--dflash-htp",action="store_true",help="run 5-layer DFlash2 draft model whole-graph on Hexagon HTP DSP")
    p.add_argument("--dflash-dsp-head",action="store_true",help="offload shared LM Head (Draft Top-16 + Target Argmax) to Hexagon HTP DSP")
    p.add_argument("--check-dflash-htp",action="store_true",help="verify Whole-Graph DSP DFlash2 accuracy and latency and exit")
    p.add_argument("--gdn-decode-htp",action="store_true",help="Phase 8C-3: run fused 30-layer GDN target decode + rollback on Hexagon HTP DSP")
    p.add_argument("--decode-dense-q4",action="store_true",help="Phase 8C-3: prepack Q4 dense projections into FourRowQ4 i8mm after prefill arenas are freed")
    p.add_argument("--decode-hc-q2",action="store_true",help="Phase 8C-4: prepack Q2_K Hyper-Connections into FourRowQ2 i8mm SMMLA after prefill arenas are freed")
    p.add_argument("--block-gdn",action="store_true",help="process all candidate updates while each GDN row is hot")
    p.add_argument("--journal-conv",action="store_true",help="undo only overwritten speculative convolution slots")
    p.add_argument("--four-gdn",action="store_true",help="interleave four NEON recurrent state rows")
    p.add_argument("--bulk-gdn",action="store_true",help="experimentally use candidate-major GDN traversal with contiguous rollback snapshots")
    p.add_argument("--fused-hc",action="store_true",help="fuse Q2 HC projections and gates for 2..8 rows")
    p.add_argument("--q4-hc",action="store_true",help="share Q4 HC down/inject packing and use I8MM for 2..8 verification rows")
    p.add_argument("--hc-prefill",action="store_true",help="fuse four-stream Q2 HC by eight-row tiles for full prompt batches >=128")
    p.add_argument("--parallel-hc",action="store_true",help="parallelize stream normalization and HC gates across independent output tiles")
    p.add_argument("--parallel-conv",action="store_true",help="parallelize GDN convolution across 128-channel tiles; requires --block-gdn")
    p.add_argument("--block-hc",action="store_true",help="project Q2_K hyperconnections across four candidate lanes")
    p.add_argument("--block-ple",action="store_true",help="batch PLE key and value projections for short target blocks")
    p.add_argument("--random-ple",action="store_true",help="disable speculative file read-ahead for hashed PLE embeddings")
    p.add_argument("--advise-ple", action="store_true", help="request just the hashed table pages before layer 0")
    ple_reads = p.add_mutually_exclusive_group()
    ple_reads.add_argument("--overlap-ple", action="store_true", help="gather PLE embeddings while layer 0 runs")
    ple_reads.add_argument("--parallel-ple",action="store_true",help="read independent candidate embeddings concurrently")
    p.add_argument("--direct-experts",action="store_true",help="probe O_DIRECT and stage aligned packed expert reads per worker")
    p.add_argument("--random-experts",action="store_true",help="request read-ahead only for the explicit expert reads")
    p.add_argument("--block-projections",action="store_true",help="reuse short candidate blocks for GQA, GDN out and shared experts")
    p.add_argument("--panel-pairdot",action="store_true",help="combine adjacent Q2 groups in HVX signed halfword dot products")
    p.add_argument("--panel-triples",action="store_true",help="process residual groups of three experts' inputs in one panel scan")
    p.add_argument("--parallel-merge",action="store_true",help="merge independent candidate rows in parallel with scalar rank order")
    p.add_argument("--block-q4",action="store_true",help="share candidate-lane activations for GDN QKV and gate")
    p.add_argument("--dsp-dense",action="store_true",help="run GDN QKV and gate projections on Hexagon HVX")
    p.add_argument("--dense-q4",action="store_true",help="pack dense attention projections in SDOT order")
    p.add_argument("--batch-head",action="store_true",help="share one Q4 vocabulary scan across verified positions")
    p.add_argument("--cpu-panels",action="store_true",help="use four-row Q2_K panels on the CPU")
    p.add_argument("--temperature",type=float,default=0.,help="experimental target sampling, zero preserves greedy decoding")
    p.add_argument("--top-k",type=int,default=20)
    p.add_argument("--top-p",type=float,default=.95)
    p.add_argument("--sample-seed",type=int,default=42)
    p.add_argument("--repeat-penalty",type=float,default=1.,help="experimental sign-aware target repetition penalty, disabled by default")
    p.add_argument("--repeat-last-n",type=int,default=64,help="request-local repetition window")
    p.add_argument("--trace-logits-rows",type=int,choices=range(1,257),help="diagnostic target vocabulary top-32 trace")
    p.add_argument("--logits-out",type=Path,help="save first traced target logit vector")
    p.add_argument("--teacher-ids",type=Path,help="diagnostic target-only replay of up to 256 generated token IDs")
    p.add_argument("--teacher-batch",type=int,choices=range(1,9),default=1)
    p.add_argument("--teacher-used",type=int,choices=range(1,9),help="committed prefix per replay batch")
    p.add_argument("--tokens-out",type=Path,help="save raw generated token IDs for a benchmark")
    p.add_argument("--gpu-head",action="store_true")
    p.add_argument("--gpu-dense",action="store_true",help="experimental: route eligible Q4_0 projections through Adreno OpenCL")
    p.add_argument("--gpu-gqa",action="store_true",help="split Q8 prefill heads across Adreno and NEON")
    p.add_argument("--gpu-experts",action="store_true",help="schedule a resident hot expert per chunk on Adreno")
    p.add_argument("--gpu-check",action="store_true",help="sample reference computations for GPU paths")
    p.add_argument("--panel-stream",action="store_true",help="extend --panel-dma across projections and experts")
    p.add_argument("--panel-dma",action="store_true",help="double-buffer expert panels in DSP VTCM")
    p.add_argument("--draft",type=Path,help="local m2v10, m2v13, or m2v14 GGUF for reading its index")
    p.add_argument("--device-draft",help="matching file on the device")
    p.add_argument("--reuse-q4", action="store_true", help="share i8mm row partitions across prefill tiles")
    p.add_argument("--reuse-q2", action="store_true", help="share Q2 row partitions across prefill tiles")
    p.add_argument("--prefill-first",action="store_true",help="increase priority of experts predicted in the first eight rows")
    p.add_argument("--adaptive-wait",action="store_true",help="poll only for 40 verification layers after a join delayed by more than 1 ms")
    p.add_argument("--verify-spin-us",type=int,default=0,help="poll for expert completion during draft verification for at most 0..5000 us")
    p.add_argument("--tiled-prediction",action="store_true",help="use the tiled FP32 router for prefill lookahead")
    p.add_argument("--prefill-fd-reuse",action="store_true",help="keep the DSP slab mapped within each prefill layer")
    p.add_argument("--expert-rows",type=int,choices=(8,16,32,64,128),default=8,
                   help="maximum aggregation window on streamed layers")
    p.add_argument("--adaptive-rolling",action="store_true",help="widen rolling RPCs when every adjacent pair fits the expert cache")
    p.add_argument("--resident-wide",action="store_true",help="use 128 rows for resident expert windows and 64 rows during demand reads")
    p.add_argument("--hmx-q2-min",type=int,choices=(32,48,64,80,96,112,128),help="experimental v81 hot expert threshold for 128-row windows")
    p.add_argument("--route-hist",action="store_true",help="profile Host route bins and fused MoE active/resident masks")
    p.add_argument("--sparse-stage",action="store_true",help="experiment: defer unseen nonresident panels and refill exact route misses")
    p.add_argument("--expert-read-ahead",type=int,choices=(1,2,4,8),default=1,help="direct expert contiguous panel read-ahead")
    p.add_argument("--pair-scalar",action="store_true",help="interleave Q2 factors directly and multiply paired minima with scalar sums on HVX")
    p.add_argument("--vector-silu",action="store_true",help="experimental v81 approximate HVX SiLU for multirow packed expert RPCs, including rolling fallback")
    p.add_argument("--auto-memory",action="store_true",help="choose a delayed-FD expert cache from Android MemAvailable and Q8-KV budget")
    p.add_argument("--serial-pair",action="store_true",help="run two separate 8-row groups in a single 16-row RPC")
    p.add_argument("--ready-first",action="store_true",help="prioritize resident experts in the first streamed prefill RPC")
    p.add_argument("--ready-all",action="store_true",help="extend --ready-first priority to all streamed prefill RPCs")
    p.add_argument("--prefill-rpc-ahead",action="store_true",help="start predicted reads during remaining DSP tiles")
    p.add_argument("--prefill-map-ahead",action="store_true",help="map the next expert slab during current layer execution")
    args=p.parse_args()
    if args.slots is None:
        args.slots=208 if args.auto_memory else 48
    if args.decode_pacer and not args.prefill_pacer:
        p.error("--decode-pacer requires --prefill-pacer")
    if args.gpu_gqa and (not args.q8_group or args.q8_fast_exp or args.q8_prefetch or args.draft or args.prefill_chunk>128):
        p.error('--gpu-gqa requires target-only standard --q8-group')
    if args.gpu_experts and args.gpu_check and args.prefill_fd_reuse: p.error('expert validation replays tiles and requires --prefill-fd-reuse off')
    if args.gpu_experts and (not args.prefill_stream or not args.packed_experts or args.fast_activations or args.prefill_chunk < 16):
        p.error('--gpu-experts requires --prefill-stream and packed Q2 panels with standard activations')
    if args.gpu_check and not (args.gpu_gqa or args.gpu_experts): p.error('enable a GPU experiment with --gpu-check')
    if not 0. <= args.temperature <= 2. or not 1 <= args.top_k <= 128 or not 0. < args.top_p <= 1. or not 0 <= args.sample_seed < 2**64:
        p.error("invalid target sampling settings")
    if args.logits_out and not args.trace_logits_rows:
        p.error("--logits-out requires --trace-logits-rows")
    if args.trace_logits_rows and (not args.batch_head or args.dflash_dsp_head or args.gpu_head):
        p.error("logits diagnostics require CPU --batch-head without a GPU or DSP head")
    if args.temperature and (not args.batch_head or args.dflash_dsp_head or args.gpu_head):
        p.error("target sampling requires CPU --batch-head without a GPU or DSP head")
    if not 1. <= args.repeat_penalty <= 1.5 or not 1 <= args.repeat_last_n <= 4096:
        p.error("invalid repetition penalty or window")
    if args.repeat_penalty != 1. and (not args.batch_head or args.dflash_dsp_head):
        p.error("repetition penalty requires CPU --batch-head")
    if args.check_decode_head and not (args.draft and args.dflash_dsp_head):
        p.error("--check-decode-head requires draft and DSP LM head")
    if args.teacher_ids:
        forced=list(map(int,args.teacher_ids.read_text(encoding="ascii").split()))
        if args.draft or not 1 <= len(forced) <= 256 or any(not 0 <= x < 248320 for x in forced):
            p.error("--teacher-ids requires target-only valid 1..256 tokens")
        if args.teacher_used is not None and args.teacher_used > args.teacher_batch:
            p.error("--teacher-used must not exceed --teacher-batch")
    elif args.teacher_used is not None or args.teacher_batch != 1:
        p.error("teacher batching requires --teacher-ids")
    if args.trace_draft and not args.draft: p.error("--trace-draft requires --draft")
    if args.adapt_draft and not args.draft: p.error("--adapt-draft requires --draft")
    if args.draft_low_floor and not (args.draft and args.adapt_draft):
        p.error("--draft-low-floor requires --draft and --adapt-draft")
    if args.moe_decode_topk < 8 and (args.backend != "fd-block" or not args.packed_experts):
        p.error("--moe-decode-topk <8 is experimental and requires --backend fd-block with --packed-experts")
    if args.qsa_serial_select and args.qsa_parallel_select: p.error("choose one QSA selection mode")
    if args.verify_scalar_silu and (not (args.draft or args.teacher_ids) or not args.vector_silu or args.fast_activations or args.gpu_experts):
        p.error("--verify-scalar-silu requires draft or teacher replay + vector SiLU prefill without activation LUT or GPU experts")
    if args.moe_dma_stage and not args.moe_prefill: p.error("--moe-dma-stage requires --moe-prefill")
    if args.sparse_stage and not args.moe_prefill: p.error("--sparse-stage requires --moe-prefill")
    if args.hmx_q4 and (not args.block_q4 or args.prefill_chunk<32 or args.hmx or args.dsp_dense):
        p.error("--hmx-q4 requires target-only --block-q4 and --prefill-chunk >=32 without --hmx or --dsp-dense")
    if args.hmx_q4_overlap and (not args.hmx_q4 or not args.block_gdn or args.gpu_head or args.gpu_dense):
        p.error("--hmx-q4-overlap requires --hmx-q4 and --block-gdn without --gpu-head or --gpu-dense")
    if args.hmx_dense and (args.hmx or args.hmx_q4 or args.dsp_dense or args.gpu_dense):
        p.error("--hmx-dense is exclusive with --hmx, --hmx-q4, --dsp-dense and --gpu-dense")
    if args.hmx_dense_overlap and (not args.hmx_dense or not args.block_gdn or args.gpu_head or args.gpu_dense):
        p.error("--hmx-dense-overlap requires --hmx-dense and --block-gdn without GPU")
    if args.dense_chunk and (args.prefill_chunk != 128 or not args.auto_memory or not args.block_gdn or
                             not args.q8_i8mm or args.hmx or args.dsp_dense or args.gpu_dense):
        p.error("--dense-chunk requires --prefill-chunk 128 --auto-memory --block-gdn --q8-i8mm without legacy offload")
    if args.hc_prefill and not (args.block_hc and args.parallel_hc and args.q2_tiles and args.parallel_pack and args.prefill_chunk==128):
        p.error('--hc-prefill requires --block-hc --parallel-hc --q2-tiles --parallel-pack --prefill-chunk 128')
    if args.q4_hc and not (args.block_hc and args.q4_i8mm):
        p.error('--q4-hc requires --block-hc --q4-i8mm')
    if args.fused_hc and not (args.block_hc and args.parallel_hc and args.q2_tiles):
        p.error('--fused-hc requires --block-hc --parallel-hc --q2-tiles')
    if args.reuse_q4 and not args.q4_i8mm:
        p.error('--reuse-q4 requires --q4-i8mm')
    if args.reuse_q2 and not args.q2_tiles:
        p.error('--reuse-q2 requires --q2-tiles')
    if args.prefill_first and args.prefill_hot is None:
        p.error('--prefill-first requires --prefill-hot')
    if args.adaptive_wait and not args.verify_spin_us:
        p.error('--adaptive-wait requires positive --verify-spin-us')
    if not 0 <= args.verify_spin_us <= 5000 or (args.verify_spin_us and (not args.draft or not args.backend.endswith('-block'))):
        p.error('--verify-spin-us requires draft verification, block backend and 0..5000 us')
    if args.tiled_prediction and not (args.route_tiles and args.prefill_hot is not None):
        p.error('--tiled-prediction requires --route-tiles and --prefill-hot')
    if args.prefill_head_ahead and not (args.prefill_ahead and (args.batch_head or (args.batch_draft_head and args.draft))):
        p.error('--prefill-head-ahead requires --prefill-ahead and a batched vocabulary')
    if args.prefill_fd_reuse and not (args.prefill_ahead and args.fd_reuse):
        p.error('--prefill-fd-reuse requires --prefill-ahead and --fd-reuse')
    if args.expert_rows > 8 and (not args.prefill_stream or args.gpu_experts or not args.rpc_shared_io or args.backend != "fd-block" or not args.packed_experts):
        p.error("wide rows require --prefill-stream --packed-experts --rpc-shared-io --backend fd-block without GPU experts")
    if args.quant_team and (args.expert_rows < 32 or not args.group_queue):
        p.error("--quant-team requires --expert-rows >=32 and --group-queue")
    if args.resident_wide and (args.expert_rows != 128 or not args.ready_first or not args.prefill_ahead):
        p.error("--resident-wide requires --expert-rows 128 --ready-first --prefill-ahead")
    if args.hmx_q2_min and (not args.vector_silu or args.expert_rows != 128 or not args.prefill_ahead or args.draft):
        p.error("--hmx-q2-min requires --vector-silu --expert-rows 128 --prefill-ahead without --draft")
    if args.group16 and (args.expert_rows < 16 or args.serial_pair or not args.group_queue or not (args.panel_dma or args.panel_stream)):
        p.error("--group16 requires --expert-rows >=16 --group-queue --panel-dma without --serial-pair")
    if args.serial_pair and args.expert_rows != 16:
        p.error("--serial-pair requires --expert-rows 16")
    if args.adaptive_rolling and (args.expert_rows < 16 or args.serial_pair):
        p.error("--adaptive-rolling requires --expert-rows >= 16 without --serial-pair")
    if args.auto_memory and (args.backend != "fd-block" or not args.delayed_fd or not args.q8_kv or
                             not args.prefill_stream or args.gpu_experts or
                             args.slots not in range(128,257,16)):
        p.error("--auto-memory requires target-only delayed fd-block, Q8 KV, streamed panels, and a 128..256 slot ceiling in steps of 16")
    if args.moe_cold_rebalance and not args.moe_cold_ahead:
        p.error("--moe-cold-rebalance requires --moe-cold-ahead")
    if args.moe_cold_copy and not args.moe_cold_rebalance:
        p.error("--moe-cold-copy requires --moe-cold-rebalance")
    if args.moe_cold_ahead and not (args.moe_prefill and args.hmx_dense and args.delayed_fd):
        p.error("--moe-cold-ahead requires --moe-prefill --hmx-dense --delayed-fd")
    if args.moe_prefill and (args.backend != "fd-block" or not args.packed_experts or not args.direct_experts or
                             not args.reader_pool or not args.rpc_shared_io or not args.vector_silu or args.gpu_experts):
        p.error("--moe-prefill requires --backend fd-block --packed-experts --direct-experts --reader-pool --rpc-shared-io --vector-silu without GPU experts")
    if args.ready_all and not args.ready_first:
        p.error("--ready-all requires --ready-first")
    if args.ready_first and (not args.prefill_stream or args.gpu_experts):
        p.error("--ready-first requires --prefill-stream without GPU experts")
    if args.prefill_rpc_ahead and not (args.prefill_stream and args.prefill_map_ahead):
        p.error('--prefill-rpc-ahead requires --prefill-stream and --prefill-map-ahead')
    if args.prefill_map_ahead and not args.prefill_hot:
        p.error('--prefill-map-ahead requires positive --prefill-hot')
    if args.direct_experts and (not args.packed_experts or args.backend not in ("mapped-block","fd-block")
            or args.hit_overlap or args.advise_missing or args.random_experts):
        p.error("--direct-experts requires mapped-block or fd-block with --packed-experts and no prefetch, overlap or expert hints")
    if args.prefill_stream and not args.prefill_ahead:
        p.error('--prefill-stream requires --prefill-ahead')
    if args.prefill_hot is not None and not args.prefill_ahead:
        p.error('--prefill-hot requires --prefill-ahead')
    if args.prefill_ahead and (args.prefill_chunk <= 8 or args.fd_overlap != 'all' or args.slots < 128):
        p.error('--prefill-ahead requires --prefill-chunk above 8, --fd-overlap all and at least 128 slots')
    if args.fd_reuse and not args.fd_overlap: p.error("--fd-reuse requires --fd-overlap")
    if args.fd_overlap and (not args.direct_experts or not args.rpc_shared_io or args.dsp_queue or not args.reader_pool):
        p.error('--fd-overlap requires --direct-experts --rpc-shared-io --reader-pool and synchronous fd-block')
    if args.dsp_queue and not args.rpc_shared_io:
        p.error('--dsp-queue requires --rpc-shared-io')
    if args.rpc_shared_io and args.backend != 'fd-block':
        p.error('--rpc-shared-io requires fd-block')
    if args.rpc_poll_us is not None and (args.rpc_qos != 'poll' or not 1 <= args.rpc_poll_us <= 10000):
        p.error('--rpc-poll-us requires --rpc-qos poll and a duration of 1..10000 us')
    if args.delayed_fd and args.backend != 'fd-block':
        p.error('--delayed-fd requires fd-block')
    if args.backend in ('block','mapped-block','fd-block'):
        limit = (256 if args.delayed_fd else 144) if args.backend == 'fd-block' else 96
        if not 8 <= args.slots <= limit: p.error(f'{args.backend} requires 8..{limit} slots')
    if args.process_cpus is not None:
        ids_cpu = args.process_cpus.split(',')
        if any(not x.isascii() or not x.isdecimal() or len(x)>2 or int(x)>63 for x in ids_cpu):
            p.error('--process-cpus needs CPU IDs in 0..63')
        process_cpus = set(map(int, ids_cpu))
        if len(process_cpus) != len(ids_cpu):
            p.error('--process-cpus contains duplicate CPU IDs')
    if args.compute_cpus is not None:
        cores = args.compute_cpus.split(',')
        if (len(cores) != args.threads or any(not x.isascii() or not x.isdecimal() or len(x)>4 for x in cores)
                or len(set(map(int,cores))) != args.threads):
            p.error('--compute-cpus needs one distinct nonnegative CPU ID per thread')
        if args.process_cpus and not set(map(int,cores)) <= process_cpus:
            p.error('--compute-cpus must be a subset of --process-cpus')
    if args.projection_weight != 100 and (not 100 < args.projection_weight <= 175 or not args.compute_cpus or args.threads != 6):
        p.error('--projection-weight requires six pinned threads and 100..175')
    if args.layer_pack and not args.parallel_pack:
        p.error("--layer-pack requires --parallel-pack")
    if args.direct_pairs and not (args.parallel_pack and args.q4_i8mm):
        p.error("--direct-pairs requires --parallel-pack and --q4-i8mm")
    if args.panel_stream: args.panel_dma = True
    if args.validate_hit_overlap and not (args.hit_overlap or args.fd_overlap): p.error('--validate-hit-overlap requires --hit-overlap or --fd-overlap')
    if args.panel_dma and (not args.group_queue or not (args.vector_weights or args.packed_experts) or args.backend not in ('mapped-block','fd-block')):
        p.error('--panel-dma requires --group-queue and mapped-block or fd-block panel weights')
    if args.tiled_gqa and args.exact_gqa: p.error("choose only one experimental GQA kernel")
    if args.q8_kv and args.exact_gqa: p.error("Q8 KV is incompatible with exact GQA")
    if args.q8_group and not args.q8_kv: p.error("--q8-group requires --q8-kv")
    if args.q8_vtile and not args.q8_i8mm:
        p.error("--q8-vtile requires --q8-i8mm")
    if args.pair_scalar and not (args.panel_pairdot and args.packed_experts):
        p.error("--pair-scalar requires --panel-pairdot and --packed-experts")
    if args.vector_silu and (not args.packed_experts or args.expert_rows <= 8 or args.fast_activations or args.gpu_experts or args.serial_pair):
        p.error("--vector-silu requires wide packed experts without --fast-activations, --gpu-experts or --serial-pair")
    if args.qsa and not args.q8_kv:
        p.error("--qsa requires --q8-kv")
    if args.q8_i8mm and (not args.q8_group or args.q8_two_queries or args.q8_fast_exp or args.q8_prefetch or args.gpu_gqa):
        p.error("--q8-i8mm needs target-only standard --q8-kv --q8-group without GPU GQA or --q8-two-queries")
    if args.q8_two_queries and (not args.q8_group or args.q8_fast_exp or args.q8_prefetch or args.gpu_gqa or args.draft):
        p.error("--q8-two-queries needs target-only standard --q8-kv --q8-group without GPU GQA")
    if args.q8_fast_exp and not args.q8_kv: p.error("--q8-fast-exp requires --q8-kv")
    if args.q8_prefetch is not None and not (args.q8_kv and args.q8_group and not args.q8_fast_exp):
        p.error("--q8-prefetch requires --q8-kv --q8-group and the standard exponential")
    if args.omp_block_ms is not None and args.omp_block_ms < 0: p.error("negative OpenMP block time")
    if args.packed_experts: args.vector_weights = True
    if args.vector_weights and args.backend == "block": p.error("vector weights require compact, slab or mapped-block")
    if args.advise_missing and args.backend not in ("block","mapped-block","fd-block"):
        p.error("--advise-missing requires a block backend")
    if args.reader_pool and (args.readers < 2 or args.backend not in ("block","mapped-block","fd-block")):
        p.error("--reader-pool requires a block backend and --readers 2..8")
    if args.readers > 4 and not args.reader_pool: p.error("--readers above 4 requires --reader-pool")
    if (args.panel_triples or args.panel_pairdot) and (not args.vector_weights or args.backend not in ("mapped-block","fd-block")):
        p.error("--panel-triples or --panel-pairdot requires a mapped-block or fd-block panel backend")
    if args.journal_conv and not args.parallel_conv: p.error("--journal-conv requires --parallel-conv")
    if args.four_gdn and (not args.block_gdn or args.scalar_state or args.bulk_gdn):
        p.error("--four-gdn requires --block-gdn and NEON row-major state")
    if args.parallel_conv and not args.block_gdn:
        p.error("--parallel-conv requires --block-gdn")
    if args.parallel_merge and args.backend not in ("block","mapped-block","fd-block"):
        p.error("--parallel-merge requires a block backend")
    if args.group_queue and args.backend not in ("block","mapped-block","fd-block"):
        p.error("--group-queue requires a block backend")
    if args.lookahead_prefetch and args.backend not in ("mapped-block","fd-block"):
        p.error("--lookahead-prefetch requires mapped-block or fd-block")
    if args.lookahead_multirow and not args.lookahead_prefetch:
        p.error("--lookahead-multirow requires --lookahead-prefetch")
    if args.lookahead_auto and not args.lookahead_prefetch:
        p.error("--lookahead-auto requires --lookahead-prefetch")
    if args.lookahead_auto and (args.lookahead_multirow or args.lookahead_k is not None):
        p.error("--lookahead-auto selects multirow and K; do not set them explicitly")
    if args.hit_overlap and args.backend != "mapped-block":
        p.error("--hit-overlap requires mapped-block")
    if args.lookahead_prefetch and (args.lookahead_k or 8) + 8 > args.slots:
        p.error("--lookahead-k plus 8 routed experts must fit in --slots")
    if (args.batch_draft_attn or args.pack_draft) and not args.draft: p.error("draft optimizations require --draft")
    if bool(args.draft)!=bool(args.device_draft): p.error("set both draft paths")
    if (args.question is None) == (args.prompt_ids is None): p.error("supply a question or --prompt-ids")
    # Prefer Qwen4's original tiktoken vocabulary even when an old
    # tokenizer-compat.json path is supplied by a benchmark manifest.  The
    # compatibility decoder is byte-level correct for ASCII but can emit U+FFFD
    # for valid multi-byte Chinese output.
    token=load_qwen4_codec(args.tokenizer) or Tokenizer.from_file(str(args.tokenizer))
    if args.prompt_ids:
        try:
            ids=[int(value) for value in args.prompt_ids.read_text(encoding="ascii").split()]
        except (OSError, ValueError) as exc:
            p.error(f"invalid prompt token file: {exc}")
    else:
        ids=encode_question(token,args.question)
    if not ids or any(not 0<=value<248320 for value in ids): p.error("invalid prompt token sequence")
    steps=len(ids)+args.new-1
    if args.window is not None and (not args.long_context or not 2048<=args.window<=131072+128 or steps>args.window):
        p.error("invalid --window or prompt and generation exceed window")
    if args.new<1 or steps>(131072+128 if args.long_context else 2048):
        p.error("prompt and generation exceed the selected context limit")

    adb=[args.adb]+(["-s",args.serial] if args.serial else [])
    soc=subprocess.check_output(adb+["shell","getprop","ro.soc.model"],text=True).strip().upper()
    from re import search
    model_code=search(r"SM[0-9]{4}",soc)
    rev={"SM8550":73,"SM8650":75,"SM8750":79,"SM8850":81}.get(model_code.group() if model_code else soc)
    if rev is None: p.error(f"unrecognized SoC {soc}")
    def call(*params):
        subprocess.run(adb+list(map(str,params)),check=True,stdout=subprocess.DEVNULL)
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp)
        from prepare import model_index,draft_index
        model_index(args.model,temp/"index.txt")
        if args.draft: draft_index(args.draft,temp/"draft-index.txt")
        (temp/"question.ids").write_text(" ".join(map(str,ids)),encoding="ascii")
        if args.teacher_ids:
            (temp/"teacher.ids").write_text(" ".join(map(str,forced)),encoding="ascii")
        # Each invocation owns its files and can run alongside other chats.
        import uuid
        run_id=os.environ.get("QSTREAM_BENCH_UUID")
        folder=DEVICE+"-"+(uuid.UUID(run_id).hex if run_id else uuid.uuid4().hex)
        call("shell","mkdir",folder)
        payload=[args.build_dir/"qstream",args.build_dir/f"v{rev}"/"libqstream_skel.so",*temp.iterdir()]
        detached_started=False
        detached_complete=False
        try:
            call("push",*payload,folder+"/")
            call("shell","chmod","755",folder+"/qstream")
            env={"LD_LIBRARY_PATH":"/vendor/lib64","ADSP_LIBRARY_PATH":folder,"QSTREAM_SLOTS":str(args.slots)}
            if args.advise_missing: env["QSTREAM_ADVISE_MISSING"]="1"
            if args.reader_pool: env["QSTREAM_READER_POOL"]="1"
            env["QSTREAM_READERS"]=str(args.readers)
            env["QSTREAM_THREADS"]=str(args.threads)
            if args.compute_cpus is not None: env["QSTREAM_COMPUTE_CPUS"]=args.compute_cpus
            if args.omp_no_yield: env["KMP_USE_YIELD"]="0"
            if args.omp_block_ms is not None: env["KMP_BLOCKTIME"]=str(args.omp_block_ms)
            if args.prefill_pacer: env["QSTREAM_PREFILL_PACER"]="1"
            if args.decode_pacer: env["QSTREAM_DECODE_PACER"]="1"
            env["QSTREAM_DRAFT_STEPS"]=str(args.draft_steps)
            env["QSTREAM_MOE_DECODE_TOPK"]=str(args.moe_decode_topk)
            if args.adapt_draft: env["QSTREAM_ADAPT_DRAFT"]="1"
            if args.draft_low_floor: env["QSTREAM_DRAFT_LOW_FLOOR"]="1"
            if args.qsa_serial_select: env["QSTREAM_QSA_SERIAL_SELECT"]="1"
            if args.qsa_parallel_select: env["QSTREAM_QSA_PARALLEL_SELECT"]="1"
            if args.qsa_pair_verify: env["QSTREAM_QSA_PAIR_VERIFY"]="1"
            if args.teacher_ids:
                env["QSTREAM_TEACHER_IDS"]="teacher.ids"
                env["QSTREAM_TEACHER_BATCH"]=str(args.teacher_batch)
                env["QSTREAM_TEACHER_USED"]=str(args.teacher_used or args.teacher_batch)
            if args.trace_rows: env["QSTREAM_TRACE_ROWS"]=str(args.trace_rows)
            if args.check_decode_head: env["QSTREAM_CHECK_DECODE_HEAD"]=str(args.check_decode_head)
            if args.trace_logits_rows: env["QSTREAM_TRACE_LOGITS_ROWS"]=str(args.trace_logits_rows)
            if args.logits_out: env["QSTREAM_LOGITS_OUT"]="logits.f32"
            if args.temperature:
                env["QSTREAM_TEMPERATURE"]=str(args.temperature)
                env["QSTREAM_TOP_K"]=str(args.top_k)
                env["QSTREAM_TOP_P"]=str(args.top_p)
                env["QSTREAM_SAMPLE_SEED"]=str(args.sample_seed)
            if args.repeat_penalty != 1.:
                env["QSTREAM_REPEAT_PENALTY"]=str(args.repeat_penalty)
                env["QSTREAM_REPEAT_LAST_N"]=str(args.repeat_last_n)
            if args.verify_scalar_silu: env["QSTREAM_VERIFY_SCALAR_SILU"]="1"
            if args.skip_resident_predictor: env["QSTREAM_SKIP_RESIDENT_PREDICTOR"]="1"
            if args.moe_dma_stage: env["QSTREAM_MOE_DMA_STAGE"]="1"
            env["QSTREAM_OVERLAP"]="1"
            if args.tiled_gqa: env["QSTREAM_TILED_GQA"]="1"
            if args.exact_gqa: env["QSTREAM_EXACT_GQA"]="1"
            if args.q8_kv: env["QSTREAM_Q8_KV"]="1"
            if args.q8_group: env["QSTREAM_Q8_GROUP"]="1"
            if args.q8_i8mm: env["QSTREAM_Q8_I8MM"]="1"
            if args.q8_vtile: env["QSTREAM_Q8_VTILE"]="1"
            if args.q8_two_queries: env["QSTREAM_Q8_TWO_QUERIES"]="1"
            if args.q8_fast_exp: env["QSTREAM_Q8_FAST_EXP"]="1"
            if args.qsa: env["QSTREAM_QSA"]="1"
            if args.q8_prefetch is not None: env["QSTREAM_Q8_PREFETCH"]=str(args.q8_prefetch)
            if args.lookahead_eval: env["QSTREAM_LOOKAHEAD_EVAL"]="1"
            if args.lookahead_prefetch:
                env["QSTREAM_LOOKAHEAD_PREFETCH"]="1"
                if not args.lookahead_auto:
                    env["QSTREAM_LOOKAHEAD_K"]=str(args.lookahead_k or 8)
            if args.lookahead_auto: env["QSTREAM_LOOKAHEAD_AUTO"]="1"
            if args.lookahead_multirow: env["QSTREAM_LOOKAHEAD_MULTIROW"]="1"
            if args.parallel_pack: env["QSTREAM_PARALLEL_PACK"]="1"
            if args.layer_pack: env["QSTREAM_LAYER_PACK"]="1"
            if args.route_tiles: env["QSTREAM_ROUTE_TILES"]="1"
            if args.direct_pairs: env["QSTREAM_DIRECT_PAIRS"]="1"
            if args.q2_tiles: env["QSTREAM_Q2_TILES"]="1"
            if args.packed_i8mm: env["QSTREAM_PACKED_I8MM"]="1"
            if args.q4_i8mm: env["QSTREAM_Q4_I8MM"]="1"
            if args.projection_weight != 100: env["QSTREAM_PROJECTION_WEIGHT"]=str(args.projection_weight)
            if args.fd_reuse: env["QSTREAM_FD_REUSE"]="1"
            if args.prefill_chunk != 8: env["QSTREAM_CHUNK"]=str(args.prefill_chunk)
            if args.dense_chunk: env["QSTREAM_DENSE_CHUNK"]=str(args.dense_chunk)
            if args.reuse_q4: env["QSTREAM_REUSE_Q4"]="1"
            if args.reuse_q2: env["QSTREAM_REUSE_Q2"]="1"
            if args.prefill_first: env["QSTREAM_PREFILL_FIRST"]="1"
            if args.prefill_map_ahead: env["QSTREAM_PREFILL_MAP_AHEAD"]="1"
            if args.adaptive_wait: env["QSTREAM_ADAPTIVE_WAIT"]="1"
            if args.verify_spin_us: env["QSTREAM_VERIFY_SPIN_US"]=str(args.verify_spin_us)
            if args.tiled_prediction: env["QSTREAM_TILED_PREDICTION"]="1"
            if args.prefill_fd_reuse: env["QSTREAM_PREFILL_FD_REUSE"]="1"
            if args.expert_rows != 8: env["QSTREAM_EXPERT_ROWS"]=str(args.expert_rows)
            if args.serial_pair: env["QSTREAM_SERIAL_PAIR"]="1"
            if args.adaptive_rolling: env["QSTREAM_ADAPTIVE_ROLLING"]="1"
            if args.resident_wide: env["QSTREAM_RESIDENT_WIDE"]="1"
            if args.hmx_q2_min: env["QSTREAM_HMX_Q2_MIN"]=str(args.hmx_q2_min)
            if args.route_hist: env["QSTREAM_ROUTE_HIST"]="1"
            if args.sparse_stage: env["QSTREAM_SPARSE_STAGE"]="1"
            if args.expert_read_ahead > 1: env["QSTREAM_EXPERT_READ_AHEAD"]=str(args.expert_read_ahead)
            if args.pair_scalar: env["QSTREAM_PAIR_SCALAR"]="1"
            if args.vector_silu: env["QSTREAM_VECTOR_SILU"]="1"
            if args.auto_memory: env["QSTREAM_AUTO_MEMORY"]="1"
            if args.ready_first: env["QSTREAM_READY_FIRST"]="1"
            if args.ready_all: env["QSTREAM_READY_ALL"]="1"
            if args.prefill_rpc_ahead: env["QSTREAM_PREFILL_RPC_AHEAD"]="1"
            if args.prefill_stream: env["QSTREAM_PREFILL_STREAM"]="1"
            if args.next_chunk: env["QSTREAM_NEXT_CHUNK"]="1"
            if args.prefill_hot is not None: env["QSTREAM_PREFILL_HOT"]=str(args.prefill_hot)
            if args.prefill_head_ahead: env["QSTREAM_PREFILL_HEAD_AHEAD"]="1"
            if args.prefill_ahead: env["QSTREAM_PREFILL_AHEAD"]="1"
            if args.fd_overlap: env["QSTREAM_FD_OVERLAP"]=args.fd_overlap
            if args.hit_overlap: env["QSTREAM_HIT_OVERLAP"]="1"
            if args.validate_hit_overlap: env["QSTREAM_HIT_OVERLAP_VALIDATE"]="1"
            if args.window is not None: env["QSTREAM_WINDOW"]=str(args.window)
            if args.long_context: env["QSTREAM_LONG_CONTEXT"]="1"
            if args.trace_draft: env["QSTREAM_TRACE_DRAFT"]="1"
            if args.trace_decode_rounds: env["QSTREAM_TRACE_DECODE_ROUNDS"]="1"
            if args.profile: env["QSTREAM_TIMING"]="1"
            if not args.scalar_state: env["QSTREAM_NEON_STATE"]="1"
            if args.hmx: env["QSTREAM_HMX"]="1"
            if args.hmx_q4: env["QSTREAM_HMX_Q4"]="1"
            if args.hmx_q4_overlap: env["QSTREAM_HMX_Q4_OVERLAP"]="1"
            if args.hmx_dense:
                env["QSTREAM_HMX_DENSE"]="1"
                env["QSTREAM_HMX_DENSE_MIN"]=str(args.hmx_dense_min)
            if args.hvx_narrow: env["QSTREAM_HVX_NARROW"]="1"
            if args.prefill_workers:
                env["QSTREAM_PREFILL_WORKERS"]=str(args.prefill_workers)
                env["QSTREAM_PREFILL_SPIN"]=str(args.prefill_spin)
            if args.prefill_moe_queue:
                if not args.prefill_workers:
                    raise ValueError("--prefill-moe-queue requires --prefill-workers")
                if args.prefill_queue_mask is not None:
                    raise ValueError("--prefill-moe-queue conflicts with --prefill-queue-mask")
                env["QSTREAM_PREFILL_MOE_QUEUE"]="1"
            if args.prefill_queue_mask is not None:
                if not args.prefill_workers:
                    raise ValueError("--prefill-queue-mask requires --prefill-workers")
                env["QSTREAM_PREFILL_QUEUE_MASK"] = str(args.prefill_queue_mask)
            env["QSTREAM_GQA_QUERY_ROWS"]=str(args.gqa_query_rows)
            if args.hmx_dense_overlap: env["QSTREAM_HMX_DENSE_OVERLAP"]="1"
            if args.check_hmx_dense: env["QSTREAM_CHECK_HMX_DENSE"]="1"
            if args.moe_prefill:
                env["QSTREAM_MOE_PREFILL"]="1"
                if args.moe_cold_ahead: env["QSTREAM_MOE_COLD_AHEAD"]="1"
                if args.moe_cold_rebalance: env["QSTREAM_MOE_COLD_REBALANCE"]="1"
                if args.moe_cold_copy: env["QSTREAM_MOE_COLD_COPY"]="1"
                env["QSTREAM_MOE_HMX_MIN"]=str(args.moe_hmx_min)
            if args.check_moe_prefill: env["QSTREAM_CHECK_MOE_PREFILL"]="1"
            if args.check_gdn_prefill: env["QSTREAM_CHECK_GDN_PREFILL"]="1"
            if args.no_gdn_prefill: env["QSTREAM_NO_GDN_PREFILL"]="1"
            if args.check_gqa_prefill: env["QSTREAM_CHECK_GQA_PREFILL"]="1"
            if args.no_gqa_prefill: env["QSTREAM_NO_GQA_PREFILL"]="1"
            if args.no_dsp_qsa: env["QSTREAM_NO_DSP_QSA"]="1"
            if args.no_resident_gdn_state: env["QSTREAM_NO_RESIDENT_GDN_STATE"]="1"
            if args.no_dsp_ple: env["QSTREAM_NO_DSP_PLE"]="1"
            if args.entropy_slots: env["QSTREAM_ENTROPY_SLOTS"]="1"
            if args.entropy_avg is not None: env["QSTREAM_ENTROPY_AVG"]=str(args.entropy_avg)
            if args.entropy_min_layer is not None: env["QSTREAM_ENTROPY_MIN_LAYER"]=str(args.entropy_min_layer)
            if args.entropy_headroom_mib is not None: env["QSTREAM_ENTROPY_HEADROOM_MIB"]=str(args.entropy_headroom_mib)
            if args.no_shexp_fusion: env["QSTREAM_NO_SHEXP_FUSION"]="1"
            if args.dsp_power: env["QSTREAM_DSP_POWER"]=args.dsp_power
            if args.dsp_queue: env["QSTREAM_DSP_QUEUE"]="1"
            if args.rpc_shared_io: env["QSTREAM_RPC_SHARED_IO"]="1"
            if args.rpc_qos != "off": env["QSTREAM_RPC_QOS"]=args.rpc_qos
            if args.rpc_poll_us: env["QSTREAM_RPC_POLL_US"]=str(args.rpc_poll_us)
            if args.delayed_fd: env["QSTREAM_DELAYED_FD"]="1"
            if args.backend=="fd-block": env["QSTREAM_FD_BLOCK"]="1"
            if args.backend in ("mapped-block","fd-block"): env["QSTREAM_MAPPED_BLOCK"]="1"
            if args.backend in ("block","mapped-block","fd-block"): env["QSTREAM_BLOCK"]=str(args.slots)
            if args.group_queue: env["QSTREAM_GROUP_QUEUE"]="1"
            if args.group16: env["QSTREAM_GROUP16"]="1"
            if args.quant_team: env["QSTREAM_QUANT_TEAM"]="1"
            if args.backend=="slab": env["QSTREAM_STATIC_MAP"]="1"
            if args.fast_activations: env["QSTREAM_FAST_ACTIVATIONS"]="1"
            if args.packed_experts: env["QSTREAM_PACKED_DIR"]=args.packed_experts
            if args.vector_weights: env["QSTREAM_VECTOR_WEIGHTS"]="1"
            if args.batch_draft_attn: env["QSTREAM_BATCH_DRAFT_ATTN"]="1"
            if args.pack_draft: env["QSTREAM_PACK_DRAFT"]="1"
            if args.batch_draft_head: env["QSTREAM_BATCH_DRAFT_HEAD"]="1"
            if args.dflash_htp: env["QSTREAM_DFLASH_HTP"]="1"
            if args.dflash_dsp_head: env["QSTREAM_DFLASH_DSP_HEAD"]="1"
            if args.check_dflash_htp: env["QSTREAM_CHECK_DFLASH_HTP"]="1"
            if args.gdn_decode_htp: env["QSTREAM_GDN_DECODE_HTP"]="1"
            if args.decode_dense_q4: env["QSTREAM_DECODE_DENSE_Q4"]="1"
            if args.decode_hc_q2: env["QSTREAM_DECODE_HC_Q2"]="1"
            if args.block_gdn: env["QSTREAM_BLOCK_GDN"]="1"
            if args.journal_conv: env["QSTREAM_JOURNAL_CONV"]="1"
            if args.four_gdn: env["QSTREAM_FOUR_GDN"]="1"
            if args.bulk_gdn: env["QSTREAM_BULK_GDN"]="1"
            if args.fused_hc: env["QSTREAM_FUSED_HC"]="1"
            if args.q4_hc: env["QSTREAM_Q4_HC"]="1"
            if args.hc_prefill: env["QSTREAM_HC_PREFILL"]="1"
            if args.parallel_hc: env["QSTREAM_PARALLEL_HC"]="1"
            if args.parallel_conv: env["QSTREAM_PARALLEL_CONV"]="1"
            if args.block_hc: env["QSTREAM_BLOCK_HC"]="1"
            if args.block_ple: env["QSTREAM_BLOCK_PLE"]="1"
            if args.random_ple: env["QSTREAM_RANDOM_PLE"]="1"
            if args.advise_ple: env["QSTREAM_ADVISE_PLE"]="1"
            if args.overlap_ple: env["QSTREAM_OVERLAP_PLE"]="1"
            if args.parallel_ple: env["QSTREAM_PARALLEL_PLE"]="1"
            if args.direct_experts: env["QSTREAM_DIRECT_EXPERTS"]="1"
            if args.random_experts: env["QSTREAM_RANDOM_EXPERTS"]="1"
            if args.block_projections: env["QSTREAM_BLOCK_PROJECTIONS"]="1"
            if args.panel_pairdot: env["QSTREAM_PANEL_PAIRDOT"]="1"
            if args.panel_triples: env["QSTREAM_PANEL_TRIPLES"]="1"
            if args.parallel_merge: env["QSTREAM_PARALLEL_MERGE"]="1"
            if args.panel_dma: env["QSTREAM_PANEL_DMA"]="1"
            if args.panel_stream: env["QSTREAM_PANEL_STREAM"]="1"
            if args.block_q4: env["QSTREAM_BLOCK_Q4"]="1"
            if args.dsp_dense: env["QSTREAM_DSP_DENSE"]="1"
            if args.dense_q4: env["QSTREAM_DENSE_Q4"]="1"
            if args.batch_head: env["QSTREAM_VOCAB_BATCH"]="1"
            if args.cpu_panels: env["QSTREAM_CPU_PANELS"]="1"
            if args.gpu_head or args.gpu_dense: env["QSTREAM_GPU_HEAD"]="1"
            if args.gpu_dense: env["QSTREAM_GPU_DENSE"]="1"
            if args.gpu_gqa: env["QSTREAM_GPU_GQA"]="1"
            if args.gpu_experts: env["QSTREAM_GPU_EXPERTS"]="1"
            if args.gpu_check: env["QSTREAM_GPU_CHECK"]="1"
            binary=["./qstream",args.root,"index.txt","question.ids",str(args.new)]
            if args.process_cpus:
                binary=["taskset",format(sum(1<<cpu for cpu in process_cpus),"x"),*binary]
            if args.draft: binary.extend([args.device_draft,"draft-index.txt"])
            shell="cd "+shlex.quote(folder)+" && "+shlex.join(["env",*[f"{k}={v}" for k,v in env.items()],*binary])
            generated=[]
            check_name = next((name for name in ("hmx_dense", "moe_prefill", "gdn_prefill", "gqa_prefill", "dflash_htp")
                               if getattr(args, "check_" + name, False)), None)
            check_passed = False
            if args.detached:
                remote_log=folder+"/run.log"
                remote_status=folder+"/exit.status"
                worker=shell+" > "+shlex.quote(remote_log)+" 2>&1; rc=$?; echo $rc > "+shlex.quote(remote_status)
                launch=("rm -f "+shlex.quote(remote_log)+" "+shlex.quote(remote_status)+"; "
                        "/system/bin/toybox nohup sh -c "+shlex.quote(worker)+" </dev/null >/dev/null 2>&1 & echo DETACHED")
                detached_started=True
                subprocess.run(adb+["shell","-T",launch],check=True,stdout=subprocess.DEVNULL,timeout=30)
                print("Remote benchmark started detached; reconnects will be retried.",file=sys.stderr,flush=True)
                printed=""
                seen_lines=0
                deadline=time.monotonic()+4*60*60
                while True:
                    try:
                        raw=subprocess.check_output(adb+["exec-out","cat",remote_log],text=True,encoding="utf-8",errors="replace",timeout=30)
                        lines=raw.splitlines()
                        for line in lines[seen_lines:]:
                            if not line.strip().isdigit():
                                if check_name and f"check_{check_name} PASS" in line: check_passed = True
                                print(line,file=sys.stderr,flush=True);continue
                            generated.append(int(line.strip()))
                            text=(token.decode_stream(generated) if hasattr(token, "decode_stream")
                                  else token.decode(generated,skip_special_tokens=True).rstrip("\ufffd"))
                            if text.startswith(printed):
                                print(text[len(printed):],end="",flush=True);printed=text
                        seen_lines=len(lines)
                        status=subprocess.run(adb+["shell","-T",f"if [ -f {shlex.quote(remote_status)} ]; then cat {shlex.quote(remote_status)}; else echo RUNNING; fi"],capture_output=True,text=True,timeout=30,check=True).stdout.strip()
                        if status!="RUNNING":
                            # Read once more so the final token and summary cannot be missed.
                            raw=subprocess.check_output(adb+["exec-out","cat",remote_log],text=True,encoding="utf-8",errors="replace",timeout=30)
                            lines=raw.splitlines()
                            for line in lines[seen_lines:]:
                                if line.strip().isdigit(): generated.append(int(line.strip()))
                                else:
                                    if check_name and f"check_{check_name} PASS" in line: check_passed = True
                                    print(line,file=sys.stderr,flush=True)
                            detached_complete=True
                            print()
                            if int(status)!=0: raise SystemExit(f"device inference failed (exit {status})")
                            break
                    except (subprocess.CalledProcessError,subprocess.TimeoutExpired,OSError):
                        if time.monotonic()>deadline: raise SystemExit("timed out waiting for detached device benchmark")
                        time.sleep(10)
                        continue
                    if time.monotonic()>deadline: raise SystemExit("timed out waiting for detached device benchmark")
                    time.sleep(10)
                if check_name and not check_passed: raise SystemExit("self-check PASS marker missing")
                if not generated and not check_name: raise SystemExit("no tokens returned")
                if args.tokens_out: args.tokens_out.write_text("\n".join(map(str,generated))+"\n",encoding="ascii")
            else:
                proc=subprocess.Popen(adb+["shell","-T",shell],stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT,text=True)
                printed=""
                try:
                    for line in proc.stdout:
                        if not line.strip().isdigit():
                            if check_name and f"check_{check_name} PASS" in line: check_passed = True
                            print(line,file=sys.stderr,end="");continue
                        generated.append(int(line))
                        text=(token.decode_stream(generated) if hasattr(token, "decode_stream")
                              else token.decode(generated,skip_special_tokens=True).rstrip("\ufffd"))
                        if text.startswith(printed):
                            print(text[len(printed):],end="",flush=True);printed=text
                    print()
                    if proc.wait(): raise SystemExit("device inference failed")
                    if check_name and not check_passed: raise SystemExit("self-check PASS marker missing")
                    if not generated and not check_name: raise SystemExit("no tokens returned")
                    if args.tokens_out: args.tokens_out.write_text("\n".join(map(str,generated))+"\n",encoding="ascii")
                finally:
                    if proc.poll() is None: proc.terminate();proc.wait()
            if args.logits_out:
                call("pull",folder+"/logits.f32",args.logits_out)
        finally:
            # If the host is interrupted, leave a detached job and its inputs intact for recovery.
            if args.detached and detached_started and not detached_complete:
                print("Detached benchmark is still recoverable on the device; preserving its files.",file=sys.stderr)
            else:
                cleanup=[folder+"/"+p.name for p in payload]
                if args.logits_out: cleanup += [folder+"/logits.f32"]
                if args.detached: cleanup += [folder+"/run.log",folder+"/exit.status"]
                call("shell","rm","-f",*cleanup)
                call("shell","rmdir",folder)

if __name__=="__main__": command_line()
