# Qwen4 安卓流式推理优化方案

2026-12-08。目标设备为骁龙 8 Gen 2 及以上、16 GB 内存及以上。第一台验证机为现有 SM8850 / Adreno 840 / Hexagon v81。本文是实验设计，性能基线来自 12 月 7 日真机记录。上游源码固定到 `435b616e0033da11000b680a57f34a6eb2e52b00`。

## MobiInfer 的加速路径

1. **先把专家转换成设备内核能消费的布局。** 从高精度权重导出 F16 主干，采用 Q3_K_M 混合规则量化，提取并校验专家，剥离主 GGUF 中的专家负载，最后通过 Hexagon 打包器离线排成 tile。部署包按层分文件，同一专家的 gate、up、down 相邻。运行时可以按专家读连续范围，复用已装入槽位的权重，并省去在线重排。逻辑量化块大小和磁盘 tile 步长可能不同，读取器要使用匹配的布局版本和打包规则。 [Qwen4 转换流程](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/435b616e0033da11000b680a57f34a6eb2e52b00/tools/moe/QWEN4.md) · [打包实现](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/435b616e0033da11000b680a57f34a6eb2e52b00/tools/moe/pack_hexagon.py)
2. **让读取、计算和路由错开。** Qwen4 图在当前层 FFN 之前调用前瞻逻辑。LES 用较早的隐藏状态预测后续层可能需要的专家，提前发起读取。真实路由确定后，先处理已就绪的命中项，补读缺失项，最后按真实专家 ID 和路由权重合并。预测质量影响多读字节与等待时间；只要补全真实路由，就无须削减 top-8。槽位运行时还探测对齐直读是否可用。 [Qwen4 图](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/435b616e0033da11000b680a57f34a6eb2e52b00/src/models/qwen4exp.cpp) · [槽位运行时](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/435b616e0033da11000b680a57f34a6eb2e52b00/src/llama-moe-slot.cpp) · [LES 设计](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/435b616e0033da11000b680a57f34a6eb2e52b00/docs/les/lookahead-expert-scheduling.zh.md)
3. **用草稿摊薄目标模型验证成本。** Qwen4 配方另配 Q8_0 DFlash2 草稿；发布的 40 层主干剥离了内置 MTP 头。应分别测草稿耗时、接受长度、目标验证耗时和实际提交 token/s。项目首页的 31.1 token/s 对应 MiniCPM-V 4.7、Q2 tiled、LES 和 DSpark、41-token 提示。首页的性能表没有给出同条件 Qwen4 数据。 [上游性能表](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/435b616e0033da11000b680a57f34a6eb2e52b00/README.md) · [模型卡](https://modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-hexagon)

## 两套专家格式的实际差异

下表通过发布包 manifest 的 120 个投影条目和本地 GGUF 张量头逐层核对。层号从零起算。每层 256 个专家，路由 top-8。按 GGML 顺序，gate/up 形状为 2048 × 512 × 256，down 为 512 × 2048 × 256。

| 权重 | 主干层 | gate / up | down |
|---|---|---|---|
| 本地 Unsloth UD-IQ2_M | 0–7 | IQ2_S | IQ3_XXS |
| 本地 Unsloth UD-IQ2_M | 8–39 | IQ3_XXS | IQ3_S |
| MobiInfer Qwen4 | 0–1 | Q3_K | Q5_K |
| MobiInfer Qwen4 | 2–39 | Q3_K | Q4_K |

本地主干的三个专家投影合计 **11.61 GiB**，另有第 40 层预测块的 432 MiB Q4_K 专家。MobiInfer 的 40 个 tiled 文件合计 **16.31 GiB**，比本地主干专家大 **40.5%**。在同样 3 GiB 缓存中能容纳的专家数量会改变，实际每 token 读取还取决于路由和命中率。模型卡说明该版从高精度权重直接量化，未用 imatrix，未给系统性质量评测。因此先将发布配方作为兼容参考。重新设计位宽时从相同的 BF16/F16 来源分别生成候选，避免把已有 IQ 的误差带入 K-quant 对照。 [专家清单](https://modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-hexagon/resolve/master/experts-htp-tiled/manifest.json) · [文件清单](https://modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-hexagon/files) · [本地权重版本](../model.json)

本地 Hexagon 的 `htp_matmul_check_types` 为索引矩阵乘法 `MUL_MAT_ID` 接受 Q2_K、Q3_K、Q4_K、Q5_K 等块格式，对量化权重还检查连续性、视图与块对齐。当前主干三种 IQ 类型均未列入该分支。给现有专家张量标上 HTP0 不足以启用该路径；应通过连续槽位张量、稠密槽位索引和算子执行记录验证实际放置。当前 Adreno PLE、HTP 词表和按行访问大 PLE 表的实现可作为共享基线。[本地后端检查](../../AndroidAIHarness/references/BigMoeOnEdge/third_party/llama.cpp/ggml/src/ggml-hexagon/htp-kparams.cpp) · [当前加载器](../engine.cpp)

## 分阶段验证

| 顺序 | 改动与对照 | 决策依据 |
|---|---|---|
| P0　补齐计时 | 复用 `RunSummary`，在 `server/json_util.cpp` 的事件摘要导出已有预填充 stall、I/O 和缓存管理计时。在诊断构建中对 CPU 专家 gate/up、激活、down、路由及 HTP 同步分开计时。先在关闭详细追踪时复测基线，再测探针开销。 | 426-token、微批 128 基线为预填充 11.32、解码 5.63 token/s。解码的闪存等待 13.3 ms/token，其他计算与调度残差 150.8 ms/token。以约 178 ms/token 估算，只消除当前暴露的读取等待，其他耗时不变，解码提升约 8%。预填充需单独归因。 |
| P1　单层 HTP 专家 | 用真实路由、激活、相同 K-quant 权重分别回放 CPU 和 HTP，选择层 0 与 8 覆盖两类 down 与当前 IQ 分界。先做槽位全命中的上界，再纳入冷装载、权重同步、路由 ID 重映射、gate/up、激活、down 及加权回传。批宽测 1、64、128；另外用 CPU IQ 与 CPU K 对比格式代价。 | 记录每层端到端 ms、复制字节、实际 HTP 内核事件、与同权重 CPU 参考的误差。按实际路由频率估算全模型收益。热槽位仍慢即暂停全模型迁移；若仅预填充有收益，先只在预填充启用。 |
| P2　保持原权重的 I/O 对照 | 独立于 P1，把同一 IQ 专家的三投影字节顺序打包，保持量化块逐字节一致，用当前 CPU 算子执行。以同等字节缓存比较原 GGUF 与连续布局。然后单测上游已有的 `--predict-prefetch` 和 `--predict-spec-max`，从 0、1、2 开始，保留现有双波基线，核对各模式确实可组合。 | 记录每 token 请求次数、平均读长、有效预取字节、浪费读取、真实路由到齐时间、P95 首段。若真实 I/O 等待很小或投机读挤出热专家，保留表现较好的简单策略。 |
| P3　集成与混合精度 | P1 通过后，在现有构建 overlay 和专家流接口接入独立格式的 HTP 槽位；先少量层，再扩 40 层。缓存预算覆盖 CPU、HTP、暂存及在途槽位，避免重复驻留；等待执行完成后才能复用槽位。保留 CPU/原 GGUF 回退。精度实验先固定 Q3_K gate/up + Q4_K/Q5_K down，再单独试经校准选出的层降低 gate/up 位宽。 | 预取、量化、执行位置分开切换。量化质量用独立中英文语料的困惑度、下一 token 分布及对话/数学/代码任务比较。热专家由实测路由频率识别，精度敏感性由误差和任务损失评估。 |
| P4　解码投机 | 待单 token 目标路径稳定，再比较无草稿和短草稿验证。选择与当前 tokenizer、隐藏层接口和 PLE 对齐的 DFlash2；另评估现有 MTP 头。单独核算草稿内存、验证批量读取、拒绝回滚时的 KV 与循环状态。 | 同一提示比较实际提交 token/s、首段、接受长度、热稳态和质量。接受率高但验证成本更高时，可仅在获益场景启用。 |

**实验口径。** 以当前 2,048-token 窗口、4 计算线程、4 I/O 线程、相同提示及采样设置为对照，保留 64/128 微批两条线。沿用 138/426-token 提示以便复现，再增加自然中文、多轮、代码以及约 2,000-token 输入。解码比较使用有足够剩余上下文的 64–128-token 输出，近满窗口样本主要比较预填充与首段。建议每个配置至少两组 ABBA，记录逐轮有效缓存、RSS、GPU/DSP 分配、热状态和页缓存条件。先验收 v81，再逐机验证 8 Gen 2 及其他目标设备，记录真实内核执行与 CPU 回退。建议合入门槛为目标场景端到端中位数改善至少 10%、两组方向一致，且数值、任务质量和内存压力测试通过。10% 是工程门槛。[既有实验与原始记录](../results/SM8850-hybrid-batch/README.md)

**实施范围。** 首个开发迭代只做 P0 与 P1 单层探针，可用发布包的两层样本做独立回放，先验证当前 host/skel 与其布局的兼容性。生产包采用与本项目发布要求相符的实现与来源。参考仓库 LICENSE 明列商用附加条款，本项目在现有 Harness/ggml 上独立实现专家调度，新版本原创部分按仓库根许可证授权；如需直接分发参考仓库代码或二进制，单独核对对应组件授权。[参考项目 LICENSE](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/435b616e0033da11000b680a57f34a6eb2e52b00/LICENSE)
