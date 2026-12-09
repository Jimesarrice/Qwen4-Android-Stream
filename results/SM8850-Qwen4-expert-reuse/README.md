# Qwen4 单 token 专家计算图复用

在 SM8850、Android 16、16 GB 级手机上，取第 3 层专家 158 和第 18 层专家 24，使用上一轮已经校验的全宽 Q4_0 权重。实验组在每位专家第一次命中单 token 时分配其计算图、输入输出张量和后端工作缓冲，后续命中时更新输入，重新计算并读回输出。多个预填充 token 仍按实际命中行数建图。模型析构时释放缓存，每位专家的锁覆盖提交与结果回填。[实现](../../gpu/expert-dispatch.hpp) · [整图入口](../../gpu/routed-expert.hpp)

## 同输入真机回放

用中文社区食堂提示单独运行一次，从各专家保存前 32 个实际命中的单 token 输入，每组 32 行互异，并保存输入哈希。采集轮与正式测速分开。每个输入交替安排先新建或先复用，每位专家的后端顺序为 CPU、HTP、HTP、CPU；CPU 使用 4 线程。每个表格数值取 64 个热权重样本的中位数。每次传入 2,048 个浮点数，执行三个矩阵乘法和 SwiGLU，等待完成并读回。新建计时含图与缓冲的分配及释放，复用计时在首次建图及热身后开始。该回放不含主图路由扫描、槽位回填或未命中检查。[输入](replay.npz) · [逐行计时](replay.json) · [采集记录](capture/)

| 专家 | CPU 新建（ms） | CPU 复用（ms） | HTP 新建（ms） | HTP 复用（ms） |
|---|---:|---:|---:|---:|
| 第 3 层 / 158 | 0.413 | 0.416 | 1.519 | 0.281 |
| 第 18 层 / 24 | 0.488 | 0.467 | 1.356 | 0.213 |

同一后端、同一输入的两种图执行方式在全部 256 对比较中逐位相等，两遍输出也一致。相对采用同一 Q4_0 权重的 CPU 输出，HTP 的逐行相对 L2 误差最大分别为 0.851% 和 0.974%。

## 权重修改对实际专家输出的影响

对上述输入再做数值对照。参照使用固定上游 revision 的 BF16 原始切片，逐一核对 SHA-256，以 FP32 计算完整 FFN。原 IQ 从实际 GGUF 按层号与专家号抽取并在主机反量化，用 FP32 完成同一运算。Q4_0 取手机实际输出。下表为 32 行输出整体相对参考的 Frobenius 范数误差。这一项衡量专家输出，通用对话质量需要独立题集验证。[误差记录](accuracy.json)

| 专家 | 原 IQ 反量化 / FP32 | Q4_0 / CPU | Q4_0 / HTP |
|---|---:|---:|---:|
| 第 3 层 / 158 | 27.71% | 12.55% | 12.54% |
| 第 18 层 / 24 | 23.20% | 13.81% | 13.81% |

## 完整对话六轮对照

顺序为原 IQ、新建、复用、复用、新建、原 IQ。使用相同双分片模型和实验二进制，229-token 中文提示、生成 64 token，窗口 2048、微批 128、4 线程、3072 MiB 专家缓存，启用 GPU PLE 及 HTP 词表投影。每轮重启服务，请求温度为零，提示缓存命中为零。六轮结束时专家缓存预算均为 3072 MiB。电池温度从 24.6 升至 32.1 °C，未主动恒温或锁频。首段时间从就绪服务收到客户端请求起计。[逐轮汇总](summary.json) · [完整对话及设备日志](chat/)

| 配置 | 两次解码（token/s） | 平均解码 | 平均预填充（token/s） | 平均首段（s） | 平均峰值 RSS（GiB） |
|---|---|---:|---:|---:|---:|
| 原 IQ | 6.201、6.219 | 6.210 | 8.80 | 26.60 | 7.63 |
| 两位 Q4_0 常驻 HTP，逐次建图 | 6.089、6.092 | 6.090 | 11.83 | 19.80 | 7.95 |
| 同样的 Q4_0 权重，复用单 token 图 | 6.179、6.247 | 6.213 | 10.79 | 22.14 | 8.20 |

四轮 Q4_0 的 64 步生成文本及两位专家每一步的命中序列相同；每轮第 3、18 层分别命中 53、38 次，逐项核对需求、跳读与回填。每个复用轮次只为每位专家分配一次单 token 图。根据命中时回调内部计时，按全部 64 个输出 token 摊销，原路径每步平均 2.059 ms，复用为 0.448 ms，减少 1.611 ms。这项计时含路由结果扫描、输入打包、专家执行、同步、输出及回填，未计入未命中回调和主图其余部分。当前修改对多个 token 的预填充仍使用相同的临时图路径，因此不能把表中预填充波动归因于单 token 复用。

同权重整图解码平均提高 2.01%，与原 IQ 的均值相差 0.003 token/s。每组仅两轮且使用一道题；当前复用组约 161 ms/token，达到 8 token/s 需降至 125 ms/token，缺口约 36 ms。两位专家的覆盖仅为 91/20,480（0.444%）。后续更有价值的整图实验是让覆盖更多层的 CPU 专家 gate/up 合并投影直接消费连续权重，先以已有 IQ2_S 两投影微基准为依据验证 8 层，测量实际读取与回填成本。[先前 CPU 合并投影测量](../SM8850-Qwen4-decode8/README.md)

## 复现

实验构建启用 Q4_ROUTED_EXPERIMENT 和 Q4_EXPERT_PROBES，将 qwen4-stream、bmoe-server、libbmoe-llama.so、q4-expert-probe 部署到独立目录；沿用上轮运行库、模型和 npu 目录，在本次独立目录的 weights 子目录放入六个按照层号和专家号命名的 Q4_0 切片。运行时 Q4_ROUTED_REUSE=1 只作用于实验专家的单 token 图。测试结束后已用两个开关 OFF 编译默认服务和启动器。

```powershell
$root = '/data/local/tmp/q4-reuse-uNxj1z'
$promptText = (Get-Content results/SM8850-Qwen4-demand/chinese-prompt.txt -Raw -Encoding utf8).TrimEnd()
python compare.py results/my-reuse/capture --root $root --capture-ranked-dir "$root/weights" --single-pass --cache-mib 3072 --tokens 64 --prompt $promptText
python tests/replay_dispatch.py $root results/my-reuse/replay.json
python compare.py results/my-reuse/chat --root $root --reuse-ranked-dir "$root/weights" --cache-mib 3072 --tokens 64 --prompt $promptText
python tests/summarize_dispatch_chat.py results/my-reuse/chat results/my-reuse/summary.json
```
