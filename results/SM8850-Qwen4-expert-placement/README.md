# Qwen4 单专家 CPU 与 Hexagon 回放

2026-12-09，SM8850，Android 16，16 GB 级，Hexagon v81，CPU 4 线程。在项目的 UD-IQ2_M 权重上运行上次 138-token 提示，抓取第一个 128-token 微批的路由及真实 FFN 输入。第 0 层专家 227 命中 86 行，第 8 层专家 220 命中 103 行。每个微批共有 1024 个 top-8 路由。实验对每层选命中最多的专家，按真实行顺序取前 N 行，最大行数为该专家全部命中数。[原始提示](../SM8850-paired-demand/1-hybrid-128.json)

## 测量结果

单专家 gate、up、SwiGLU、down 作为一张图在所选后端执行，输出宽度为 2048。毫秒越低越好。驻留列包含激活写入、整图计算、同步及输出回读。重载列另含三段权重的主机文件读取、槽位初始化、上传及首次图执行时的排布转换。系统页缓存保留，文件读取计入主机向量分配；没有模拟闪存冷启动。每个 K 量化配置先预热一次，后交替做驻留和重载各四次，第二遍反转后端和宽度顺序；每格为八个样本的中位数。IQ 组另外按正反宽度运行。

| 层 | 命中行 | CPU IQ 驻留 | CPU K 驻留 | HTP K 驻留 | CPU IQ 重载 | CPU K 重载 | HTP K 重载 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 0.73 | 0.62 | 0.22 | 1.76 | 1.92 | 4.52 |
| 0 | 8 | 3.16 | 2.04 | 0.37 | 3.99 | 3.43 | 4.58 |
| 0 | 16 | 4.82 | 3.42 | 0.37 | 5.58 | 3.95 | 4.61 |
| 0 | 24 | 7.73 | 4.48 | 0.39 | 6.72 | 5.19 | 4.64 |
| 0 | 32 | 7.75 | 4.00 | 0.39 | 7.45 | 4.80 | 4.59 |
| 0 | 86 | 11.97 | 8.33 | 0.54 | 11.58 | 8.93 | 4.80 |
| 8 | 1 | 0.68 | 0.67 | 0.21 | 2.01 | 1.96 | 2.83 |
| 8 | 8 | 3.24 | 1.90 | 0.37 | 4.17 | 3.16 | 4.37 |
| 8 | 16 | 5.04 | 3.24 | 0.37 | 5.34 | 4.74 | 4.47 |
| 8 | 24 | 6.27 | 4.05 | 0.38 | 5.95 | 5.54 | 4.33 |
| 8 | 32 | 6.95 | 5.11 | 0.39 | 6.56 | 6.25 | 4.42 |
| 8 | 103 | 12.19 | 7.85 | 0.55 | 11.55 | 7.82 | 4.60 |

HTP 驻留相对同权重 CPU 在所有测试宽度都更快。单行重载时 CPU 的汇总中位数更低。16–32 行间存在按层、按轮波动，第 0 层 32 行两轮的胜负方向不同，不能把 32 行视为通用切换阈值。在这两个高命中专家的最大实测宽度，重载也能由 HTP 获益。按当前真实路由，第 0 层有 6 个专家各命中至少 32 行，覆盖 269/1024 次路由；第 8 层为 4 个，覆盖 298/1024。其余专家及另外 38 层的耗时尚未采样。

[K 量化逐次时间、单算子计时、路由直方图和 CPU/HTP 数值比较](replay.json) · [原有 IQ 格式 CPU 对照](iq-baseline.json) · [原始 BF16 权重参考](bf16-reference.json)

## 权重、数值和限制

K 权重从固定版本的原始 BF16 专家切片直接生成，两台计算后端使用同一份字节；gate/up 为 Q3_K，down 为第 0 层 Q5_K、第 8 层 Q4_K。IQ 对照直接从本地 GGUF 中提取相同逻辑专家，未重复量化。当前 HTP 对这两组原生 IQ gate 的算子能力查询均返回不支持。BF16 源版本、专家号和切片 SHA-256 已记录在 replay.json。采集路由的模型为原有 IQ 量化。[原始模型固定版本](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)

初次重载在已转换为 tiled 布局的张量上写入原始 K 块，层 0 的 2048 个输出均为 NaN。Hexagon 以张量状态识别是否需要重新排布。探针在上轮同步结束后用后端接口重新初始化闲置槽位，然后再写入原始块。在最终 K 量化的全部层、宽度和两轮顺序中，同一后端的重载与驻留输出逐值一致。两个后端的 K 输出互比，相对 L2 误差为 1.79%–2.46%，余弦相似度最低 0.99969。完整命中宽度对原 BF16 权重的 FP32 运算参考，K 权重输出的相对 L2 误差约 17.7%–20.3%。这是单专家未加路由权重的输出误差，整模型精度与生成质量待测。

此处是聚集好输入后的单专家微基准。没有计入整层 gather/scatter、top-8 加权合并、其他专家竞争、实际缓存淘汰及与主模型的同步。单算子分段计时包含各自的提交与同步，不能相加代替整图耗时。建议下一项端到端实验只对两层的高复用专家设置小容量 HTP 槽池，保持其他路由走 CPU，分别测“所有槽位已驻留”和“真实逐出/重装”，再决定扩展范围。此次未更改默认放置或 APK。

## 复现

在已运行过项目混合后端的设备上建独立目录 /data/local/tmp/q4-expert-dec09，放入现有 qwen4-stream、运行库与 npu 目录。先用 build.ps1 配置 build-native，随后仅为诊断构建启用 Q4_EXPERT_PROBES。用 NDK 对应版本的 cmake，示例如下。

```powershell
cmake -S ../AndroidAIHarness/references/BigMoeOnEdge -B build-native -DQ4_EXPERT_PROBES=ON
cmake --build build-native --target bmoe-server q4-expert-probe
adb push build-native/bin/bmoe-server /data/local/tmp/q4-expert-dec09/libbmoe-server.so
adb push build-native/bin/q4-expert-probe /data/local/tmp/q4-expert-dec09/
adb shell chmod 755 /data/local/tmp/q4-expert-dec09/libbmoe-server.so /data/local/tmp/q4-expert-dec09/q4-expert-probe
```

从该目录启动该构建的 qwen4-stream，使用已部署的 Qwen4 首分片和 --hybrid，设置 LD_LIBRARY_PATH、Q4_ROUTE_CAPTURE 为该目录，Q4_HYBRID_UBATCH=128、Q4_CACHE_CAP_MIB=3072。服务就绪后用上文原始提示调用一次，停止测试服务，拉取 layer0.ids、layer0.f32、layer8.ids、layer8.f32 到 capture/。应当只有一个满 128 行的微批，以免后续微批覆盖样本。以下脚本需要 Python、NumPy，IQ 读取另用 Harness 对应的 gguf-py。将 adb 加入 PATH。

```powershell
python tests/prepare_expert_probe.py capture sample
adb push sample/. /data/local/tmp/q4-expert-dec09/
python tests/run_expert_probe.py results/my-expert-probe
$env:PYTHONPATH='../AndroidAIHarness/references/BigMoeOnEdge/third_party/llama.cpp/gguf-py'
python tests/probe_iq_baseline.py results/my-expert-probe models
python tests/check_expert_reference.py sample results/my-expert-probe/bf16-reference.json
cmake -S ../AndroidAIHarness/references/BigMoeOnEdge -B build-native -DQ4_EXPERT_PROBES=OFF
```
