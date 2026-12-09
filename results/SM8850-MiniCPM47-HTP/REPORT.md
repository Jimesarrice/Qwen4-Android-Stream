# MiniCPM-V 4.7 35B-A3B 的 Hexagon 专家流式解码

2026-12-08，SM8850 / Hexagon v81，Android 16，16 GB 级单机。以下为项目 ADB 入口调用 MobiInfer-Android v0.4.7 JNI 后端的实测。Q2_K、40 层分块专家、HTP 计算、LES 预取及 DSpark 草稿一起组成这条路径。默认草稿长度为 3。原有聊天 APK 使用 IQ3_XS 和 BigMoeOnEdge。两条路径的权重、打包、存储位置和运行时均有差别。[旧基线](../SM8850-MiniCPM47-perf/REPORT.md) · [上游版本](https://github.com/IPADS-SAI/Mobiinfer-Android/releases/tag/v0.4.7)

| 提示和输出 | 输入 / 输出 token | 预算 MB | 预填充 token/s | 解码 token/s | 首段 s | 原始记录 |
|---|---:|---:|---:|---:|---:|---|
| 短提示列数，两轮均值 | 36 / 48 | 10000 | 21.38 | 24.63 | 1.70 | [1](short-1.json) · [2](short-2.json) |
| 较长提示列数，两轮均值 | 424 / 48 | 10000 | 52.78 | 24.48 | 8.05 | [1](long-1.json) · [2](long-2.json) |
| Python 二分查找，两轮均值 | 35 / 128 | 12700 | 21.67 | 24.13 | 1.64 | [1](code-d3.json) · [2](code-d3-repeat.json) |
| 完整二分查找，模型自行结束 | 35 / 234 | 12700 | 20.94 | 25.79 | 1.69 | [完整输出](code-d3-complete.json) |
| 相同完整代码，用部署后的默认入口 | 35 / 234 | 10000 | 20.71 | 23.32 | 1.70 | [完整输出](code-entry.json) |
| 中文解释量化，两轮均值 | 40 / 128 | 10000 | 19.35 | 13.72 | 2.08 | [1](zh-1.json) · [2](zh-2.json) |
| 相同中文解释，草稿 2、预取 12，两轮均值 | 40 / 128 | 12700 | 19.39 | 15.57 | 2.09 | [1](zh-pf12d2.json) · [项目入口复测](zh-draft2-entry.json) |
| 相同中文解释，输出延长，默认草稿 | 40 / 512 | 12700 | 19.40 | 16.31 | 2.10 | [原始记录](zh-d3-512.json) |
| 英译中，模型自行结束 | 76 / 43 | 12700 | 29.17 | 13.30 | 2.62 | [完整译文](translate-d3.json) |

上下文配置 2048 token，每轮重启运行时。首段从模型就绪、提交提示开始计时。速度取引擎报告的实际提交 token 数与解码耗时，前缀缓存均为 0。短时单机样本未测热稳态。完整代码中的二分查找函数经空列表、单元素、首项、末项和查找失败五组输入验证。128-token 输出截断在函数体中。测试覆盖文本，Q2 对通用任务质量和图像性能需另行评估。

## 哪些改动有收益

在 12700 MB 预算和同一短提示下，关闭草稿为 14.61 token/s，开启 DSpark 后为 24.67 token/s，接受 34/36 个草稿 token。代码样例接受 90/108，生成完整代码时为 171/192。中文解释在默认草稿长度 3 下只接受 59/201，开启后为 14.53 token/s，关闭为 15.19 token/s。不同设置的文本也可能有差异，原始记录保留完整返回内容。[列数关](short-b127-nospec.json) · [列数开](short-b127-d3.json) · [中文关](zh-b127-nospec.json) · [中文开](zh-b127-d3.json)

中文样例独立比较了草稿长度 1/3/5、Q8 草稿、缓冲读及预取深度。相同 12700 MB 预算下，草稿 2、预取 12 达到 15.57 token/s，两轮一致。Q8 草稿在长度 3 时为 14.13，缓冲读在长度 3 时为 13.60。保留默认长度 3 用于列数和代码，另提供显式 `draft2` 配置；未使用提示词识别来选择后端。[长度 1](zh-b127-d1.json) · [长度 5](zh-b127-d5.json) · [Q8](zh-q8-d3.json) · [缓冲读](zh-buf-d3.json)

## 复测

Windows、Python 3.11+、JDK、Android SDK platform 36 / build-tools 36.0.0、已连接的 v81 手机。下列命令在仓库根目录执行。安装入口提取固定 SHA-256 的上游 APK 中的运行库，在本机构建桥接程序，并逐项核验 43 个模型文件（12,085,731,803 字节）在电脑和手机上的 SHA-256。权重及上游运行库在本地部署。可通过 `--sdk` 指定 SDK 路径。[部署与运行入口](../../minicpm-htp/run.py) · [模型清单](../../minicpm-htp/weights.json)

```powershell
python minicpm-htp/run.py install
python minicpm-htp/run.py run "Write a Python function that performs binary search on a sorted list. Include a short docstring and a test example." --tokens 512 --budget 12700
python minicpm-htp/run.py run "请用中文分三点向高中生解释，为什么手机在本地运行大语言模型时需要量化，以及量化会怎样影响速度和回答质量。" --tokens 128 --profile draft2
```

默认入口预算为 10000 MB，`draft2` 默认 12700 MB。该数值是上游初始化缓存时使用的十进制预算。每次命令提交一个提示，流式打印文本，结束时输出计时 JSON。测试机已部署，可以直接运行后两条命令。两个配置分别将运行日志和含回答的 `benchmark.jsonl` 写在设备端对应的 `dense/` 目录下。

后续在同一设备对比了 CPU 专家预取线程数及 Adreno 草稿层分配，见[异构解码实测](../SM8850-MiniCPM47-hybrid/REPORT.md)。
