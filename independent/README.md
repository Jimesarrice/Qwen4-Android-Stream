# qstream 自建 Android 推理引擎

## 当前交付

P8C75 源码包含 Q2_K 专家流式读取、自动内存选档、Q8 KV、QSA、分块预填充、Hexagon HVX/HMX 内核、DSP 常驻状态与 DFlash2 草稿验证。SM8850 / v81 是主要优化和实测平台。v73、v75、v79 有单独的兼容库及选项过滤，真实旧平台仍待验证。

[本轮实测报告](benchmarks/P8C75.md)记录了 24 GB SM8850 在 32K 窗口、12,861 token 长输入下的成绩。128 输出配对中，新策略平均解码 18.186 tok/s，原策略 15.178 tok/s。完整生成新策略为 17.486–17.921 tok/s。内容质量仍未通过验收，不能据输出一致推断任务正确。16 GB 设备本轮未成功加载，没有双机吞吐比较。

本次交付源码、构建脚本、测试及去标识性能数据，没有新 APK，也未更新根 `dist/` 二进制。仓库旧聊天 APK 使用独立运行时，不适用这些成绩。历史数据保留在 [BENCHMARKS.md](BENCHMARKS.md)。

## 代码结构

| 文件 | 作用 |
|---|---|
| `engine.cpp` | 推理主循环、状态提交、预填充、解码与诊断入口 |
| `platform-policy.h`、`platform.hpp` | 驱动探测、SoC 回退、库能力核对及旧平台过滤 |
| `block.hpp`、`memory-policy.hpp` | 专家缓存、读盘重叠与运行时内存预算 |
| `draft.hpp`、`draft-policy.hpp` | 草稿推理、接受统计与动态深度 |
| `experts.c`、`dsp-queue.inc` | DSP RPC、专家内核与持久工作队列 |
| `hmx-dense.*`、`moe-prefill.inc` | 稠密算子与 MoE 批量预填充 |
| `gqa-prefill*.inc`、`qsa-indexer.hpp` | GQA、QSA、Q8 KV 与异步预填充 |
| `gdn-prefill.inc`、`decode-htp.inc`、`dflash-htp.inc` | GDN、目标解码及草稿 DSP 路径 |
| `qwen4_codec.py` | 原生 BPE 分词和 UTF-8 流式输出 |
| `sampling.hpp`、`repetition.hpp` | 可选采样与重复检测，不代表质量问题已解决 |
| `run.py`、`prepare.py`、`bench.py`、`summarize.py` | 主机部署、索引生成、测速与汇总 |
| `tests/`、`integration/` | 主机检查与 Android 平台过滤示例 |

## 构建

使用具备 Bash 的 Linux 构建环境或已有工具链容器。发布前使用本地 `mobi-build:v0.5.3` 镜像离线验证。此镜像没有随仓库分发，用户需要自行准备已授权的 Qualcomm Hexagon SDK 和 Android NDK。

已测工具链为 Hexagon SDK 6.7.0.0、Hexagon Tools 19.0.04 和 Android NDK r29。SDK 与库保留各自条款，仓库不包含这些安装包。

```bash
export HEXAGON_SDK_ROOT=/opt/hexagon/6.7.0.0
export HEXAGON_TOOLS_ROOT="$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/19.0.04"
export ANDROID_NDK_ROOT=/opt/android-ndk-r29
bash build.sh
bash tests/run-host.sh
```

脚本以自身目录为源码根，可通过 `QSTREAM_BUILD_DIR` 指定独立输出目录。生成 `qstream`、打包与检查程序、`v73/v75/v79/v81/libqstream_skel.so` 及 `BUILD-SHA256SUMS`。默认 DSP 定义为 `QSTREAM_GQA_ASYNC=1` 和 `QSTREAM_GQA_UDMA_GATHER=1`，旧架构使用源码中的兼容门控。

主机测试需要 clang++ 和 Python 3，策略测试启用 ASan 与 UBSan，不访问模型或手机。脚本测试用最小分词器替身检查参数和 UTF-8 拼接，不替代真实词表回归或真机数值单测。

## 权重与运行

主机需要 Python 3.11+、Android platform-tools，以及依赖文件中的 Python 包。

```powershell
python -m pip install -r requirements.txt
adb devices -l
python run.py --help
```

设备需部署匹配的主干 GGUF、完整专家文件和可选草稿，主机需对应模型索引来源和原生 `tiktoken.model`。不能用通用 GGUF 替代已经打包的专家面板。专家布局由 `prepare.py` 中的 manifest 检查约束。模型文件和原始词表不随本仓库分发，适用发布方条款。

`run.py` 默认查找同级工作区 `models/mobi-qwen4-q2k`，可显式覆盖路径。

```powershell
python run.py "请用一句话解释二分查找。" --serial DEVICE_SERIAL --adb C:/Android/platform-tools/adb.exe --model C:/models/qwen4/models/qwen4-les-hexagon.gguf --tokenizer C:/models/qwen4/tiktoken.model --root /data/local/tmp/qwen4 --build-dir build --new 64
```

这是入口示例，不是性能表使用的完整配置。权重需事先部署。运行脚本将按设备选择 DSP 库，并为请求生成独立临时目录。

## P8C75 实验开关

在既有、已验证的长输入草稿配置上追加 `--draft-low-floor`，并保留 `--draft`、`--device-draft` 与 `--adapt-draft`。原生环境变量为 `QSTREAM_DRAFT_LOW_FLOOR=1`。主机 CLI 新开关有参数依赖检查，默认不传此变量。

- 仅 v81 且实际输入超过 1,024 token 生效。
- 初始自适应深度保持 3，4 轮接受统计后可降至 1，上限仍由 `--draft-steps` 决定。
- 不改变目标模型验证条件、专家 top-k 或权重。
- 旧平台在 native 层禁用该选项，短输入保留原策略。
- `QSTREAM_OMP_PHASES` 仍为默认关闭的探索功能，本轮没有证明其收益。

[环境快照](benchmarks/p8c75-environment.json)保留本轮完整任务的实验变量，路径已泛化。该快照用于审计原始测试配置，不会被 `run.py` 自动加载。它包含仅在已测 SM8850 上验证过的线程绑核与实验选项。换机时应先验证平台、数值和内存预算，不能假定同一组变量在所有芯片上有效。

精确私人输入没有公开。请用自己的合法文本通过 `prepare.py` 或 `run.py` 生成输入，并分别记录实际输入长度、窗口、输出数和质量结果。

## 平台与内存

| SoC | Hexagon 库 | 当前路径 |
|---|---|---|
| SM8550 | v73 | CPU 与 HVX 专家兼容路径 |
| SM8650 | v75 | CPU 与 HVX 专家兼容路径 |
| SM8750 | v79 | CPU 与 HVX 专家兼容路径 |
| SM8850 | v81 | 可选融合预填充及 DSP 解码路径 |

native 层查询驱动架构，必要时依据 SoC 属性回退，并核验加载库 ABI 和能力。`QSTREAM_COMPAT_ARCH` 仅供诊断选择不高于硬件的已支持架构。SM8850 上的降级加载成功不能证明旧设备固件和服务可用。

`--auto-memory` 按可用内存、Q8 KV 窗口和系统余量选择专家驻留。内存不足时允许拒绝加载，不会为了跑通测试降低安全余量。本轮 16 GB 设备即被保护拒绝。不要同时长期映射超过 Hexagon 虚拟地址空间的全部专家层。

## 验证与限制

本次发布验证包括四架构完整编译、主机策略内存检查、Python 语法和 CLI 参数测试、UTF-8 分片输出测试。没有新增手机性能复测，没有重新运行四大 DSP 数值单测或完整 Gradle 测试。Android 平台选择示例见 [integration](integration/README.md)，尚未接入仓库旧聊天 APK。

更多实验数据见[本轮逐项报告](benchmarks/P8C75.md)。禁止把不同输入、不同模型、不同窗口与不同计时口径的成绩直接合并为一组性能结论。

## 许可

项目原创部分遵循仓库根 [LICENSE](../LICENSE)。第三方依赖、SDK 和模型权重各自保留其授权，见[第三方声明](../dist/THIRD_PARTY_LICENSES.txt)。本次同步未变更许可证。
