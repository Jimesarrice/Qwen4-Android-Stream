# Qwen4-35B-A3B 安卓流式推理

## qstream 真机性能 · 2026-12-14 更新

在 REDMI K90 Pro Max（SM8850，16 GB，Android 16）上，自建命令行引擎使用 DFlash2 草稿时，两道短提示的平均解码分别为 **26.40 和 21.08 tok/s**。8 次中有 7 次超过 20 tok/s，最低为 19.38 tok/s。长输入使用 Q8 KV，关闭草稿。

| 测试场景 | 实际输入 / 输出（token） | 完整轮次 | 平均预填充（tok/s） | 平均预填充耗时 | 平均解码（tok/s） |
|---|---:|---:|---:|---:|---:|
| 二分查找代码 | 84 / 128 | 4 | 44.59 | 1.89 秒 | **26.40** |
| 编译器原理 | 77 / 128 | 4 | 43.05 | 1.79 秒 | **21.08** |
| 32K 窗口，复用专家映射 | 15,360 / 32 | 2 | 34.79 | 441.51 秒 | **8.02** |
| 完整 32K 输入，四查询头共享 KV 扫描 | 32,768 / 32 | 3 | 28.72 | 1,141.29 秒 | **7.40** |

短提示于 12 月 13 日测试，长输入于 12 月 14 日测试。每轮首个输出 token 计入预填充，解码按其余 127 或 31 个 token 计。表中为各轮等权均值。32K 完整输入的三轮来自不同构建，均为未开启软件预取的对照。长输入使用合成文本，预填充耗时不含模型加载和 ADB 部署。

12 月 14 日的四线程短测中，16 行专家合批配合就绪优先调度和预读，两题预填充均速分别提高约 3.5% 和 4.0%。每题每配置仅两轮、每轮输出 8 个 token。后续 128-token 验证因温度过高停止，表中保留已完成的长输出成绩。详见[测试配置、逐轮数据与限制](independent/BENCHMARKS.md)。

## 选择运行方式

| 入口 | 权重 | 用途 |
|---|---|---|
| [自建引擎 qstream](independent/README.md) | Q2_K 分层专家、独立主干，可选 DFlash2 草稿 | 通过 ADB 运行，研究 Hexagon 专家调度、Q8 KV、分块预填充与投机解码 |
| [聊天 APK](android-app/README.md) 与根目录服务 | 双分片 UD-IQ2_M | 在手机上对话或用 HTTP 接入本地服务 |

两条路径独立构建。上表仅适用于 qstream 命令行引擎。下文介绍聊天服务，仓库中的 `dist/` 保留此前发布的预编译版本。复测最新服务源码中的专家调度与线程池改动前，请先执行 `.\build.ps1`。

## 安卓聊天服务

Android arm64 原生服务，目标是骁龙 8 Gen 2 及后续旗舰、标称 16 GB 或以上内存。`dist/arm64-v8a` 是已构建的设备端程序。服务在手机本机执行文本推理，通过 `127.0.0.1:18766/v1/chat/completions` 逐段返回 OpenAI 兼容 SSE。可用 ADB 启动独立服务，也可安装 [对话原型 APK](android-app/README.md)，由 App 在发送消息时运行引擎。

## 在本工作区运行

聊天服务早期的解码目标为 8 token/s（平均 125 ms/token）。测速分开记录预填充、首段和解码，启用原生 MTP 时，解码指标包含起草时间。[SM8850 路线验证](results/SM8850-Qwen4-decode8/README.md)

SM8850 真机上，实验构建使用 UD-IQ1_M 和整数归约内核，中文 229 token、英文 295 token 的提示分别测得平均解码 7.33 和 6.73 token/s。每次生成 64 token，每题每种配置两轮。发布 APK 使用 UD-IQ2_M，实验内核默认关闭。[低位宽对照](results/SM8850-Qwen4-low-quant/README.md) · [内核与整机实测](results/SM8850-Qwen4-iqdot/README.md)

已验证按专家混用原 IQ、全宽 Q4_0 和经过通道裁剪及权重校正的 Q4_0。两位专家常驻 Hexagon 的中文对照中，引擎解码均值为 5.81 token/s，同组原 IQ 为 5.96 token/s。[权重修改、误差与整机对照](results/SM8850-Qwen4-weight-variants/README.md)

Qwen4 混合模式新增可选的两层前瞻专家预取。启动设备进程前设置 `Q4_PREFETCH_EXPERTS=adaptive`，每层最多提前读一个预计缺失的专家；累计预取至少 128 个专家、实际复用率低于 25% 时，本会话停止预测和投机读取。默认关闭。服务完成事件记录预填充 I/O、等待、缓存管理耗时，以及投机读取量、完成数和实际复用数。用 `compare.py --prefetch`、`--adaptive`、`--adaptive-vs-off` 分别复测固定预取对关闭、自适应对固定、自适应对关闭。选择与 128 微批匹配的长提示，如前一轮样本。[测试提示](results/SM8850-hybrid-batch/short/1-hybrid-64.json)

Windows PowerShell 中进入本目录。首次运行请执行 `python fetch_model.py`，将两片 GGUF 权重下载并校验到 `models/`。随后可直接安装仓库中的预编译引擎。手机内置存储需有约 27 GB 以上可用空间。脚本从 `ANDROID_HOME` 或 `-Sdk` 获取 SDK 路径。

```powershell
.\device.ps1 install
.\device.ps1 plan
.\device.ps1 serve
```

最后一条占用当前终端。在另一个终端中运行以下命令，可由电脑发送请求并测量首段延迟。手机上的客户端可直接访问同一端口。需要停止时执行 `device.ps1 stop`。

```powershell
$adb = 'D:\Program Files\Android\Sdk\platform-tools\adb.exe'
& $adb forward tcp:18766 tcp:18766
python bench.py --prompt '只输出计算结果：17 加 25 等于几？' --tokens 12
& $adb forward --remove tcp:18766
.\device.ps1 stop
```

`GET /v1/models` 给出已加载模型的 ID。将推理接入手机上的 Harness 时，可以使用其 OpenAI 兼容供应商入口，Base URL 为 `http://127.0.0.1:18766/v1`。此版本的 2048 token 上下文适用于短文本对话，大型 agent 系统提示可能超过窗口。此次验收直接调用手机服务的 HTTP API。

## 权重和构建

采用用户指定的 ModelScope 仓库 `unsloth/Qwen4-35B-A3B-GGUF`，选择 `UD-IQ2_M`，第二分片包含 `IQ4_NL` 类型的 PLE 表。两片合计 26,612,994,336 字节。`model.json` 固定了仓库文件路径、修订号、字节数和 SHA-256。下载器按范围续传，校验完成后才将临时文件改名。使用 Python 3.11+、curl 和 Windows Android SDK 的 NDK `27.0.12077973`、CMake `3.22.1`。

```powershell
python fetch_model.py
.\build.ps1 -Sdk 'D:\Program Files\Android\Sdk'
```

构建依赖同级 `AndroidAIHarness/references/BigMoeOnEdge` 及其 llama.cpp 子模块。可通过 `-Harness` 指向另一份相同源码。验证时使用 BigMoeOnEdge `d4d5c79a0bfe52eca15c2b382c4e27787178b79c` 和 llama.cpp `ac3098770cde1d495befaa7d1066076652190aa2`，以及本地 Harness 签入或工作树中已有的 Android 适配。NDK 目标为 `arm64-v8a`、API 29，按 CPU 能力加载对应后端。发布库、可执行文件和第三方许可证在 `dist/`。每次重建从这套源码生成服务端和计算库。

## 实现依据与取舍

| 已阅读的源码 | 本项目的实现 |
|---|---|
| Harness `engine/local/.../moe/MoeMemoryPlanner.kt` 和 `engine/bmoe/.../BmoeServerManager.kt` | 前者按层分配专家槽位，后者用独立原生进程从 GGUF 流式读取专家。本项目复用后者的 GGUF 读取器、路由钩子、CPU 后端和 SSE 服务。 |
| Strata `terminal/tools/qwen4_intake.py` | `engine.cpp` 用 GGUF 头校验 `qwen4exp`、40 个主干层、2048 隐藏维、256 个专家和 top-8 路由。按 `nextn_predict_layers` 区分主干与附带的预测层，检查两片序号、PLE 表名及张量文件边界。 |
| Strata `terminal/tools/strata_tokenizer.py` | 在独立构建里为 llama.cpp 增加 `qwen4` 分词类型，沿用 Qwen3.5 切分表达式并启用 `ignore_merges`。原版 Harness 真机加载这份权重会报 `unknown pre-tokenizer type: 'qwen4'`。 |
| Strata `engine/src/q4lite/q4_ple.cpp` 与 Harness `src/models/qwen4exp.cpp` | 保留 EOS 截断和 GGUF 中的 64 位哈希常量。图输入复用行索引缓冲，前驱窗口改用栈数组，三元哈希复用二元哈希。16 个 head 的行索引继续交给原来的量化行读取算子。 |
| BigMoeOnEdge `core/src/moe/{expert_stream_source,dense_weights,row_stream}.cpp` | 明确将 PLE 表 `per_layer_token_embd.weight` 留在文件映射中，按需访问并使用随机访问提示。真机识别出的普通词嵌入表另走 64 MiB 滑动窗口。专家缓存优先用于路由命中的权重，读线程和 FFN 计算可重叠。 |

启动时从 `/proc/meminfo` 读取 `MemAvailable`，扣除当前量化的稠密权重估算、2304 MiB 系统及计算余量和 64 MiB 行窗口，按 128 MiB 向下取整。专家缓存上限为 5120 MiB，低于引擎的 1500 MiB 门槛时切换为共享槽位。设置 4 个计算线程、4 个 I/O 通道和 16 token 预填充微批。缓存预算是启动估值，RSS 高水位和当前可用内存可因文件页缓存、其他应用及 Android 回收策略而波动。

运行范围为双分片文本 GGUF 和单会话。默认使用 CPU，在 Hexagon 实验模式下可将输出投影交给 HTP。Adreno 混合模式见下文。双分片内置的 Qwen4 MTP 草稿头已通过真机生成测试；`.strata` 原生量化、视觉和 Loop 适配器尚待验证。

## 复测

安装后停止现有服务，再执行下列命令。比较脚本对同一提示以 `temperature=0` 生成 32 个 token，按基线、优化、优化、基线顺序各启动独立进程，等待会话就绪，再计时。输出目录须为新目录。

```powershell
python compare.py results/my-device-run --adb 'D:\Program Files\Android\Sdk\platform-tools\adb.exe'
```

基线保持同一计算图、量化、上下文、微批和线程配置，使用共享专家槽位，关闭专家缓存和显式行窗口。两组都从 GGUF 按路由读取专家。`VmHWM` 是内核上报的整个进程峰值 RSS，包含映射文件页。读取量是引擎上报的读取字节数，物理闪存控制器的读量可能不同。

## SM8850 真机结果

设备型号 `25102RKBEC`，Android 16，`MemTotal=15363388 kB`，4 KiB 系统页，后端选中 `android_armv9.2_2`。以下四次使用同一份已校验的 `UD-IQ2_M`，每次启动新的服务进程。提示 38 token，输出 32 token，四次返回的文本完全相同。记录位于 `results/SM8850-ABBA/`。

| 顺序 | 配置 | 首个非空 SSE 片段（秒） | 引擎解码（token/s） | 解码专家读取（MiB） | 整个请求（秒） | 峰值 RSS（GiB） |
|---|---|---:|---:|---:|---:|---:|
| 1 | 共享槽位 | 5.84 | 3.3 | 12,008 | 15.32 | 8.14 |
| 2 | 5120 MiB 专家缓存 | 7.94 | 3.8 | 1,095 | 16.15 | 8.08 |
| 3 | 5120 MiB 专家缓存 | 12.31 | 4.4 | 1,050 | 18.80 | 8.26 |
| 4 | 共享槽位 | 5.56 | 3.5 | 12,008 | 14.34 | 8.23 |

这条短提示下，开启缓存后解码阶段的专家读取量约减少 91%，解码吞吐约提高 21%（两组各两次取均值）。首段输出较晚，32 token 请求的总耗时也较长。表中解码速度取自引擎日志，JSON 中的 `approx_stream_tok_s` 按客户端 SSE 到达时间估算。测试保留了 Android 文件页缓存，温度和时钟随系统调节。长输出、持续热负载和骁龙 8 Gen 2 实机仍待验证。

中文算术提示“只输出计算结果：17 加 25 等于几？”返回 `42`。另外，将同一 GGUF 的 5 组中英文、组合字符和 emoji 输入分别交给安卓分词器与 Strata `Tokenizer.from_gguf`，得到的 token ID 逐项一致。其中“俱乐部”覆盖 `ignore_merges` 会改变切分的情况。原始 ID 在 `results/tokenizer.json`。这些用例验证了短文本功能和分词修复，模型质量与各层 logits 的对齐尚未测量。

## Hexagon NPU 模式

在 SM8850 上，Qwen4 的输出矩阵 `output.weight` 为 Q5_K，形状是 2048 × 248320。每生成一个 token 都要使用这组权重。`--npu` 将输出权重显式放入 Hexagon 设备缓冲区，让调度器把词表投影及相邻可执行操作放到 HTP。其余主干、top-8 专家路由、缓存和 PLE 仍走原有 CPU 流式路径。`--npu-wide` 将预填充微批从 16 扩至 64，在有专家缓存时启用两阶段读取：先提交当前 FFN 最先需要的投影，I/O 线程读取期间再准备其余投影。较宽的批次会增加临时计算缓冲需求，两项设置的收益通过整套配置测量。

在本工作区的设备上可直接运行 `./device.ps1 npu` 或 `./device.ps1 npu-wide`；服务在前台运行。两种模式和 CPU 使用相同的 HTTP 地址与模型。切换前先在另一终端运行 `./device.ps1 stop`。新设备先运行 `./device.ps1 install`。

```powershell
# 从同一份 BigMoeOnEdge/llama.cpp 源码重新构建主程序、Hexagon 模块和 DSP 库
.\build.ps1
.\build-hexagon.ps1
.\device.ps1 install
.\device.ps1 npu-wide
```

`build-hexagon.ps1` 使用 Docker 的 Snapdragon 工具链镜像 `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`。发布目录 `dist/arm64-v8a/npu/` 包含 Android 主机模块和 v73、v75、v79、v81 DSP 库，同一构建环境生成；SM8850 实际选用了 v81。`serve` 保持 CPU 模式。开启 NPU 时服务会报告后端加载或 HTP 初始化错误。选择性输出卸载代码位于 `htp-output.inc`，通过 `qwen4.cmake` 编入私有构建目录中的会话源文件。

`results/npu-ops.log` 保存了启用硬件计时器的单独诊断请求。`HTP0 profile-op MUL_MAT` 明确给出 `output.weight × result_norm`、量化类型、HVX 核和 DSP 周期。输出权重使用 363.75 MiB HTP 缓冲；普通跑分关闭算子剖析。中文算术烟测生成 `42`。

```powershell
$adb = 'D:\Program Files\Android\Sdk\platform-tools\adb.exe'
python compare.py results/my-htp --adb $adb --npu
python compare.py results/my-htp-wide --adb $adb --wide
python compare.py results/my-end-to-end --adb $adb --combined --tokens 96 --prompt '用中文解释混合专家模型的路由、内存和延迟。'
```

### SM8850 的 NPU 对照实测

每组按 A、B、B、A 顺序运行，每次新建推理进程。表中各值为同组同配置两次的均值。请求从服务就绪后开始计时，首段指首个非空 SSE 片段，解码速度取引擎 `answer:` 记录。峰值 RSS 取服务进程的 `VmHWM`，DSP 与系统的额外内存占用需要单独测量。所有轮次均使用 5120 MiB 专家缓存。手机保留系统页缓存，由 Android 调节温度和频率。

| 同组对照 | 配置 | 解码（token/s） | 首段（秒） | 请求总耗时（秒） | 峰值 RSS（GiB） |
|---|---|---:|---:|---:|---:|
| 32 token，输出投影卸载 | 优化 CPU | 3.70 | 7.78 | 16.12 | 8.68 |
| 同上 | NPU | 4.20 | 9.47 | 16.87 | 8.56 |
| 32 token，微批与专家读取 | NPU | 4.30 | 7.13 | 14.39 | 8.24 |
| 同上 | NPU 宽批 | 5.10 | 10.84 | 16.32 | 8.60 |
| 96 token，CPU 与组合方案 | 优化 CPU | 4.60 | 9.23 | 29.68 | 8.68 |
| 同上 | NPU 宽批 | 5.10 | 8.72 | 26.86 | 8.72 |

32-token 短答中，单独卸载输出投影后，平均解码吞吐提高 13.5%，请求总耗时增加 0.76 秒。96-token 对照使用 44-token 提示，要求输出逗号分隔的数字序列。四轮均生成到 96-token 上限，文本逐字一致。宽批 NPU 的平均解码吞吐提高 10.9%，平均总耗时缩短 2.81 秒（9.5%）。引擎记录的解码阶段专家读取量从平均 2280 MiB 降至 1465 MiB。此组同时改变输出投影位置、微批大小和读取调度，无法单独量化三项改动各自的贡献。

四轮的总耗时依次为 CPU 29.53、NPU 宽批 30.35、NPU 宽批 23.38、CPU 29.83 秒。NPU 有一轮慢于两轮 CPU。三组对照中，每组返回的文本均一致。此结果覆盖单台 SM8850 的短提示及至多 96 个输出 token；长提示、持续发热、能耗与骁龙 8 Gen 2 的表现仍待实测。原始记录按表格顺序位于 `results/SM8850-HTP-ABBA/`、`results/SM8850-HTP-wide-ABBA/` 和 `results/SM8850-HTP-combined-96/`。

## Adreno、Hexagon 与 CPU 混合推理

在 App 的「模型」菜单选择「GPU + NPU」，或通过 ADB 执行 `./device.ps1 hybrid`。上下文为 2,048 token。常规混合模式的预填充微批为 64，可在 App 中另选 128-token 实验模式。命令行在手机端启动混合服务前设置 `Q4_HYBRID_UBATCH=128` 即可启用。较宽的计算图使用更多临时内存，启动器从可分配给专家缓存的预算中额外预留 512 MiB。服务继续按 top-8 路由在 CPU 上从 GGUF 读取专家，Hexagon 执行最终词表投影。[两种批宽的真机对照](results/SM8850-hybrid-batch/README.md)

这个量化版本的第 1 号块（按零起始编号）包含两组使用相同输入的 PLE 投影。Vulkan 计算着色器将 2,048 → 8,192 的 key 投影和 2,048 → 2,048 的 value 投影合并为一次调度，每组权重最多供四个 token 复用。GPU 缓存两组原始 BF16 权重（共 40 MiB），用 FP32 累加。CPU 继续按需从第二个 GGUF 分片读取 PLE 哈希行。驱动初始化失败时使用框架的原投影路径。日志中的 `q4-gpu: ... completed PLE` 表示 GPU 已执行且结果已读回。

此 GGUF 的 QSA 索引预算也是 2,048。在单序列因果文本推理且预算覆盖整个窗口时，所有可见池和尾部 token 都会入选。混合模式直接使用因果掩码，跳过索引器 KV 缓存、池评分和 top-k 选取。窗口大于预算时仍执行原索引算法。适配在构建时应用到 BigMoeOnEdge 所用 llama.cpp 的模型工厂、上下文创建和 Qwen4 计算图。着色器随 NDK 构建，由引擎直接调用系统 Vulkan。

```powershell
.\build.ps1
.\device.ps1 install
.\device.ps1 hybrid
# 先停止服务，再跑四轮对照
.\device.ps1 stop
python compare.py results/my-hybrid --hybrid --cache-mib 3072 --tokens 64 --adb "$env:ANDROID_HOME/platform-tools/adb.exe"
```

`--projection-only` 保留原 QSA 索引器，用于单独测量 GPU 投影。原始数据见 [PLE 投影对照](results/SM8850-Adreno-PLE) 和 [PLE 与短窗口 QSA 组合对照](results/SM8850-Adreno-QSA/README.md)。

Qwen4 工作区构建还可通过 `Q4_HYBRID_UBATCH=256` 试验较宽的预填充，通过 `Q4_ADJACENT_READ=1` 试验相邻专家的合并读取。两项可单独开启。真机逐轮数据、正确性检查和适用范围见[专家流式调度设计与实测](docs/streaming-engine-design.md)。

## 许可证

本项目新版本的原创部分采用 [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)，版权人为 Jimes（GitHub @Jimesarrice）。该许可对除 Anthropic, PBC 及其关联公司以外的主体授予 MIT 风格的使用、修改、再分发和商业使用等权利，并要求下游保留相同的排除条款；它是 source-available 许可，并非 OSI 批准的开源许可。此前按 Apache 2.0 及商用附加条款发布的版本与材料（包括提交 `ce05607`）继续适用当时的授权，本次变更不撤回已授予的权利。随附第三方组件保留各自的授权和版权声明，不属于本项目原创内容的 MITNC 授权范围，见 [第三方许可证](dist/THIRD_PARTY_LICENSES.txt)。GGUF 权重另行下载，适用模型发布方的条款。
