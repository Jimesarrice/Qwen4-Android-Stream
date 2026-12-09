# MiniCPM-V 4.7 35B-A3B 异构解码实测

SM8850、Adreno 840、Hexagon v81、Android 16，16 GB 级单机。测试使用 MobiInfer Android v0.4.7 的 Q2_K 稠密权重、流式专家和 DSpark，输入均为文本。工程入口可通过 `--prefetch-workers 4` 调节 CPU 异步专家读取并发。省略参数时使用上游配置，本机日志显示默认 8 个预取线程。按需 I/O 的线程数在两种情况下均为 8。[运行入口](../../minicpm-htp/run.py) · [逐轮数据和后端日志摘录](trials.json)

## 正式入口复测

每道题依次跑 8、4、4、8 个预取线程，每轮使用官方 JNI、新进程、相同提示和权重。下表为每种配置两轮的算术均值。代码输入 35 token，中文输入 40 token，均实际生成 128 token，上下文容量 2048，预算 12700 MB。代码使用草稿长度 3、预取深度 8，中文使用草稿长度 2、预取深度 12。每轮提示缓存命中为 0，未清除系统文件缓存。首段时间取自 Java 客户端，从提交提示到首个非空文本片段，不含模型加载。解码用引擎输出 token 数除以引擎记录的解码时间。

| 提示 | 预取线程 | 预填充 token/s | 解码 token/s | 首段 s | 相对同题默认解码 |
|---|---:|---:|---:|---:|---:|
| Python 二分查找 | 8 | 20.75 | 22.44 | 1.716 | 基线 |
| Python 二分查找 | 4 | 20.84 | 22.76 | 1.708 | +1.43% |
| 中文解释量化 | 8 | 18.74 | 14.52 | 2.172 | 基线 |
| 中文解释量化 | 4 | 18.85 | 15.06 | 2.157 | +3.70% |

全部 34 次成功对照中，每道题的输出文本 SHA-256 一致。代码接受 90/108 个草稿 token，中文接受 54/145 个。较低的草稿接受率限制了中文样例每次验证可摊销的工作量。各配置只用两道短提示，未控制设备温度和时钟，绝对速度在实验时段间也有变化。同组的交错对照适合估算本机收益。[上次同题测量](../SM8850-MiniCPM47-HTP/REPORT.md)

## GPU 分配与草稿耗时

独立编译的实验 JNI 在同一进程中保留 HTP 主模型和 CPU 异步预取，通过 OpenCL 将草稿块权重放在 Adreno。基线、全部五层 GPU、仅末层 GPU、4 线程预取、HVX 行阈值 4 各跑两次，第二遍反序。各列为同一实验 JNI 下的算术均值。

| 配置 | 代码解码 token/s | 中文解码 token/s | 中文 73 轮草稿生成累计 ms |
|---|---:|---:|---:|
| HTP 草稿，CPU 预取 8 | 24.59 | 15.60 | 950 |
| HTP 草稿，CPU 预取 4 | 24.87 | 16.17 | 957 |
| 草稿末层 GPU，其余 HTP 优先，CPU 预取 8 | 21.02 | 13.41 | 1562 |
| 草稿五层 GPU，CPU 预取 8 | 16.62 | 9.85 | 3963 |
| HTP 草稿，HVX 行阈值 4，CPU 预取 8 | 23.98 | 15.42 | 975 |

两种 GPU 分配都记录到了成功提交的 OpenCL 矩阵乘。草稿生成和主模型验证存在数据依赖，GPU 草稿增加的耗时出现在解码关键路径上。本轮未采集硬件时间线，无法量化 CPU、GPU、HTP 的同时执行比例，或把差额分解为计算、拷贝和同步。单独把主模型输出投影放到 GPU 时，两道题都在执行 `result_output` 矩阵乘后触发 Hexagon 的 `htp_kparams_solve` 断言，退出码 134，未产生有效解码速度。

另一次单轮筛选中，将预取线程减至 2、启用合并读、或在温度 0 时加 top_k=1，中文解码分别为 11.97、14.52、16.21 token/s。代码分别为 23.94、23.54、23.63。合并读和 top_k=1 均搭配 4 个预取线程。top_k=1 的中文读数与普通 4 线程接近，未作为正式入口优化。GPU 实验只用于独立 ADB 运行，聊天 APK 的性能未在本轮测量。

## 复现

在已部署权重及官方 JNI 的设备上，从仓库根目录运行下列命令。去掉最后一个参数及其值可复测基线。两道原始提示和按轮计时见 [trials.json](trials.json)。

```powershell
python minicpm-htp/run.py run "请用中文分三点向高中生解释，为什么手机在本地运行大语言模型时需要量化，以及量化会怎样影响速度和回答质量。" --tokens 128 --profile draft2 --budget 12700 --prefetch-workers 4
```

GPU 实验需要 Windows、Git、JDK、Android SDK 36、NDK 27.0.12077973、上游 v0.4.7 源码、同版 APK 解出的 arm64-v8a 运行库，以及 Khronos OpenCL-Headers v2024.10.24 的头文件根目录。以下路径变量对应这些本地输入。构建脚本在临时目录应用补丁，生成资产写入指定输出目录。设备需已完成正式入口的 `install`。[GPU 调度补丁](../../minicpm-htp/experiments/draft-opencl.patch) · [构建脚本](../../minicpm-htp/experiments/build_draft.py) · [真机入口](../../minicpm-htp/experiments/run_draft.py)

```powershell
$adb = Join-Path $sdk 'platform-tools/adb.exe'
& $adb pull /vendor/lib64/libOpenCL.so ./libOpenCL.so
python minicpm-htp/experiments/build_draft.py --source $source --libs $libs --sdk $sdk --ndk $ndk --headers $headers --opencl-lib ./libOpenCL.so --out ./hybrid-build
$sample = (Get-Content -Encoding utf8 -Raw results/SM8850-MiniCPM47-hybrid/trials.json | ConvertFrom-Json).cases.zh.prompt
python minicpm-htp/experiments/run_draft.py --build ./hybrid-build --adb $adb --profile draft2 --placement last $sample
```

`--placement htp`、`last`、`full` 分别对应实验 JNI 基线、草稿末层和草稿五层 GPU。运行脚本将实验模块推送到独立目录。三组均使用设备上的同一份权重。首次推理前的模型加载与 OpenCL 初始化时间不计入解码。
