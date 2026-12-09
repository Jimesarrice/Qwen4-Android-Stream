# Qwen4 前八层 CPU 专家 gate/up 合并实测

## 检验对象

在 Qwen4-35B-A3B UD-IQ2_M 的第 0–7 层，把同一专家的 512 行 gate 和 512 行 up 按此顺序拼成 1024 行。每一行仍是原始 IQ2_S 量化块。CPU 可从连续缓存切片做一次 MUL_MAT_ID，通过两个视图交给原有的 SwiGLU；down 和其余层沿用原投影。服务端按合并后的专家 ID 和步长直接读取，数据就绪后释放相应的计算等待。预填充和解码都会使用这一布局。

转换逐字节比对 8 × 256 位专家的两段载荷，并核对两个分片内其他每个张量的名称、形状、量化类型及全部数据。两个输入分片的 SHA-256 与仓库 model.json 相符。生成的第一分片 903 个张量，第二分片 1 个，第二分片的 PLE 权重数据保持相同；两个文件的全局张量数均更新为 904。[转换脚本](../../tests/repack_gate_up.py) · [分片清单](layout.json)

上游流式加载器要求同一模型各层具有同一组投影。实验构建以 Q4_GATE_UP_EXPERIMENT 开关接受此布局：256 个专家、前八层为 down/合并 gate_up、之后至第 40 层为 down/gate/up（含文件内的 MTP 层）。原布局继续走上游加载逻辑。已在真机运行上游布局测试，另检验第 7/8 层边界和缺失投影的拒绝行为。[布局测试](layout-check.log)

## 测试条件

SM8850，Android 16，16 GB 级，Adreno PLE 和 HTP 词表投影。原模型和实验副本运行相同服务二进制。上下文 2048、微批 128、专家缓存启动预算 3072 MiB、解码和预填充各 4 线程，四个 I/O 线程、双波次读取。两道题独立比较，分别使用原、合并、合并、原的顺序。每轮重新装载服务，温度采样为电池传感器，未锁频或恒温，操作系统文件缓存保留。解码、预填充速度均取引擎计数；首段为就绪服务收到请求后，客户端收到首个文本片段的时间。模型装载时间另计。

## 结果

下表为每种设置两轮的解码原值与均值，预填充、首段均为两轮平均。每轮完整输出 64 token，提示缓存命中为零，结束时专家缓存预算均为 3072 MiB。逐轮核实第 0–7 层单 token 的 MUL_MAT_ID 和输入张量名，原 gate 投影输出 512 行，合并投影输出 1024 行。每道题四轮的可见输出逐字相同。[中文四轮](chinese/) · [英文四轮](english/) · [汇总数据](summary.json)

| 提示 | CPU 投影 | 解码两轮（token/s） | 平均解码 | 平均预填充（token/s） | 平均首段（s） | 平均峰值 RSS（GiB） |
|---|---|---:|---:|---:|---:|---:|
| 中文 229 token | 分开 | 6.215、6.147 | 6.181 | 10.43 | 22.48 | 7.01 |
| 中文 229 token | 合并 | 6.274、6.343 | 6.309 | 12.21 | 19.19 | 7.25 |
| 英文 295 token | 分开 | 5.542、5.593 | 5.567 | 11.27 | 26.69 | 7.20 |
| 英文 295 token | 合并 | 5.924、5.659 | 5.791 | 10.76 | 27.77 | 7.51 |

中文解码提高 2.07%，英文提高 4.02%。中文、英文的专家读取分别从 45.17 降到 45.11、从 52.96 降到 52.94 MiB/token。引擎记录的可见 I/O 等待分别从 13.87 降到 13.28、从 15.37 降到 13.53 ms/token。两题的预填充变化方向相反。电池温度在八轮中由 26.0 升至 36.5 °C，每条件只有两次，吞吐差值同时包含计算、调度、文件布局和设备状态的影响。由各组平均解码速度的倒数估计，合并方案离 8 token/s 的 125 ms/token 仍差约 34 ms（中文）和 48 ms（英文）。

上游两波读取先派发第一个存在的投影槽位。本次混合布局中，槽 0 是 down，槽 1 是先被乘法消费的 gate_up；保持本次权重不变，只交换这两项的派发优先级，可单独验证是否还能缩短可见等待。默认构建已关闭本实验并验证编译。手机上已回收本次临时双分片，重排后的模型保存在本机 build-native/gate-up-model/。

## 复现

在独立目录存放实验二进制、运行库和驱动，将原双分片放在 models/，由转换脚本生成的双分片放在 paired/。单独调用 CMake 构建可保留发布目录里的文件。以下使用项目既有 Android NDK 构建配置。

```powershell
python tests/repack_gate_up.py models build-native/my-gate-up-model
cmake -S ../AndroidAIHarness/references/BigMoeOnEdge -B build-native -DQ4_GATE_UP_EXPERIMENT=ON
cmake --build build-native --target bmoe-server qwen4-stream
$root = '/data/local/tmp/q4-gateup-Vu8Sar'
$zh = (Get-Content results/SM8850-Qwen4-demand/chinese-prompt.txt -Raw -Encoding utf8).TrimEnd()
$en = (Get-Content results/SM8850-Qwen4-demand/english/4-hybrid-128.json -Raw -Encoding utf8 | ConvertFrom-Json).prompt
python compare.py results/my-gate-up/chinese --root $root --gate-up --cache-mib 3072 --tokens 64 --prompt $zh
python compare.py results/my-gate-up/english --root $root --gate-up --cache-mib 3072 --tokens 64 --prompt $en
python tests/summarize_gate_up.py results/my-gate-up
```
