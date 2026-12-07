# SM8850 上的 Qwen4 混合推理

设备为 25102RKBEC（Android 16、Adreno 840、Hexagon v81），模型为双分片 UD-IQ2_M。每组依次运行对照、实验、实验、对照，逐轮重启原生服务。上下文 2,048 token，专家缓存固定为 3,072 MiB，微批 64，CPU 和 I/O 均为 4 线程，温度参数为 0。保留 Android 文件页缓存，芯片频率由系统调节。首段和请求总时长均从服务就绪后发出请求开始计时。

| 对照实验 | 输入 / 输出 token | 预填充 token/s | 解码 token/s | 首段延迟 s | 请求总时长 s | 进程峰值 RSS GiB |
|---|---:|---:|---:|---:|---:|---:|
| 原 QSA，CPU PLE + HTP 输出 | 38 / 64 | 4.38 | 4.65 | 9.98 | 22.93 | 7.17 |
| 原 QSA，Adreno PLE + HTP 输出 | 38 / 64 | 4.95 | 4.90 | 10.94 | 21.95 | 7.40 |
| 原 QSA，CPU PLE + HTP 输出 | 138 / 64 | 6.95 | 5.25 | 20.17 | 32.23 | 8.13 |
| 短窗口因果掩码，Adreno PLE + HTP 输出 | 138 / 64 | 9.01 | 5.60 | 15.73 | 26.99 | 8.29 |

各项取同配置两轮的算术均值。每轮预填充吞吐用输入数除以引擎记录的预填充秒数；日志的秒数精度为 0.1。解码吞吐取引擎的 `answer:` 记录。RSS 为进程 VmHWM，整机 GPU/DSP 占用和功耗需另行测量。

38-token 实验仅改变 PLE 投影位置。GPU 两轮的解码分别为 6.1 和 3.7 token/s，波动覆盖对照组，平均首段延迟有所增加。[四轮原始数据](../SM8850-Adreno-PLE)

138-token 实验的提示跨三个微批。组合方案的平均预填充吞吐提高 29.5%，解码提高 6.7%，请求总时长缩短 16.3%。两组实验各自的四次生成文本逐字一致，均生成至 64-token 限制。两组使用不同提示，组合收益不能拆算为 QSA 的独立贡献。结果限于单机短时测试。

| 138-token 实验顺序 | 图节点 | 预填充 s | 解码 token/s | 请求总时长 s |
|---|---:|---:|---:|---:|
| [1 对照](1-npu-wide.json) | 5,355 | 20.0 | 5.2 | 32.488 |
| [2 混合](2-hybrid.json) | 4,975 | 16.5 | 5.5 | 28.235 |
| [3 混合](3-hybrid.json) | 4,975 | 14.3 | 5.7 | 25.736 |
| [4 对照](4-npu-wide.json) | 5,355 | 19.7 | 5.3 | 31.962 |

## 复测

在仓库根目录先通过 `device.ps1 install` 安装引擎与模型。以下 PowerShell 命令使用每轮独立的服务和新的输出目录。

```powershell
$adb = "$env:ANDROID_HOME/platform-tools/adb.exe"
python compare.py results/repeat-ple --hybrid --projection-only --cache-mib 3072 --tokens 64 --adb $adb
$prompt = ('The calibration sample has seven blue boxes and eleven white boxes. ' * 8) + 'Ignore the sample. Write the numbers from 1 to 20, separated by commas.'
python compare.py results/repeat-qsa --hybrid --cache-mib 3072 --tokens 64 --prompt $prompt --adb $adb
```

## APK 长输入烟测

同一台手机通过 v0.2.0 对话界面加载已有历史，超出上下文时自动缩短本次请求。成功一轮输入 2,038 token、输出 2 token，最终使用 2,040 / 2,048 token，算术回答为 `42`。预填充耗时 228.9 秒，约 8.90 token/s。该轮只输出两个 token，性能对照使用上表的 64-token 结果。[APK 日志](apk-smoke.json)

## 算子校验

一次独立的整模型诊断同时启用了 `Q4_GPU_VERIFY=1` 和 `GGML_HEXAGON_PROFILE=1`。Adreno 进行了 1-token 和 37-token 投影，抽查 7 和 259 个真实 BF16 投影结果，最大绝对误差分别为 1.19×10⁻⁷ 和 2.68×10⁻⁷。HTP0 在同一进程记录到 Q5_K 词表矩阵乘法和 8 个 HVX 单元的执行计时，生成结果为 `42`。本次剖析独立于上表计时。[双加速器执行记录](hardware-check.json)

[真机算子测试](../../tests/ple_gpu_probe.cpp) 使用可逐元素验证的 BF16 权重与输入，覆盖 1、3、4、5、38 和 64 token，包括四 token 分组的尾部和 key/value 两块输出的交界处。1,177,600 个输出均与参考值完全相等。[测试日志](ple-probe.log)

```powershell
& "$env:ANDROID_HOME/cmake/3.22.1/bin/cmake.exe" --build build-native --target q4-ple-probe
& $adb push build-native/bin/q4-ple-probe /data/local/tmp/qwen4-stream/
& $adb shell 'cd /data/local/tmp/qwen4-stream && chmod 755 q4-ple-probe && LD_LIBRARY_PATH=$PWD ./q4-ple-probe'
```
