# Qwen4-35B-A3B 相邻专家读取真机对照

2026-12-08，Android 16，SM8850 / Adreno 840 / Hexagon v81。使用项目的双分片 UD-IQ2_M 权重、CPU 流式 top-8 专家、Adreno PLE 和 HTP 词表投影；主运行路径基于 Harness / BigMoeOnEdge。上下文容量 2048，处理线程与 I/O 通道各 4 个，启动专家缓存上限 3072 MiB。每轮重启服务，保留系统页缓存。采样温度 0，前缀缓存命中 0。相同提示的四轮均输出 32 token，回答与推理文本逐字一致。解码采用引擎事件，首段由客户端在模型就绪后计时。

| 轮次 | 配置 | 输入 token | 预填充 t/s | 解码 t/s | 首段 s | 预填充读取 MiB | 结束时缓存预算 MiB | 峰值 RSS GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [1](1-hybrid-128.json) | hybrid-128 | 138 | 7.77 | 5.43 | 18.13 | 6885.98 | 3067.02 | 8.04 |
| [2](2-hybrid-adjacent.json) | hybrid-adjacent | 138 | 7.72 | 4.84 | 18.25 | 6864.73 | 3072.00 | 8.57 |
| [3](3-hybrid-adjacent.json) | hybrid-adjacent | 138 | 8.43 | 5.32 | 16.68 | 6864.73 | 3021.99 | 8.63 |
| [4](4-hybrid-128.json) | hybrid-128 | 138 | 10.46 | 5.16 | 13.62 | 6885.98 | 3072.00 | 8.73 |
| 均值 | hybrid-128 | 138 | 9.12 | 5.30 | 15.87 | 6885.98 | 3069.51 | 8.38 |
| 均值 | hybrid-adjacent | 138 | 8.08 | 5.08 | 17.47 | 6864.73 | 3047.00 | 8.60 |

每个配置两轮，表中先逐轮计算吞吐再取均值。系统页缓存、频率和设备温度未锁定。读取字节是引擎统计的专家权重 I/O，未测 NAND 总线流量。

相邻读取两轮均出现 802816 字节配对请求。预填充读取量均值只减少 21.24 MiB，暴露的解码闪存等待从 17.66 增至 17.96 ms/token。默认逐段读取保留。短提示基线两轮预填充相差较大，此处无法把整个吞吐差额归因于配对。

## 复现

先在 Windows 仓库根目录用 `./build.ps1` 构建本地引擎并用 `./device.ps1 install` 部署。可执行下列命令重跑同一提示。ADB 需在 PATH 中，也可通过 `--adb` 指定。

```powershell
$promptText = (Get-Content -Raw -Encoding utf8 results/SM8850-paired-demand/1-hybrid-128.json | ConvertFrom-Json).prompt
python compare.py results/my-sm8850-paired-demand --adjacent --cache-mib 3072 --tokens 32 --prompt $promptText
```
