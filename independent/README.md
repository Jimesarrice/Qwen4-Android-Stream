# qstream · Qwen4-35B-A3B 自建安卓引擎

这是一个独立的命令行引擎。主机分词并通过 ADB 传入 token ID，手机执行推理，主机逐段显示结果。每次调用新建会话。原有 [APK 和 HTTP 服务](../README.md) 仍使用另一套运行时和权重。

## SM8850 实测 · 2026-12-14 更新

两道短提示开启三步 DFlash2 草稿，平均解码分别为 **26.40 和 21.08 tok/s**。长输入使用 Q8 KV 并关闭草稿，实际输入 15,360 和 32,768 token 时，平均解码分别为 **8.02 和 7.40 tok/s**。查看[预填充速度与耗时](../README.md)和[测试配置及逐轮结果](BENCHMARKS.md)。

## 构建

以下 PowerShell 命令从本目录执行。需要 Docker、Python 3.11+ 和 Android platform-tools。工具链镜像提供 Android NDK、Hexagon SDK 和 FastRPC。构建脚本生成 arm64 主程序、专家打包工具、校验程序和四种 DSP 库。

~~~powershell
docker run --rm -v "${PWD}:/work" ghcr.io/snapdragon-toolchain/arm64-android:v0.8 bash /work/build.sh
python -m pip install tokenizers
python run.py --help
adb devices -l
~~~

[run.py](run.py) 按 SoC 选择 SM8550/v73、SM8650/v75、SM8750/v79 或 SM8850/v81。已有真机结果来自 SM8850。其他设备仍需验证固件、FastRPC 权限和内存余量。可用 `--adb`、`--serial` 和 `--build-dir` 指定工具、设备和构建目录。

## 准备权重并运行

单独准备 `fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q2k` 格式的主干、原始 tiled 专家包及兼容的 Qwen4 分词器。权重遵循各自的分发条款。默认主机目录如下，根目录的 `fetch_model.py` 下载的是聊天服务所用的双分片 GGUF。

~~~text
../models/
  mobi-qwen4-q2k/
    models/qwen4-les-hexagon.gguf
    experts-htp-tiled/manifest.json
    experts-htp-tiled/layer_000.bin ... layer_039.bin
  upstream/Qwen4-35B-A3B-meta/tokenizer-compat/tokenizer.json
~~~

先离线校验主干元数据和专家清单。两个内置提示的长度应为 84 和 77。换目录时，`--model` 指向主机 GGUF，`--tokenizer` 指向分词器，`--root` 指向手机模型目录。手机与主机必须使用同一份主干，请对照模型包的校验值核对文件。

~~~powershell
$bundle = "../models/mobi-qwen4-q2k"
$tokenizer = "../models/upstream/Qwen4-35B-A3B-meta/tokenizer-compat/tokenizer.json"
python prepare.py "$bundle/models/qwen4-les-hexagon.gguf" $tokenizer results/check
adb shell mkdir -p /data/local/tmp/mobiq4/qwen4/models
adb push "$bundle/models/qwen4-les-hexagon.gguf" /data/local/tmp/mobiq4/qwen4/models/
adb push "$bundle/experts-htp-tiled" /data/local/tmp/mobiq4/qwen4/
python run.py "用一句话解释二分查找。" --new 16 --profile
~~~

## 实验入口

- 短提示默认上限 2048 个已处理位置。启用 DFlash2 时同时传入 `--draft` 和 `--device-draft`，分别指定主机和手机上相同的草稿 GGUF。目标模型验证候选前缀并回滚未提交的 GDN、PLE 和 KV 状态。
- `python bench.py results/trial --repeat 3 --profile` 使用两道固定题，每题每次输出 128 个 token。目录必须是新目录。用 `python summarize.py results/trial --min-trials 3` 汇总。默认参数不会自动启用历史高性能配置。
- `python long_context.py results/input 15360` 生成固定长度的合成输入。运行时以 `--prompt-ids results/input/prompt-15360.ids --long-context --window 32768 --new 32 --q8-kv --q8-group` 替代问题文本。超过 2048 个已处理位置时仅支持目标模型。窗口容量与实际输入长度分开记录。
- 可选的 [qstream-pack](pack.cpp) 在手机端重排 Q2_K 位平面与缩放系数。传入原始专家目录和新的输出目录，另需约 11.1 GB 空间。完成后用 `--packed-experts` 指向手机输出目录。

长时间运行前请检查温度和可用内存。SM8850 可选 `--prefill-pacer --decode-pacer` 在层边界采样并等待降温，仍需独立监测设备。已知热中止和实验限制见[测试记录](BENCHMARKS.md)。原始日志和输出保留在本地。

## 源码导航

| 模块 | 文件 |
|---|---|
| 会话、模型索引、性能统计 | [engine.cpp](engine.cpp)、[prepare.py](prepare.py)、[summarize.py](summarize.py) |
| 分块预填充、专家缓存和读取 | [block.hpp](block.hpp)、[cache.hpp](cache.hpp)、[direct-experts.hpp](direct-experts.hpp) |
| DSP 接口、HVX 专家与 HMX 实验 | [qstream.idl](qstream.idl)、[experts.c](experts.c)、[hmx.c](hmx.c) |
| 投机解码和候选验证 | [draft.hpp](draft.hpp)、[candidate-block.hpp](candidate-block.hpp) |
| Q8 KV、Adreno 注意力和专家分流 | [gqa-q8.hpp](gqa-q8.hpp)、[gpu-gqa.hpp](gpu-gqa.hpp)、[gpu-experts.hpp](gpu-experts.hpp) |
