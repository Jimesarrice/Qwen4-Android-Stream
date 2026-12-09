# Qwen4 本地对话 APK

Android 10 及以上、arm64-v8a 的对话原型。App 内置同目录上层的 Qwen4-35B-A3B 流式引擎和 CPU、Hexagon 后端和 Adreno Vulkan 计算着色器。首次发消息时加载模型，在手机内通过随机本地端口与原生子进程通信。回复增量显示，对话记录保存在 App 内。停止生成或切到后台时释放推理进程，下次发送会重新加载模型。

## 安装

打开 App 即进入 Qwen4 聊天界面。首次使用请准备以下两片模型权重。

1. 下载 [v0.3.0 APK](https://github.com/Jimesarrice/Qwen4-Android-Stream/releases/download/v0.3.0/Qwen4-Stream-Chat-arm64.apk) 并安装，也可安装本目录构建生成的 `dist/Qwen4-Stream-Chat-arm64.apk`。
2. 准备上层 `model.json` 中的两片 Unsloth `UD-IQ2_M` GGUF，合计 26,612,994,336 字节。打开 App，点「导入 GGUF 分片」，可同时选择两个原始文件名的分片，也可逐个选。App 复制后校验 SHA-256，源文件和导入副本会占用各自的磁盘空间。
3. 两片就绪后输入消息并发送。「模型」菜单可选 CPU、NPU 输出投影或 GPU + NPU（实验）。0.2.0 增加了混合模式，Adreno 负责 PLE 投影，Hexagon 负责词表输出投影。NPU 初始化失败时，App 会切到 CPU。原型每次最多输出 256 token，按输入大小带入最近可容纳的完整轮次。

0.3.0 提供 128-token 微批选项。它允许同批更多输入 token 共享专家权重，原有混合模式仍使用 64。两者的上下文窗口均为 2,048 token。[真机性能对照](../results/SM8850-hybrid-batch/README.md)

已连接 ADB 时，也可以从工作区安装，打开 App 一次后执行脚本。脚本优先复制手机上原引擎的权重，其次使用电脑上层的 `models` 目录，两种路径均校验 SHA-256。

```powershell
$adb = 'D:\Program Files\Android\Sdk\platform-tools\adb.exe'
& $adb install -r .\dist\Qwen4-Stream-Chat-arm64.apk
& $adb shell am start -n dev.qwen4.streamchat/.ChatActivity
.\install-model.ps1
```

## 重建

在上层目录先执行 `build.ps1`。如果需要重建 Hexagon 二进制，也执行上层的 `build-hexagon.ps1`。随后在本目录执行 `build.ps1`。App 构建使用 JDK 11 以上、Python 3、Android SDK Platform 36 和 Build Tools 36.0.0，使用本机 Android debug keystore 签名供侧载。

## 真机验证

v0.3.0 已在 SM8850、Android 16 上覆盖安装验证。升级后从桌面打开及终止进程后冷启动均进入 Qwen4，可从「模型」选择 CPU、NPU 输出投影、64 或 128 token 的 GPU + NPU 微批，也可导入 GGUF。本次验证覆盖启动与设置。

0.2.0 在同一台手机上通过对话界面验证了混合模式。已有历史使请求超出 2,048 token 时，App 按引擎返回的超限错误移除本轮最早的一对历史消息后重试。实测最终输入为 2,038 token，耗时 228.9 秒完成预填充，问题 29 + 13 返回 `42`。本地聊天记录保留。[APK 真机记录](../results/SM8850-Adreno-QSA/apk-smoke.json)

0.1.1 在 Android 16、SM8850（25102RKBEC）上验证了 APK 内的 NPU 输出投影。选择「模型 → NPU 输出投影（实验）」后，算术题 `17 + 25` 返回 `42`。HTP0 报告 Hexagon v81 和 363.75 MiB 模型缓冲。单独的计时构建记录了 8 个 HVX 单元执行 `output.weight × result_norm`，算子记录见 [真机日志](../results/SM8850-apk-npu.log)。该测试验证驱动与投影计算，骁龙 8 Gen 2 和整机性能对照仍待实测。

0.1.0 的原生子进程无法解析厂商公开的 `libcdsprpc.so`。0.1.1 通过私有的 Android 绑定服务启动 NPU 推理，在 `:inference` 进程内从应用类加载器加载 JNI 服务库。这样 Hexagon 后端可以使用清单声明的厂商库。停止时解除绑定，服务退出并释放 HTP 会话。CPU 模式沿用独立的原生程序。

重现算子计时时，上层使用 `build.ps1 -ProfileApkNpu`，随后在本目录构建并安装 APK。普通构建关闭算子计时。

还验证了生成 1 至 30 的数字序列，以及点「停止」后按钮恢复可发送、原生推理进程退出。
