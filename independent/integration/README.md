# Android 平台选择示例

`QstreamPlatform.kt` 和对应 JUnit 测试取自当前 Harness 工作区，保留原包名。它们展示 SoC 到 DSP 库版本的映射，以及旧平台环境选项过滤，可供 Android 集成参考。

这两个文件没有接入仓库旧 `android-app/` 的服务路径，也不构成完整 App 更新。没有随此次整理构建新 APK。移植时按目标 App 调整包名，将测试放入配置了 JUnit 4 的测试源集，并与 native 平台探测共同验证。native 实现仍会查询驱动、确认已加载库的 ABI、架构和能力。

SM8550 / SM8650 / SM8750 的映射分别为 v73 / v75 / v79，使用 CPU 与 HVX 专家兼容路径。SM8850 为 v81，可启用已实现的融合内核。当前没有真实旧平台设备，加载兼容检查仅在 SM8850 上完成。
