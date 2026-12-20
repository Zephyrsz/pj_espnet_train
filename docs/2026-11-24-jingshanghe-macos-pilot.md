# Jingshanghe 600000：macOS 首次落地

参照 [通用模型分发](2026-11-24-espnet-portable-tts-model-distribution.md) 和 AI Reader 仓库的《AI Reader 的 iPhone 离线 TTS 适配》（`docs/research/2026-11-23-espnet-coreml-tts-migration-plan.md`）。本阶段目标是 Apple Silicon 上，从受支持的日语文本生成 WAV，终端用户只需解压原生运行时与模型数据包。

| 路线 | 边界 |
| --- | --- |
| ONNX FP32 + 系统原生 CLI | 本次采用。桌面可复用张量契约；必须实测动态长度及原生前端 |
| Core ML 独立导出 | iOS 后续。复用两阶段推理定义、词表和验证向量；需验证 iOS 17 真机和动态张量兼容性 |
| 打包 Python 或 LibTorch | 会引入用户不需要的执行依赖，不采用 |

全量快照提供参考输出，精简 FP32 快照提供导出权重。先核验权重、配置、词表和精简包来源。发布标识以 `jingshanghe` 为稳定音色 ID，`600000` 为模型版本，`onnx-fp32` 为模型变体。

1. 构建侧冻结 ESPnet、PyTorch、OpenJTalk、词表。保留原始文本、规范化文本、token ID、参数、噪声和参考输出。两份快照用相同 CPU 和原始 ESPnet 路径比较。
2. 导出 opset 17 两张图。编码图输入无填充的 `token_ids[1,T]` (INT64)、`duration_noise[1,2,T]` (FP32)、`alpha[1]` (FP32)，输出 `mean[1,192,T]`、`logs[1,192,T]`、`durations[1,1,T]` (FP32)。长度由张量形状给出，时长为正整数值。原生程序以 `alpha=1/speed` 控制语速，检查时长上限，再按 token 时长展开均值和对数标准差。
3. 波形图输入展开后的 `mean[1,192,F]`、`logs[1,192,F]`、`latent_noise[1,192,F]` (FP32)，输出 `waveform[1,1,256*F]` (FP32)。两种噪声在送入图之前缩放。每句最多 512 tokens、2048 帧，超限明确拒绝。原始音频为 22,050 Hz 单声道，CLI 输出 PCM16 WAV。
4. 日语前端复现 jaconv 归一化、OpenJTalk 1.11 full-context label 到 ESPnet 韵律 token 的规则。词典、词表、模型及各自哈希随模型数据包，CLI、ONNX Runtime 和第三方声明随运行时包。用相同验证向量对照前端、时长、波形和 PCM。
5. 本地候选包只验完整性，公开分发前确认模型和训练语料的授权，补齐发布签名、macOS 签名与公证，以及新机器和最低系统验证。更新服务使用可信公钥验签、暂存、自检、原子切换，保留上一版。iPhone 使用独立 Core ML 构建，前端随 App，22.05→24 kHz 转换留在 AI Reader 适配层。

## 实测与交付

[用户运行说明](../portable_tts/RUNTIME.md)和[开发者复现步骤](../portable_tts/README.md)随仓库提供。归档、试听与验证输出在 `dist/jingshanghe-macos/`；其中 `validation/report.json` 记录每条输入的 token、时长、误差和性能，旁边保留原始参考 WAV、ONNX WAV、原生 WAV 及固定噪声。

| 验证项 | macOS 26.6.2，Apple M5 Max，CPU 2 线程 |
| --- | --- |
| 全量快照 vs 精简 FP32 快照 | 六条日语样例在同一 PyTorch 环境的时长和波形逐位一致 |
| ONNX FP32 vs 原始 ESPnet | 六条时长一致，波形最大绝对误差约 0.000082 |
| 原生命令行 vs 原始 ESPnet | 禁止网络、环境变量仅保留系统 PATH；规范化、token、时长及采样点数一致，PCM16 最大差值 3 个量化级 |
| 动态长度 | 音频 0.62–23.50 秒，最长样例使用 2024 帧，接近 2048 帧上限 |
| 速度和内存 | 样例合成耗时约为音频时长的 0.25–0.26 倍；最长样例进程峰值内存约 1.05 GiB |
| 拒绝路径 | 空白、超长文本、纯标点、未知契约、损坏词表均未写出 WAV |

性能为单次 CLI 采样。合成计时不含模型加载、文件校验和 WAV 落盘；端到端耗时另列于报告。最低系统 macOS 14 为构建目标，当前只有 26.6.2 实测。音质评估仍需人工听测；Linux、Intel Mac、中文和 iPhone 不在这次验收内。

## 下一阶段

复用两阶段推理定义与现有向量，从 PyTorch 分别导出 Core ML 图。先在 iOS 17 真机验证短句和长度变化，再定出每句的帧数与内存预算；Mac 的 2048 帧上限不能直接沿用到手机。AI Reader 接入时保留 VOICEVOX 路由，Core ML 结果由适配层重采样到 24 kHz。等真机离线行为、连续播放和版本回滚通过后，再考虑默认切换。
