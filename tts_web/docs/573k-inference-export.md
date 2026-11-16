# 573k FP32 推理权重精简与对照验证

实施日期：2026-11-08。来源为本地 `jsut-573k`，没有重新训练或联系远端。

## 产出

| 项目 | 原始 573k | 精简推理 FP32 |
| --- | ---: | ---: |
| 版本 ID | jsut-573k | jsut-573k-infer-fp32 |
| model.pth 字节数 | 372,547,997 | 136,066,839 |
| 十进制 MB | 372.55 | 136.07 |
| MiB | 355.29 | 129.76 |
| 网络参数数 | 92,987,422 | 33,975,197 |
| 权重精度 | FP32 | FP32 |

文件减少 **63.48%**。权重路径：`tts_web/data/versions/jsut-573k-infer-fp32/model.pth`。原始权重保留。新包中的 `config.yaml`、`tokens.txt` 与原版 SHA-256 相同。

`model.pth` 是纯 tensor state_dict；配置、词表和来源元数据保存于旁边的文件，权重中没有优化器状态、训练进度或打包的 Python 模型对象。原始 pth 本来也属于权重 state_dict，本次进一步移除了与普通文本推理无关的网络。

## 删除范围

- 判别器 `tts.discriminator`。
- 语音后验编码器 `tts.generator.posterior_encoder`。
- 训练 mel 损失的状态缓冲，以及无须保留的训练损失模块。
- 随机时长预测器的 `post_pre`、`post_dds`、`post_proj`、`post_flows` 和无参数的 `log_flow`。
- 时长预测器 `flows[1]`：固定 ESPnet 提交的 inverse 路径显式跳过此分支；运行时用无参数 Identity 保留其索引位置。

保留文本编码器、推理时长分支、主 Flow、波形解码器。所有保留的 FP32 张量数值不变；没有量化、转 FP16、蒸馏或更改推理网络运算。

此格式固定为 `espnet-vits-text-inference-fp32-v1`，对应 ESPnet commit `b5b372ab9e065caf8b4f5ee14436b59ca3f28766`。专用加载器依据 manifest 的 weights_format 裁剪模块树后 **strict=True** 加载；缺少任何所需张量或未知格式都会报错。不能把它直接交给期望完整训练 state_dict 的普通 ESPnet 加载命令。

## 一致性测试

`verify_inference_export.py` 对原版和精简版分别严格加载，在同一本机 CPU、2 线程运行 4 组文本：日常短句、日期数字、外来语、零噪声短句。使用 seed 777 / 42 / 2026 / 7，语速 1.0 / 1.2 / 0.85，以及不同噪声参数。

4/4 组均满足：

- 原始 FP32 波形逐元素精确相同，最大绝对误差 0。
- 时长预测精确相同。
- 持久化 PCM16 WAV 逐字节相同。

真实参数量来自加载后的 `model.parameters()`，原始 state_dict 还包含 mel 损失等缓冲，因此其 tensor 元素数与参数量略有差异。

测试和哈希报告：`reports/2026-11-08/inference-export.json`、`reports/2026-11-08/inference-equivalence.json`。生成的 8 份音频已保存到 `data/runs`，可在试听历史中播放。

精确相同的结论限于本次同 CPU/同软件栈及已测试输入，不是跨平台位级一致性承诺。

## 页面操作与复现

页面：http://127.0.0.1:18765/ 。A 选择「573k · 本次固定快照」，B 选择「573k · 精简推理 FP32」，保持同参数并点击生成 A/B 对照。

导出命令（ID 已存在时拒绝覆盖）：

```sh
cd /Users/rgwei/pj/pj_my/pj_espnet_train
tts_web/.venv/bin/python tts_web/export_inference.py
# 后续用新的目标 ID 导出，或仅复核已有版本：
tts_web/.venv/bin/python tts_web/verify_inference_export.py
```

## 部署边界

这是去掉训练分支的 FP32 推理版，仍需要配置、词表、日语前端和 ESPnet 运行时。它不包含判别器和后验网络，不能恢复原训练、直接继续完整 VITS 微调或进行 teacher-forcing；这些用途应使用原始快照或训练恢复 checkpoint。

常驻模型参数减少，但当前兼容加载器仍先按原配置构造完整 ESPnet 模型，然后移除训练模块并加载精简权重；初始化瞬时内存峰值和依赖体积尚未优化。实际波形生成运算基本相同，不应将磁盘缩小 63.48% 理解为合成加速 63.48%。后续可单独构建轻量推理网络，再评测量化或 ONNX/Core ML。

## HTTP 与页面复核

重启后的本机 HTTP 服务已真实合成原版与精简版 A/B，返回的两个 WAV 逐字节一致；精简版播放控件已验证。界面证据见 `reports/2026-11-08/inference-ab-page.png`，请求结果见 `inference-http-verification.json`。21 项测试、Python 编译、JS 语法及依赖兼容性检查通过。
