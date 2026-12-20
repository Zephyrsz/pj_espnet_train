# Jingshanghe 日语离线朗读

在 Apple Silicon Mac 上，将运行时和模型包解压到同一个目录。进入该目录后运行：

```sh
./runtime-macos-arm64/tts-synthesize ./jingshanghe-600000-onnx-fp32 \
  'こんにちは。今日はいい天気ですね。' ./sample.wav
afplay ./sample.wav
```

输出为 22,050 Hz 单声道 PCM16 WAV。可在输出路径后附加语速（0.7–1.3，默认 1.0）和种子（0–2147483647，默认 777）。相同种子在本运行时中用于重现结果；跨后端对照使用显式噪声。每句最多 200 字、512 tokens 和 2048 帧，较长段落请分句。

运行时自带 ONNX Runtime。解压后本地使用不需要网络、Python、PyTorch 或 ESPnet。该包为本地测试候选：已在 macOS 26.6.2 验证，构建目标为 macOS 14+，尚未在最低系统版本上验收。未做公开分发签名和公证。
