# Jingshanghe 600000 可移植推理

用户用法见 [运行说明](RUNTIME.md)，模型结构、后续发布与 iPhone 迁移见 [方案文档](../docs/2026-11-24-jingshanghe-macos-pilot.md)。

## 本地网页和 API

在仓库根目录用 Node.js 22+ 启动（无需安装 npm 包或 Python 依赖）：

```sh
node portable_tts/server.mjs
```

打开 <http://127.0.0.1:8788>，输入日语、设置语速和种子，然后生成、播放或下载 WAV。默认使用 `dist/jingshanghe-macos/` 下已解压的运行时和模型。也可设置 `TTS_RUNTIME` 为原生可执行文件路径、`TTS_MODEL` 为模型目录、`PORT` 为端口。服务只接受本机连接，每次运行一个合成任务；音频返回后删除临时文件。当前版本每次请求调用原生命令行并加载模型。

```sh
curl http://127.0.0.1:8788/api/synthesize \
  -H 'Content-Type: application/json' \
  --data '{"text":"こんにちは。","speed":1,"seed":777}' \
  --output speech.wav

node --test portable_tts/server.test.mjs
```

## 从快照构建

以下命令在仓库根目录运行。开发侧需要已按 `tts_web/README.md` 配置的 `tts_web/.venv`，以及 Apple Silicon Mac 上的 Xcode Command Line Tools、CMake 和 uv。构建时需要下载依赖。

```sh
uv pip install --python tts_web/.venv/bin/python --target .runtime/portable-deps --no-deps \
  onnx==1.20.1 onnxruntime==1.24.4 protobuf==7.36.2 ml_dtypes==0.7.0 flatbuffers==25.12.19

SNAPSHOT=/Users/rgwei/pj/pj_audio/espnet_model/jingshanghe/jingshanghe-600000
OUT=dist/jingshanghe-macos
export PYTHONPATH=.runtime/portable-deps

tts_web/.venv/bin/python -m unittest portable_tts.test_export
tts_web/.venv/bin/python -m portable_tts.export_onnx \
  "${SNAPSHOT}-infer-fp32" "$OUT/jingshanghe-600000-onnx-fp32"
bash portable_tts/build_macos.sh "$OUT/runtime-macos-arm64"
tts_web/.venv/bin/python -m portable_tts.verify \
  "$SNAPSHOT" "${SNAPSHOT}-infer-fp32" "$OUT/jingshanghe-600000-onnx-fp32" "$OUT/validation" \
  --native "$OUT/runtime-macos-arm64/tts-synthesize" --offline-native

COPYFILE_DISABLE=1 tar -czf "$OUT/runtime-macos-arm64.tar.gz" -C "$OUT" runtime-macos-arm64
COPYFILE_DISABLE=1 tar -czf "$OUT/jingshanghe-600000-onnx-fp32.tar.gz" -C "$OUT" jingshanghe-600000-onnx-fp32
```

导出器和构建脚本不会覆盖已有目录。对照报告、固定噪声和 WAV 保存于 `validation/`，不放进发布归档。原生运行时逐文件检查大小和哈希，以及包 ID 与契约；本地完整性校验不证明包的发布者身份。包 ID 使用移除 `package_id` 后的 JSON，对象键按 ASCII 字节序排序、无空白和结尾换行，整数以十进制编码。
