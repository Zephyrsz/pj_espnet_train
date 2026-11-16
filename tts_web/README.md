# TTS Snapshot 对照台

本机 CPU 试听：http://127.0.0.1:18765/ 。现在按「训练目录 → 快照」选择版本；A/B可各自选择目录，相同snapshot ID也不会串用模型。保留日语示例、固定seed参数、串行A/B、WAV/JSON下载和持久历史。

## 加载目录

页面展开「加载训练目录」，输入本机绝对路径；原始epoch缺少配置时，展开配套文件指定同次训练的config/tokens。现支持完整manifest模型包目录、含versions/data/versions的项目目录，以及config.yaml/train.yaml + Nepoch.pth/milestones目录。点击刷新发现新快照。

当前：`local` 有100k/200k/282k/337k/573k及573k精简版；`jsut-downloaded`只读挂载`../checkpoints/versions`五个包；`jsut-milestone`显式配置挂载`../checkpoints/500epoch.pth`。三者是同一次训练的不同文件入口，并非不同训练。没有580k本地包，没有自动远程下载。

```sh
cd /Users/rgwei/pj/pj_my/pj_espnet_train
tts_web/.venv/bin/python tts_web/cli.py mount --path /absolute/another-training \
  --id another-run --label '另一轮训练'
tts_web/.venv/bin/python tts_web/cli.py experiments
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  tts_web/.venv/bin/python tts_web/cli.py serve --port 18765 --threads 2
```

只监听127.0.0.1。前台Ctrl-C停止。后台服务状态与日志在`.runtime/server.json`、`.runtime/server.log`；停止前核对PID命令确属本项目。同一数据目录只运行一个服务，合成忙时返回409。切换模型含加载与预热，页面与合成耗时分开展示。

## 模块与存储

共享实现已移至同级`checkpoint_tools/`：下载清单、校验、冻结、精简、目录catalog。`tts_web`负责HTTP/推理/UI；迁移项目需同时携带两个目录。

```text
checkpoint_tools/                # 核心与工具，不依赖前端
  README.md docs/handbook.md      # 文件要求、下载/续训/精简详细说明
tts_web/
  cli.py engine.py server.py web/
  data/versions/                 # 兼容旧模型库，版本不可覆盖
  data/experiments.json           # 目录登记，绝对路径
  data/source_cache/              # 裸epoch按内容哈希冻结，仅所选版本
  data/runs/<run-id>/             # 全部音频与参数，历史不被切换目录删除
  resources/                     # 本地日语词典
```

模型包只读挂载不复制权重；裸epoch首次合成会复制冻结选中版本。迁机需更新目录路径。缓存与历史暂无自动清理，删除前先备份；原训练文件不被修改。

## 环境

已有`.venv`：Python3.12.11、torch/torchaudio2.11.0、NumPy2.5.4、ESPnet commit `b5b372ab9e065caf8b4f5ee14436b59ca3f28766`。环境与完整依赖锁见`runtime.json`、`requirements-cpu.lock.txt`。

```sh
uv python install 3.12.11
uv venv --python 3.12.11 tts_web/.venv
uv pip install --python tts_web/.venv/bin/python -r tts_web/requirements-cpu.lock.txt
uv pip check --python tts_web/.venv/bin/python
```

OpenJTalk词典已保存在`resources/open_jtalk_dic_utf_8-1.11`，许可与哈希随目录保存；`OPEN_JTALK_DICT_DIR`可显式覆盖。安装依赖需要网络，当前本机推理无需Thor或网络下载词典。目前支持ESPnet TTS/VITS及固定版本的精简格式；其他架构/语种需确认依赖与适配。

## 模型工具与验证

[checkpoint操作手册](../checkpoint_tools/docs/handbook.md)包含：Thor位置与下载命令、model/config/tokens/manifest要求、epoch封装、训练恢复区别、精简命令、多实验API。

573k完整权重372,547,997字节，精简FP32为136,066,839字节，减少63.48%，保留33,975,197参数。它通过裁掉训练分支缩小体积，使用配套严格加载器；不是ONNX/量化版，不能续训。[精简说明](docs/573k-inference-export.md)。当前可直接选择完整与精简573k对照。

```sh
tts_web/.venv/bin/python -m unittest discover -s checkpoint_tools/tests -v
tts_web/.venv/bin/python -m unittest discover -s tts_web/tests -v
node --check tts_web/web/app.js
# 停止浏览器合成后，可执行真实浮点/WAV一致性验证：
tts_web/.venv/bin/python tts_web/verify_inference_export.py --output /tmp/equivalence.json
```

[2026-11-14验收](../checkpoint_tools/reports/2026-11-14/verification.md)。RTF为本机合成耗时除以音频长度，低于1表示该样例快于实时；不包括加载/预热，不代表iPhone/Core ML/ANE性能，也不替代人工自然度与读音验收。

## HTTP

`GET /api/experiments`返回目录与可用性；`POST /api/experiments`登记本机目录（必须同Origin JSON）。`GET /api/models?experiment=ID`查询快照；`POST /api/synthesize`传`experiment/version/text`及参数。省略experiment兼容local。`GET /api/health`、`GET /api/runs`、`GET /api/runs/<id>`、`GET /api/runs/<id>/audio`保持有效。

后台缓存按实验、版本、model/config/token哈希及格式区分，只驻留一个模型；合成元数据记录实验、权重与配置哈希。旧历史没有实验字段时显示本地模型库。目录加载不执行SSH，HTTP未提供下载/删除操作。

## 页面精简工具

展开「生成精简模型」，选择已加载训练目录中的一个完整快照（或使用A当前快照/输入单独模型包路径），即可在同级新增`<原id>-infer-fp32/`。可修改输出目录名，禁止覆盖已有目录。完成后自动刷新并选中A原版/B精简版；同一目录9条生成后即为10条。

需完整manifest模型包；裸epoch先用checkpoint_tools prepare封装。`POST /api/compact`复用同一精简实现，CPU合成与导出互斥，来源及限制见[操作手册第8节](../checkpoint_tools/docs/handbook.md#8-在页面生成精简版2026-11-15)。
