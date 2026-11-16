# Checkpoint 下载、封装、精简与多实验对比手册

更新：2026-11-14。以下命令均在项目根目录执行，Python 为 `tts_web/.venv/bin/python`。本次仅使用已下载到本机的文件，没有远程下载或改变 Thor 的训练。

## 1. 权重、快照与恢复训练的区别

当前模型从随机初始化训练，`model.pth` / `Nepoch.pth` 是 PyTorch 格式，通常保存 `state_dict`（张量字典）。文件扩展名不能证明内部内容；应按训练程序的保存逻辑和实际加载结果确认。**没有定期生成的原始 ONNX**；ONNX 是后续推理导出格式。

| 产出物 | 当前用途 | 能否继续训练 |
| --- | --- | --- |
| 实验目录 `Nepoch.pth`、`milestones/Nepoch.pth` | 完整网络权重，固定某个完成 epoch，可评估或作初始化 | 可作微调/重新起步的初始化；不包含优化器等，无法单独精确续跑 |
| 实验目录 `checkpoint.pth` | 完整训练恢复状态；当前训练包含模型、两个优化器/调度器及训练进度等 | 配合原配置、数据和环境按 ESPnet resume 恢复 |
| 试听包 `versions/<id>/model.pth` | 上述某次权重的封装副本，附配置、词表和来源 | 完整版可以作初始化；单靠试听包无法精确恢复训练 |
| 精简版 `model.pth` | 移除了训练分支的文本推理权重 | 不支持训练或 teacher forcing |
| `config.yaml`、`tokens.txt` | 构建网络、文字处理及 token ID 映射 | 推理与训练均需保持匹配 |

`milestones` 是权重留档目录，不是另一种格式。把它复制到名为 checkpoint 的目录不会产生优化器状态。恢复 573k 的精确训练状态需要当时对应的完整训练 checkpoint；仅有573epoch权重可以初始化新训练，但学习率、优化器动量和步数需要重新决定。不要覆盖正在训练的 `checkpoint.pth`。

本次训练 `num_iters_per_epoch=1000`，故500epoch按配置推算为500k、573epoch为573k。扫描器显式标记 `steps_derived`，不把此规则用于所有实验，也不将其声称为读取到的精确优化器更新次数。

## 2. 试听至少需要哪些文件

推荐以整个版本目录为单位下载：

```text
versions/<snapshot-id>/
  model.pth           # 该版本独有的权重
  config.yaml         # 同一次训练的冻结配置；token_list 推荐内嵌
  tokens.txt          # 顺序和内容必须匹配训练
  manifest.json       # 版本身份 + 各文件 SHA-256
  experiment.json     # 推荐：训练配置、数据/G2P/源码契约
  environment.json    # 推荐：Python/PyTorch/ESPnet 环境
  provenance.json     # 可选：来源、父版本、导出格式
  export.json         # 精简版：裁剪统计、限制
```

模型运行最少需要权重、配置和词表；**本工具的完整包挂载还要求 manifest**。裸 epoch 没有 manifest 时用 `prepare` 或原始训练目录挂载自动冻结。下载清单包含 manifest 以及其 `files` 声明的所有文件；这些元数据已被声明时不能漏下，否则校验失败。

同一实验不同 epoch 的网络配置和词表通常相同，权重不同。不同实验不可随意复用配置/词表；不同格式的完整/精简版不能用同一个权重哈希。`experiment.json` 内的原始训练路径可用于溯源，实际推理使用版本包内的冻结 `config.yaml`。仅严格加载成功也不能证明词表的语义顺序正确，仍需确认来源。

manifest 的 `id` 必须与文件夹一致。`files` 是文件名到小写 SHA-256 的映射，必须含 `model.pth/config.yaml/tokens.txt`，禁止路径穿越。推荐保存 `label/epoch/steps/experiment/espnet_commit/source_model/source_sha256/weights_format/sample_rate/g2p/token_count`。自动冻结会补来源、哈希、epoch和配置推算步数；无法从裸权重得知的信息不会伪造。

## 3. Thor 文件位置与手动下载

已知的历史训练及试听目录（不是本次远程实时检查）：

```text
/app/jp_tts_tr/exp/jsut_basic5000_vits_prosody_v1/
  Nepoch.pth
  milestones/Nepoch.pth
  checkpoint.pth
/app/jp_tts_tr/services/checkpoint_eval/data/versions/jsut-573k/
  model.pth config.yaml tokens.txt manifest.json experiment.json environment.json
```

对应本机：

```text
/Users/rgwei/pj/pj_my/pj_espnet_train/checkpoints/versions/jsut-573k/
/Users/rgwei/pj/pj_my/pj_espnet_train/checkpoints/500epoch.pth
```

当前本机下载包有100k、200k、282k、337k、573k。580k不在当前已下载列表。不要根据本文推断远端最新epoch或 `milestones` 下当前保留哪些文件。

手动方式示例，`thor` 替换成你的 SSH 配置别名；先下载到独立新目录，校验后再挂载：

```sh
mkdir -p checkpoints/incoming-thor
rsync -av --progress thor:/app/jp_tts_tr/services/checkpoint_eval/data/versions/jsut-573k \
  checkpoints/incoming-thor/
tts_web/.venv/bin/python -m checkpoint_tools verify --path checkpoints/incoming-thor
```

工具方式适合可在源机器运行本包时：先将小体积工具代码部署到源机器，使用其现有 Python/PyYAML；在**源机器**生成清单，再只取清单到本机：

```sh
# Thor 上，在包含 checkpoint_tools 包的目录执行：
python3 -m checkpoint_tools download-plan \
  --path /app/jp_tts_tr/services/checkpoint_eval/data/versions \
  --versions jsut-573k --output /tmp/jsut-573k-download.json
# 本机：
scp thor:/tmp/jsut-573k-download.json checkpoints/jsut-573k-download.json
# 审阅清单后显式下载，destination 必须不存在：
tts_web/.venv/bin/python -m checkpoint_tools download \
  --plan checkpoints/jsut-573k-download.json --ssh-host thor \
  --destination checkpoints/download-573k-new
```

清单与文件应来自可信训练服务器。清单的绝对 `remote` 路径不能换成猜测路径。下载使用 SSH cat、逐文件校验大小/哈希，全部成功后发布新目录；失败清除暂存、不覆盖旧版本。当前无自动断点续传，超大包手动 rsync 更合适。下载器没有 HTTP 自动拉取入口。本次验收只用了本地模拟传输测试，未实际下载远程模型。

## 4. 原始 epoch 变成独立试听包

本机 `checkpoints/500epoch.pth` 的配置不在相邻目录，因此显式绑定当前同一JSUT实验的573k配置；该配置内嵌46个tokens：

```sh
tts_web/.venv/bin/python -m checkpoint_tools scan --path checkpoints \
  --config tts_web/data/versions/jsut-573k/config.yaml
# 需要独立可搬运的副本时才执行，会额外复制约373MB：
tts_web/.venv/bin/python -m checkpoint_tools prepare --path checkpoints \
  --config tts_web/data/versions/jsut-573k/config.yaml --version epoch-500 \
  --output-root checkpoints/jsut-prepared --id jsut-500k \
  --label '500k · 原始完整权重' \
  --espnet-commit b5b372ab9e065caf8b4f5ee14436b59ca3f28766
```

`--espnet-commit` 是已核实的来源声明，工具不能根据张量反推出源码提交。缺少内嵌词表时提供 `--tokens /同实验/tokens.txt`。有外部 token 路径的配置会冻结为内嵌列表；哈希变化正常，原文件不变。

原始训练目录自动扫描根目录和 `milestones/` 的严格 `Nepoch.pth` 文件名；跳过权重软链接、`latest.pth` 和恢复用 `checkpoint.pth`。同epoch多文件哈希冲突会报错。请只挂载已完成写入的训练快照；正在写的文件变更时检查会失败，应待训练保存完成后刷新。

## 5. 精简工具与当前573k结果

**原来的372.55MB已经是完整网络权重，不是压缩包或优化器容器。** 体积下降来自删除文本合成不走的子网络，不是再去掉优化器。保留文本编码器、逆向 Flow、时长推理和波形生成，移除判别器、后验编码器、损失模块和时长训练分支。

| 573k | 字节数 | 参数量 |
| --- | ---: | ---: |
| 完整 FP32 | 372,547,997 | 92,987,422 |
| 文本推理 FP32 | 136,066,839 | 33,975,197 |

减少约63.48%。参数精度不变，不是INT8、FP16或ONNX。文件仍是纯 tensor `state_dict`，**必须使用配套精简加载器**：根据 `weights_format=espnet-vits-text-inference-fp32-v1` 裁网络后 `strict=True` 加载。不能直接交给未适配的ESPnet默认完整网络，也不支持训练恢复。

```sh
# 示例会生成新的不可覆盖版本；已有 jsut-573k-infer-fp32 无需重复导出
tts_web/.venv/bin/python -m checkpoint_tools compact --data-root tts_web/data \
  --source jsut-573k --id jsut-573k-infer-fp32-copy --label '573k · 精简验证副本'
# 固定seed，验证原始浮点波形、时长与PCM16 WAV：
tts_web/.venv/bin/python tts_web/verify_inference_export.py \
  --data-root tts_web/data --output /tmp/inference-equivalence.json
```

精简器仅允许已核实的固定ESPnet提交和当前VITS权重键结构；未知key/非FP32会报错，不会 `strict=False` 跳过。未来不同架构先增加适配和真实一致性验证；体积更小不等于推理按比例变快。原版仍需保留，精简版是派生产物。旧精简命令 `tts_web/export_inference.py` 只是兼容包装，共享实现位于本目录。

## 6. 多训练目录动态对比

支持三种入口：模型包父目录 `versions/`、含 `data/versions` 的项目目录、以及带配置的原始训练目录。优先识别模型包；目录同时有 `versions/` 和裸epoch时，用显式 `--config` 选择裸epoch。

```sh
tts_web/.venv/bin/python tts_web/cli.py mount --path checkpoints/versions \
  --id jsut-downloaded --label 'JSUT · 下载原始快照'
tts_web/.venv/bin/python tts_web/cli.py mount --path checkpoints \
  --id jsut-milestone --label 'JSUT · 原始 epoch' \
  --config tts_web/data/versions/jsut-573k/config.yaml
tts_web/.venv/bin/python tts_web/cli.py experiments
```

也可在页面「加载训练目录」输入绝对路径和可选配套文件。加载成功后A/B选中该目录，各自选择快照；可分别切到不同目录比较实验，点击刷新发现新快照。目录路径是**运行HTTP服务的本机文件路径**。没有后台定时下载，外部训练写入完成后主动刷新。

当前三个已配置目录：

| 实验ID | 来源 | 可选快照 |
| --- | --- | --- |
| local | tts_web/data/versions | 5个完整版本 + 573k精简版 |
| jsut-downloaded | checkpoints/versions | 5个已下载完整版本 |
| jsut-milestone | checkpoints + 显式573k配置 | epoch-500 |

这三个是同一次JSUT训练的不同存储入口，用于展示解耦能力，并非三次独立训练。未来另一训练直接登记另一目录，无需改前端或硬编码版本表。同名snapshot由 `(experiment_id, version)` 区分；缓存还包括model/config/token哈希，防止串用。

模型包只读零复制挂载；裸epoch在第一次合成时才将选中模型冻结到 `tts_web/data/source_cache/<experiment>/versions/<id>-<hash>/`，源目录不修改。`prepare` 是显式独立副本方式；二者按需求选一个，不必同时复制。源文件变更会生成新的内容缓存，旧缓存不自动清理。

登记保存在 `tts_web/data/experiments.json`；迁机后路径需要重新登记或在停服时更新。历史仍统一在 `data/runs/`，含实验、版本、model/config哈希、参数和WAV。旧历史无实验字段时显示本地模型库；不重写旧记录。A/B固定文本与seed，不同模型结构并不能保证随机数消耗路径相同，试听仍需人工评估。

## 7. 开发与接口

`checkpoint_tools`：registry / sources / catalog / prepare / compact / inference_weights / transfer。
`tts_web`：engine CPU推理、server HTTP、cli 本机管理、web UI；旧registry/inference_weights路径兼容导入，旧sync/import脚本改为显式参数通用包装，不再包含Thor连接逻辑或固定版本表。

新增接口：`GET /api/experiments`、`POST /api/experiments`（同Origin JSON的本机目录登记）、`GET /api/models?experiment=ID`。`POST /api/synthesize`增加可选 `experiment`；旧调用不传时使用local。现有health/runs/WAV/JSON路由继续有效。单服务单合成任务，忙时409；只监听127.0.0.1。

```sh
tts_web/.venv/bin/python -m unittest discover -s checkpoint_tools/tests -v
tts_web/.venv/bin/python -m unittest discover -s tts_web/tests -v
node --check tts_web/web/app.js
```

本工具不会判定自然度或识别错误，也不是手机运行时。JSUT日语前端依赖本地OpenJTalk词典；其他语种/不同ESPnet配置可能需要额外资源与后端适配。

## 8. 在页面生成精简版（2026-11-15）

展开「生成精简模型」，从「待精简快照」选择已加载目录中的一个完整版本，或点击「使用 A 的快照」。也可以输入单独模型包的绝对目录。预览会显示同级输出位置；默认新增`<原id>-infer-fp32/`，可修改「精简版目录名」。点击生成后自动刷新并选中A原版/B精简版。

例如目录内有9个完整快照，选择其中一个生成后会有10个可对比版本。源目录文件不改动；新目录包含`model.pth/config.yaml/tokens.txt/manifest.json/provenance.json/export.json`及存在的训练/环境元数据。已存在同名输出时返回409，不覆盖；更换目录名或直接在列表选择已有版本。

输入需是有manifest的完整单快照包，不能是包含多个epoch的上级目录、训练恢复`checkpoint.pth`或已精简权重。裸epoch先按第4节封装；目前精简器仍限固定ESPnet VITS FP32结构。网页填写的是服务所在本机路径，不是上传模型。导出与合成互斥，期间显示状态并禁用相关按钮。

接口：`POST /api/compact`，同Origin JSON，`{"path":"/absolute/versions/id","id":"optional-new-id"}`。成功201返回`destination/manifest/statistics/comparison`；后者包含A/B的`experiment/version`。若模型已生成而目录登记失败，会返回`catalog_warning`，可手动加载输出父目录，不需重新导出。
