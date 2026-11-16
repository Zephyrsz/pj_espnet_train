# 本地与 Thor 文件对比

核对日期：2026-11-08。远端原件保持在 `remote/`，本地工作副本没有被覆盖。

逐文件源码/环境/上游对比：27 项，结果 {'same': 23, 'different': 4}。完整哈希和绝对路径见 [local-comparison.json](evidence/local-comparison.json)。

| 归档原件（本目录相对路径） | 本地对应文件 | 结果 |
| --- | --- | --- |
| `remote/recipe/pipeline.py` | `jp_tts/jsut_basic5000/pipeline.py` | same |
| `remote/recipe/run.sh` | `jp_tts/jsut_basic5000/run.sh` | same |
| `remote/recipe/README.md` | `jp_tts/jsut_basic5000/README.md` | different |
| `remote/recipe/pipeline_lib.py` | `jp_tts/jsut_basic5000/pipeline_lib.py` | same |
| `remote/recipe/deploy.py` | `jp_tts/jsut_basic5000/deploy.py` | same |
| `remote/recipe/PLAN.md` | `jp_tts/jsut_basic5000/PLAN.md` | different |
| `remote/recipe/prepare_data.py` | `jp_tts/jsut_basic5000/prepare_data.py` | same |
| `remote/recipe/launch.sh` | `jp_tts/jsut_basic5000/launch.sh` | same |
| `remote/recipe/tests/test_pipeline.py` | `jp_tts/jsut_basic5000/tests/test_pipeline.py` | same |
| `remote/environment_scripts/activate.sh` | `jp_tts/environment/activate.sh` | same |
| `remote/environment_scripts/vits_cuda_smoke.py` | `jp_tts/environment/vits_cuda_smoke.py` | same |
| `remote/environment_scripts/verify_environment.py` | `jp_tts/environment/verify_environment.py` | same |
| `remote/environment_scripts/validate_environment.sh` | `jp_tts/environment/validate_environment.sh` | same |
| `remote/environment_scripts/prepare_smoke_config.py` | `jp_tts/environment/prepare_smoke_config.py` | same |
| `remote/environment_scripts/run_jsut_smoke.sh` | `jp_tts/environment/run_jsut_smoke.sh` | different |
| `remote/environment_scripts/synthesize_smoke.py` | `jp_tts/environment/synthesize_smoke.py` | same |
| `remote/environment_scripts/bootstrap_thor.sh` | `jp_tts/environment/bootstrap_thor.sh` | different |
| `remote/environment_scripts/prepare_jsut_smoke.py` | `jp_tts/environment/prepare_jsut_smoke.py` | same |
| `remote/environment_scripts/inspect_smoke_checkpoint.py` | `jp_tts/environment/inspect_smoke_checkpoint.py` | same |
| `remote/environment_scripts/repair_vendor_wheel_tag.py` | `jp_tts/environment/repair_vendor_wheel_tag.py` | same |
| `remote/upstream/egs2/jsut/tts1/conf/tuning/train_vits.yaml` | `/Users/rgwei/pj/pj_open/espnet/egs2/jsut/tts1/conf/tuning/train_vits.yaml` | same |
| `remote/upstream/pyproject.toml` | `/Users/rgwei/pj/pj_open/espnet/pyproject.toml` | same |
| `remote/upstream/setup.cfg` | `/Users/rgwei/pj/pj_open/espnet/setup.cfg` | same |
| `remote/upstream/LICENSE` | `/Users/rgwei/pj/pj_open/espnet/LICENSE` | same |
| `remote/upstream/espnet2/train/trainer.py` | `/Users/rgwei/pj/pj_open/espnet/espnet2/train/trainer.py` | same |
| `remote/upstream/espnet2/train/gan_trainer.py` | `/Users/rgwei/pj/pj_open/espnet/espnet2/train/gan_trainer.py` | same |
| `remote/upstream/espnet2/gan_tts/vits/monotonic_align/setup.py` | `/Users/rgwei/pj/pj_open/espnet/espnet2/gan_tts/vits/monotonic_align/setup.py` | same |

四项差异的含义：本地 README/PLAN 补充了运行记录（PLAN 本次又增加停止归档入口）；本地 bootstrap 增加 NLTK 资源预下载；本地 smoke 脚本增加已存在 checkpoint 时跳过首轮训练的保护。正式训练核心脚本、数据准备脚本和测试均与远端一致。

## 训练契约与权重

冻结配方、dataset/manifest/tokens、上游模板共 7 项哈希核验：全部一致。
本地外部 ESPnet checkout `/Users/rgwei/pj/pj_open/espnet` 的 commit 为 `b5b372ab9e065caf8b4f5ee14436b59ca3f28766`。本项目根目录没有 `espnet/`；迁移时必须另外获取完整源码，归档的 `remote/upstream/` 只是核对摘录。

本地五个试听版本及 500epoch 共 31 个文件均已重算 SHA-256；远端有对应哈希的文件匹配结果：True。
五个试听版本的冻结 experiment 配置和词表均与本次训练契约一致。逐项解析实际 `config.yaml`，差异仅为 `max_epoch` 和 `resume`：100k/200k/282k 目标为 290，337k 为 340，573k 为 580，当前训练段为 600；试听包 resume 为 false，当前为 true。模型/前端参数相同。完整差异见 JSON。
`checkpoints/checkpoint.tar.gz` 已读取文件目录，含完整 `checkpoint.pth`：False。它是试听版本集合，文件目录见 [local-package-members.json](evidence/local-package-members.json)。
本地查找完整训练 checkpoint 的结果：`[]`。未找到时不能声称本地已具备完整断点恢复备份。

## 本地目录的职责与文档优先级

| 本地位置 | 职责与使用方式 |
| --- | --- |
| `jp_tts/jsut_basic5000/` | 正式从零训练配方；以本次归档实际配置与契约校对后迁移 |
| `jp_tts/environment/` | Thor 环境构建及历史 smoke 配方；其中预训练 JSUT 85-token 测试不属于当前 46-token 正式实验 |
| `jp_tts/training-plan.md`、`refer.md` | 早期调研/CPU 方向规划；不能替代实际实验配置 |
| `jp_tts/TRAINING_CONFIGURATION.md` | 09:43 时点的配置说明；最新停止点以本次 592 epoch 归档为准 |
| `jp_tts/checkpoint_eval/` | 远端 HTTP 试听服务；不属于恢复训练的必需依赖 |
| `tts_web/` | 本地 CPU 试听/A-B/历史服务；训练迁移不复制其虚拟环境，不混用训练依赖 |
| `checkpoints/` | 已下载的试听模型与 500epoch 权重；不是原训练目录的完整备份 |
| 本目录 `remote/experiment/train.yaml`、`experiment.json` | 本次训练参数与不可变契约的原件，优先于历史设计文字 |

源码有差异时保留两份，文本 unified diff 在 `evidence/diffs/`（仅有差异时生成）；不要用本地较新脚本直接覆盖仍引用旧哈希的训练契约。
