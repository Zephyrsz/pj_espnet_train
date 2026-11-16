# Checkpoint 工具与多实验试听设计

日期：2026-11-14。当前架构文档；实现与操作说明以本目录 README 为准。

## 范围与边界

用户要求整理 checkpoint 获取、文件组成、模型精简工具，并将现有 tts_web 解耦为按训练实验比较 snapshot 的本机 CPU 工具。保留当前 18765 服务入口、已有版本文件与试听历史；不自动下载远程大文件、不修改训练目录。继续支持当前固定 ESPnet 提交的 VITS 推理与精简格式，不声称支持任意 TTS 框架。

## 结构

- checkpoint_tools：独立 Python 包，承载不可变模型包 registry、manifest/SHA 校验、显式清单下载、ESPnet 原始训练目录扫描/冻结、VITS 推理权重精简和实验目录 catalog。基础扫描不导入 torch/ESPnet。
- tts_web：HTTP、CPU 推理、前端和统一 runs 历史。旧 registry/inference_weights/export_inference 入口作为兼容包装保留。
- 实验由 id、label、绝对 source 路径组成；目录可为现有 versions、包含 versions 的 registry、data/versions，或 config.yaml/train.yaml + Nepoch.pth/milestones/Nepoch.pth 的训练目录。
- 模型包目录只读挂载；原始权重仅在首次合成选中版本时，冻结到本地 cache，包含 resolved config、tokens、原始哈希与来源。配置/词表缺失时明确报错，允许显式指定同一次训练的配置。
- 实验配置保存到 data/experiments.json，历史保持 data/runs，缓存位于 data/source_cache；原始数据不搬动。现有 data/versions 为默认 legacy 实验，旧 API 不传 experiment 时仍可用。

## API 与交互

GET /api/experiments 返回目录、可用性和 snapshot 数量；POST /api/experiments 以 path/id/label/config/tokens 显式登记本地目录。该操作无远程下载且必须同 Origin 的 JSON 请求。
GET /api/models?experiment=ID 按实验列出 snapshot；POST /api/synthesize 可传 experiment、version。单模型缓存键包括实验、版本和模型/配置哈希，避免同名快照串用。两个实验可有同名版本。
前端提供目录加载表单和 A/B 各自的实验/快照选择；历史和结果展示实验标识、epoch、steps、权重类型、尺寸和哈希。筛选或切换目录不改变已完成音频的来源。

## 文件与安全

推理包至少 model.pth + config.yaml + tokens.txt + manifest.json（哈希）；建议附 experiment/environment/provenance。训练恢复 checkpoint 与 epoch 推理 state_dict 分开解释。下载只执行显式文件清单，拒绝路径穿越、目的覆盖、损坏/中断文件发布；没有自动全量拉取。模型只能来自信任的训练来源，torch.load 使用 weights_only=True；配置不执行脚本。

## 验收

测试同名版本跨实验、缓存隔离、目录刷新与重启、坏包/缺配置/可变 symlink、下载哈希失败、精简后严格加载、旧 API/历史兼容。以当前 JSUT 六个可试听版本以及手动下载的 500epoch.pth 验证；必须显式复用同实验配置后才使用裸 500epoch 权重。通过真实 CPU 合成和浏览器 A/B 复核，保存报告和截图。
