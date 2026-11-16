# Checkpoint 工具

本目录是 ESPnet checkpoint 的共享工具包；`tts_web` 负责本机 CPU 合成和浏览器试听。两者共同使用同一份校验、目录扫描和精简实现。当前已支持按训练目录动态加载快照，A/B 可分别选择训练目录和版本，不再固定 JSUT 版本号或 Thor 主机。

- [完整操作手册](docs/handbook.md)：下载哪些文件、元数据、恢复训练、精简、当前 JSUT 示例。
- [架构设计](docs/design.md)、[实施清单](docs/implementation-plan.md)、[变更记录](CHANGELOG.md)。
- [验收报告](reports/2026-11-14/verification.md)。
- [试听工具](../tts_web/README.md)：http://127.0.0.1:18765/ 。

从项目根目录执行，使用现有运行环境：

```sh
cd /Users/rgwei/pj/pj_my/pj_espnet_train
# 查看本地下载的模型包；不加载神经网络
./tts_web/.venv/bin/python -m checkpoint_tools scan --path checkpoints/versions
# 对全部声明文件做 SHA-256 校验
./tts_web/.venv/bin/python -m checkpoint_tools verify --path checkpoints/versions
# 将目录登记到试听台，直接只读使用原文件
./tts_web/.venv/bin/python tts_web/cli.py mount \
  --path checkpoints/versions --id jsut-downloaded --label 'JSUT · 下载原始快照'
```

| 命令 / 模块 | 用途 | 是否复制权重 |
| --- | --- | --- |
| `scan` / `sources.py` | 发现完整模型包或已完成 `Nepoch.pth`，校验并返回来源与尺寸 | 否 |
| `verify` / `registry.py` | 逐文件 SHA-256 校验、不可覆盖的版本导入 | verify 否；import 是 |
| `prepare` / `prepare.py` | 将选定 epoch 冻结为配置、词表、哈希齐全的模型包 | 是，仅所选版本 |
| `compact` / `compact.py` | 将当前固定 ESPnet VITS 完整 FP32 权重裁成文本推理权重 | 生成新版本 |
| `download-plan` / `transfer.py` | 在源机器生成显式文件路径、尺寸和哈希清单 | 否 |
| `download` / `transfer.py` | 经指定 SSH 主机下载清单，校验后原子发布到新目录 | 是，需显式执行 |
| `Catalog` / `catalog.py` | 持久登记多个训练目录、区分同名 snapshot | 模型包零复制；裸 epoch 首次试听冻结 |

基础 `scan/catalog/transfer` 不导入 PyTorch；原始 YAML 扫描需要 PyYAML。精简和实际合成使用 `tts_web/.venv` 的固定 ESPnet/PyTorch 环境。当前仅实现 ESPnet TTS/VITS 路径；其他架构、ONNX、量化或 iOS 部署需单独适配。源码以 Python 包方式引用，无安装时复制要求；迁移时应同时携带 `checkpoint_tools/` 和 `tts_web/`。
