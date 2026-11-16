# Checkpoint 解耦与多实验试听实施计划

> 使用 executing-plans 在本会话依次执行，已获用户重构与目录加载任务授权。工作区无 Git 元数据，不创建提交或 worktree。

**目标：** checkpoint_tools 成为文件/版本工具的单一实现，tts_web 动态按训练实验对比 snapshot。
**设计：** checkpoint_tools/docs/design.md。

- [x] 1. 测试先行：目录扫描、同名版本隔离、只读挂载、原始 epoch 的冻结、缺配置与坏哈希。
  文件：checkpoint_tools/sources.py、catalog.py、tests/test_sources.py。运行 `tts_web/.venv/bin/python -m unittest discover -s checkpoint_tools/tests -v`，先确认缺失模块失败。
- [x] 2. 迁移共享 registry、inference_weights、export 为 checkpoint_tools 核心，旧路径保留兼容包装。新增 CLI scan/verify/prepare/compact 和显式 SSH 清单下载；对路径及下载损坏做回归测试。
- [x] 3. 测试先行：HTTP experiments/model query、不同 experiment 的同名版本缓存与结果来源。修改 tts_web/engine.py、server.py、cli.py；无 experiment 的旧调用继续通过原测试。
- [x] 4. 前端在现有视觉基础上新增目录加载和 A/B 实验选择，展示 epoch/steps、尺寸与格式；保留固定参数、WAV/JSON 下载和历史。
- [x] 5. 写 checkpoint_tools/README.md、下载与元数据手册、当前 JSUT 操作示例和变更记录；更新 tts_web README/当前设计，使当前说明与实现一致。
- [x] 6. 当前六版本挂载、500epoch 显式配置加载与 CPU 合成；原始573/精简573一致性回归；全部单元/语法/依赖检查；重启并验证18765页面，保存截图及验收报告。

验收证据：../reports/2026-11-14/verification.md。核心13项、web24项；真实compact CLI及四组等价测试、原始500epoch合成、浏览器跨目录与窄屏均已验证。
