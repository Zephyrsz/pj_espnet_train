# jingshanghe 训练任务运行记录

核验时间：2026-11-12 00:07 +08。这是执行状态快照，后台训练将继续推进。

00:11 +08 最后复查：进程仍正常运行，日志已进入第15epoch并记录其第50batch（累计至少7,050次更新），已生成的三个试听版本均仍存在，磁盘剩余约54.16GB。状态原件见 [final-training-status.json](reports/2026-11-12/final-training-status.json)。下文第13epoch是00:06时实际加载、逐张量核验过的恢复点。

## 已启动并完成真实恢复验证

新任务于 **2026-11-11 22:19** 在 Thor 启动。已直接加载核验到的完整 checkpoint 为 **13 epoch / 6,500 次 G/D 更新**；最新日志已达到第 14 epoch 第 300 batch，约累计 6,800 次更新。未完成的 epoch 不视为已保存恢复点。

监督进程 PID `3994341`，执行目标 `--until-epoch 800`，即首阶段 **400,000 次更新**；配置冻结上限 1,200 epoch，即 600,000 次更新。native trainer 的 `max_epoch=20` 是当前分段终点，不是整个实验预算。该子进程会随分段更新；查询状态不能只靠旧 PID。

初始 500 次更新后，已成功从 checkpoint 继续第2轮、3–10轮和11–20轮。第13轮两套 optimizer step 均6,500，学习率均 `0.00019983755584890251`，scheduler last_epoch均13。权重有限且与对应 `13epoch.pth` 逐张量相等，读取期间 checkpoint 未改变。证据：[training-verification.json](reports/2026-11-12/training-verification.json)。

## 数据与配方

| 项目 | 实际值 |
| --- | --- |
| 原始数据 | `/app/pj_jp_voice/jingshanghe`，6,673 WAV + 逐句文本，10.04小时 |
| train | 6,004条，9.03小时 |
| dev / eval | 336条 / 333条，约0.50小时 / 0.51小时 |
| 数据处理 | 全量保留，统一22.05kHz mono PCM16；重复文本/音频组不跨split |
| 峰值处理 | 6条重采样后轻微防溢出缩放；源文件未修改 |
| 文本 | jaconv + pyopenjtalk_prosody；46-token新语料词表，全量前端输出检查通过 |
| 初始化 | 全新随机权重，`init_param=[]`，未加载旧JSUT模型 |
| 架构 | 原配方VITS：192 hidden、6 blocks、2 heads，内置HiFiGAN波形生成器 |
| 优化器 | G/D AdamW，lr2e-4、betas0.8/0.99、FP32、无AMP |
| 学习率 | 每500次更新 gamma=`0.9999374980467529`，保持原1000次更新衰减比例 |
| batch | train numel1,500,000；valid750,000；workers4 |
| 每轮 | 500次更新；自然训练sampler476批，验证50批 |
| 保留 | 最近6轮权重、固定试听快照、指定完整恢复快照 |

全量来源审计：[source-audit.json](reports/2026-11-11/source-audit.json)。划分泄漏及统计验证：[split-stats-verification.json](reports/2026-11-11/split-stats-verification.json)。详细训练计划：[PLAN.md](PLAN.md)。

## 远端目录

```text
/app/jp_tts_tr/
  scripts/jingshanghe-64f93c48e3d057a8/        # 实际运行的不可变配方
  data/jingshanghe_v1/                       # 独立派生音频、split、tokens、manifest
  exp/jingshanghe_vits_prosody_v1/
    checkpoint.pth                          # 最近完整epoch训练状态
    backup/checkpoint.previous.pth           # 上一分段备份
    snapshots/
      jingshanghe-000500/                    # 已生成：500 updates
      jingshanghe-001000/                    # 已生成：1,000 updates
      jingshanghe-005000/                    # 已生成：5,000 updates
    recovery/epoch-000001/checkpoint.pth     # 已生成：500 updates完整恢复状态
    samples/jingshanghe-005000-dev/          # 已生成：5条dev音频及报告
    logs/train-to-epoch-20.log               # 本次核验时当前分段
  logs/jingshanghe_vits_prosody_v1.status.json
```

每个试听目录包含 `model.pth`、`config.yaml`（内嵌词表）、`tokens.txt`、`manifest.json`、`experiment.json`、`environment.json`。三个现有版本已完整校验SHA，各生成5条dev音频。完整恢复快照含G/D优化器与调度器；它与试听模型分开保存。

后续试听保存更新数为10k、25k、50k、100k、150k、200k、300k、400k；延长至600k时还会生成500k、600k。完整恢复快照保存于500、50k、100k、200k、400k、600k。最新原生恢复状态每完整epoch保存，而非仅在这些里程碑更新。

## 查询方式

在 Thor 执行：

```bash
bash /app/jp_tts_tr/scripts/jingshanghe-64f93c48e3d057a8/run.sh status
tail -n 30 /app/jp_tts_tr/exp/jingshanghe_vits_prosody_v1/logs/train-to-epoch-20.log
```

日志目录会随分段变化，以 status 中的 `log` 为准。外层 `checkpoint-report.json` 在段末更新，可能落后于原生每轮 checkpoint。

## 吞吐与质量边界

已完成的一段4,000次更新耗时3,782秒，约 **0.946秒/更新**，包含验证与分段启动。按相同速度推算400k训练预算约105小时（约4.4天），实际负载会改变速度；这不是固定交付时间。最近50-batch窗口G/D loss有限，生成器mel loss较初始下降，但不能据此判断音质达到要求。

OpenJTalk 对部分含前置标点/停顿的文本输出 `First mora should not be short pause` 警告；目前无空音素或前端异常、无训练Traceback，未自动改写原始文本。后续听审需检查口语、数字、专名、长句和停顿，不能用损失趋势代替人工音质验收。

## 验证范围

本地13项测试通过，覆盖源数据只读、格式/哈希变更拒绝、跨split泄漏、冻结契约、optimizer连续性、快照原子保存/不可覆盖及部署包完整性。实际Thor pilot、checkpoint恢复及三组试听包也已单独验证。新配方源码哈希与远端冻结契约全部匹配。

完整机器可读配方：[recipe-manifest.json](reports/2026-11-12/recipe-manifest.json)，含实际超参数、源身份、split、runtime、发布版本及已核验快照。[本次环境freeze](reports/2026-11-12/requirements-thor-observed.txt) 与 [pip check](reports/2026-11-12/pip-check.json) 已保存，依赖检查通过。该freeze包含CUDA/ARM64及editable路径，迁移到其他架构时需要重建，不能作为通用安装命令。更完整的平台迁移注意事项见 [Thor迁移依赖清单](../migration/2026-11-08-thor/DEPENDENCIES.md)。

旧JSUT任务仍保持停止，旧配方及训练数据未修改。本次复用现有训练环境，未安装新包；没有下载大模型/音频到本机，没有把新版本自动导入已有 `tts_web` 页面。iPhone CPU性能、ONNX/Core ML导出及人工音质评分仍属后续工作。
