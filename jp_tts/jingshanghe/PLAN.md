# jingshanghe 独立单说话人 VITS 训练方案

日期：2026-11-11。目标：基于已核验的 Thor JSUT VITS 配方，对 `/app/pj_jp_voice/jingshanghe` 从随机权重训练新模型，独立保存训练状态及可试听快照。用户已授权创建并训练；不恢复旧 JSUT 实验，不使用 JSUT 权重初始化。

## 数据依据

全量读取 6,673 个 WAV 和 `transcript_utf8.txt`，共 36,157.46 秒（10.04 小时），相对原 basic5000 约 6.78 小时增加约 48%。6,624 条 44.1kHz，49 条 48kHz，全部 mono PCM16。时长中位数 4.44 秒，P95 11.55 秒，最长 25.36 秒。无缺音频/文本、坏音频、全静音或削波比例超过 1% 的记录。284 组规范化重复文本（多出 349 条），无相同原始音频文件。

原始逐句审计在 Thor `/app/jp_tts_tr/audits/jingshanghe-20261111/`；本地汇总 `reports/2026-11-11/source-audit.json`。源身份哈希 `c63ee9f94732545bc256c233dc006d7b98988fb639932bbaa8a3b916ac8bce42`，覆盖全部 ID、文本及 WAV SHA-256。单说话人属性按用户提供的数据说明使用，未做说话人识别或逐句人工听审。

## 数据准备

- 原目录只读；输出到独立 `data/jingshanghe_v1/`，禁止输出位于原目录内。
- polyphase 重采样到 22,050Hz mono PCM16；不自动去噪、裁词或静音裁剪。若重采样峰值超过 0.999，仅对该条作防溢出缩放并记录增益。
- 合法时长 0.5–30 秒；严重削波、静音、异常数字值直接拒绝发布以便复核，不悄悄改变语料。当前 6,673 条通过初审，包含全部 16 条超过 20 秒的录音。
- NFKC/空白规范化文本、原音频和转换音频去重分组，约 90/5/5 的组级固定种子划分，重复关系传递合并。保留同文不同表达，不在不同 split 间重复。
- 文本以 jaconv 清洗，pyopenjtalk_prosody 生成音素；从新语料生成独立词表并核验空音素/异常符号。记录源、派生音频、划分、词表及源码哈希；恢复必须匹配。
- 不使用 dev/eval 音频做训练或统计拟合；词表只做前端符号清单，覆盖全部文本。没有原始节目/场次标记，无法额外保证节目级隔离。

## 模型与预算

沿用固定 ESPnet commit `b5b372ab9e065caf8b4f5ee14436b59ca3f28766` 的 JSUT VITS 架构：hidden 192、6 text blocks、2 heads、内置 HiFiGAN waveform decoder；单 GPU FP32，无 AMP，seed 777。`init_param=[]`，不引入外部模型。

G/D 均 AdamW，lr 2e-4、betas 0.8/0.99、eps 1e-9、weight decay 0；loss 权重保持 adv1/mel45/feature-match2/duration1/KL1。batch_type numel，train batch_bins 1,500,000，valid 750,000，workers4。

每 epoch 固定 500 train batches，目的是缩短恢复间隔、提高 dev 检查频率，不等于完整遍历语料。原 gamma=0.999875 对应每 1000 次更新；新 gamma=`0.999875**0.5`，保持相同的按更新次数衰减速度。先完整跑 1 epoch（500次）验证真实 G/D 更新及恢复点，再恢复到 epoch800（400k）。冻结 max_epoch1200（600k），后续可以在同一契约内扩展；400k/600k 是预算，不代表已证明收敛或最佳音质。

选这个预算是因为数据约 10 小时，适合保留完整单说话人 VITS 容量；原实验的百万次预算并非质量阈值，先通过 50k/100k/200k/400k 的 dev 音频和损失决定是否需要 600k。不能仅凭样本数机械延长到 1.48M 步。真实速度与时长在 pilot 后填写。

## 隔离与产物

- 本地配方：`jp_tts/jingshanghe/`；远端不可变版本：`/app/jp_tts_tr/scripts/jingshanghe-<hash>/`。
- 实验：`/app/jp_tts_tr/exp/jingshanghe_vits_prosody_v1/`，独立锁、状态、日志、stats、tokens 与数据目录；复用已验证的 `.venv` 和只读 ESPnet checkout。
- 最新 `checkpoint.pth` 每 epoch 更新，滚动保留最近 6 份 epoch 权重。外层每 10 epoch 验证并在分段前备份 `backup/checkpoint.previous.pth`。
- 试听快照 epochs `[1,2,10,20,50,100,200,300,400,600,800,1000,1200]`，对应 500/1k/5k/10k/25k/50k/100k/150k/200k/300k/400k/500k/600k。保存在 `snapshots/jingshanghe-000500/` 等目录，包含 `model.pth`、嵌入词表的 `config.yaml`、`tokens.txt`、manifest、experiment/environment。原子发布，已发布版本不可覆盖。
- 完整恢复快照 epochs `[1,100,200,400,800,1200]`，保存在 `recovery/epoch-000001/checkpoint.pth` 等目录并记录 SHA。它们含 G/D optimizer/scheduler，与试听权重分开。
- 每个试听节点生成固定 5 条 dev 样本，限制合成长度防止未收敛模型无限生成；失败记录日志，不丢弃已保存权重。
- 默认保持“按更新进度保留最近模型”，不称之为音质最佳；eval 留待最终选模冻结后运行。
- 预计新增派生 WAV 约 1.6GB，全部计划权重/恢复备份加滚动产物约 17–20GB；当前约59GB空闲。每段前要求至少20GB空闲，否则停止新段而保留恢复状态。

## 执行与验收

- [x] 全量只读音频/文本审计，确认语料结构和源身份。
- [x] 编写独立适配器、配置及快照发布的失败测试；观察失败后实现。
- [x] 本地验证去重分组、数据变更拒绝、只读源、可移植快照、拒绝错误恢复状态和原子发布。
- [x] 构建不可变发布包，远端比对 SHA，核对 CUDA/词典/固定源码环境。
- [x] 真实数据转换、G2P/词表检查和统计；保存确切 train/dev/eval 数量、时长和 sampler 规模。
- [x] 运行真实 500-batch pilot，确认 G/D step500、有限权重、初始快照与完整恢复快照。
- [x] 从 pilot checkpoint 恢复正式任务到400k，确认恢复后两套 optimizer 继续递增；留存运行命令、PID、日志和首段耗时。

首阶段完整训练将持续后台运行；这次验收覆盖启动与续训机制，不声称音质或手机CPU性能已达标。

## 2026-11-12 00:07 +08 执行验收记录

已部署不可变配方 `/app/jp_tts_tr/scripts/jingshanghe-64f93c48e3d057a8/`。本地 PLAN 后续勾选与记录是执行结果；远端冻结发布包仍保留启动时版本，不覆盖正在运行的脚本。

实际 split：train 6,004 条 / 32,498.81秒（9.03h），dev336 / 1,814.28秒，eval333 / 1,844.38秒。全部6,673条保留，6条重采样后作轻微防削波缩放，具体增益已记录。46-token 词表与原JSUT符号表相同，但模型权重为新随机初始化；没有加载JSUT权重。无跨split文本或音频泄漏，stats shape逐项哈希通过。自然 train sampler476批、valid50批，因此每epoch500次更新约为一次自然训练遍历，仍以实际 sampler循环定义为准。

2026-11-11 22:19启动，首500次G/D更新、完整状态和试听快照均通过。后续日志记录从checkpoint恢复到第2轮、第3轮和第11轮。00:06已直接核验checkpoint为13epoch/6,500次更新，两套optimizer step均6,500，scheduler均13；全部权重有限且与13epoch.pth逐张量一致。日志已记录第14epoch的第300batch，约6,800次累计更新；未完成epoch的进度不等于已保存恢复点。

已保存500、1k、5k试听版本及首500次完整恢复快照，全部文件SHA核验通过，各版本5条dev WAV已生成。音质尚未人工听审。近一段3–10epoch平均0.946秒/更新（含验证、分段启动），按此速度400k预算约105小时，实际会受共享负载/日志/快照等影响，不作为完成时刻承诺。

训练仍由supervisor3994341后台执行到epoch800/400k；旧JSUT仍为interrupted。详细证据见 `reports/2026-11-12/training-verification.json` 和 `reports/2026-11-11/training-status.json`。
