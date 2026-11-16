# JSUT basic5000 单说话人 VITS 基座训练方案

> 2026-11-08 更新：已按用户要求停止训练，可恢复进度为 592 epoch / 592,000 batches。下文运行记录按日期保留，不代表仍在运行。远端实际配方、依赖与本地对比、迁移方案见 [2026-11-08 归档](../migration/2026-11-08-thor/README.md)。

创建日期：2026-11-01；更新日期：2026-11-02。目标：仅用 JSUT ver1.1 的 basic5000，随机初始化训练固定女声音色的日语文本转语音模型。该模型可用于后续说话人适配，但不是零样本声音克隆模型。

## 范围与实现

- 使用全部 5,000 条原始记录进行审计和划分，不读取其他 8 个子集的音频进行训练；“全部”包含保留的 dev/eval，不能把测试音频一起用于训练。
- 原始 zip 只读，核对归档 SHA-256 和 CRC。生成 22,050 Hz mono PCM16 副本；不做自动强降噪或激进静音裁切，不需要 jsut-lab。
- 按规范化文本及相同音频分组，组间固定 hash 排序后约 90/5/5 划分。相同文本或音频不得跨集合。过短录音单独登记，长录音保留并报告。
- VITS 原生 GAN 训练，采用固定 ESPnet commit 的 JSUT train_vits.yaml 架构，日语前端用 jaconv + pyopenjtalk_prosody。新建词表和所有模型权重；禁止 init_param 和外部 checkpoint 初始化。
- 脚本依次提供 check、prepare、stats、train、status、sample、package。统计/训练直接调用 ESPnet gan_tts_train，与已有 smoke 路线相同。
- 默认 FP32、单 GPU、AdamW G/D lr=2e-4、1000 batch/epoch、1000 epoch，即最多 100 万训练 batch。pilot 先运行 1 epoch，再恢复完整训练。
- 完整训练分段启动原生 trainer；定期备份可恢复状态、保存里程碑权重和 dev 样本。恢复时禁止改变数据、词表、训练配置或代码版本。
- 只以 dev 选择模型；最终 eval 在选模冻结后运行。输出 CPU 合成波形、RTF 和清单，MOS/读音仍需日语听审。
- 远端训练已按用户授权启动；使用独立脚本版本与实验目录，日志和状态见本文件末尾的运行记录。

## 交付步骤

- [x] 数据模块：测试覆盖 basic5000 读取范围、重复分组、缺少记录、转换和重复运行校验。
- [x] 训练模块：实现从零训练配置、环境检查、实验锁定、统计、训练/恢复、checkpoint 检查、样本与打包；推理权重严格匹配模型结构。
- [x] 启动与部署：run.sh、launch.sh 和基于 thor_server/remote.py 的 deploy.py；提供前台调试与后台训练命令。
- [x] 本地验证：数据集成测试、配置与恢复保护、CLI 训练边界模拟、异常子进程清理、部署包构建以及 shell/Python 语法检查。
- [x] 远端基础验收：真实数据、依赖/词典、CUDA/GAN 训练、首个 checkpoint、恢复训练及实测吞吐均已核验；完整训练仍在进行，音质验收和 CPU 性能验收待后续里程碑。

## 训练预算与阶段验收

| 阶段 | 预算 | 验收 |
|---|---|---|
| 数据准备 | 5000 原始记录 | 条数/时长/重复/短句审计、split 无泄漏、音频与词表校验 |
| pilot | 1000 batch | 有效 G/D 更新、无 NaN、checkpoint 可读取，测 batch 耗时/峰值 GPU 内存；不要求已有可懂语音 |
| 早期训练 | 50k / 100k batch | 检查对齐和可懂度是否形成；持续看 dev 读音、节奏与噪声，未改善时排查数据和配置 |
| 完整训练 | 200k / 500k / 1M batch | dev 听审与过拟合检查；达到预算不代表自动达到发布音质 |
| 发布候选 | 冻结模型后 | 独立 eval、数字/专名/长句、音色稳定、CPU 性能及可离线加载 |

上游 1M batch、4×V100、约两周仅为历史参考；本方案单 Thor、不同 batch 大小，不等价于原训练预算。用 pilot 实测：1M × 秒/batch / 86400 为纯训练天数，另加验证、保存、合成；不能承诺固定完成日期。建议初始预留至少 40 GB 可用空间，定期检查里程碑和日志增长。

## 不同人物的数据是否影响训练

1. 当前 basic5000 同一位女声最符合固定音色目标。单人数据仍需注意录音条件、情绪、语速差异和文本读音准确性。
2. 多个人的数据直接混入无说话人条件的模型，会把同一文本映射到多个声学目标，可能产生平均/混合音色、音色漂移及韵律不稳定；数据更多不保证固定音色更好。
3. 若希望一个模型稳定合成多个角色，应重新设计带 speaker ID/embedding 的多说话人模型，提供真实 utt2spk、平衡采样及每个角色的独立验证；不能把所有 utt2spk 都写为 JSUT。
4. 若只需要一个目标角色，可从共享日语基座初始化，再只用该角色录音微调；源基座性别不同不妨碍尝试，但音高跨度、风格和目标数据质量会影响适配效果，需要实际 A/B。
5. 从零用不同人物分别训练独立模型也可行，但每个模型都需要足够且一致的数据，训练预算重复。对少量数据，通常先比较“已有日语基座微调”与“从零训练”，不要假定后者更好。

## 数据与授权

仅依赖已有 JSUT zip、ESPnet 源码和训练环境，不下载预训练模型或其他人物录音。JSUT 原包对商业用途要求另行联系；训练完成不自动获得商业发布授权。

## 2026-11-02 远端运行记录

- Thor 复用已有独立环境 `/app/jp_tts_tr/.venv`，没有覆盖其他项目环境。PyTorch/torchaudio `2.11.0+cu130`、CUDA 13.0、NumPy/SciPy、soundfile、PyYAML、pyopenjtalk、jaconv、tensorboard 均已核验，`pip check` 无依赖冲突；未安装 Flash Attention，因为 ESPnet 默认注意力实现正常回退。
- 归档 SHA-256 与 ZIP CRC 均通过。共 5,000/5,000 条 basic5000 录音，未排除短句：train 4,499 条/21,982.62 秒，dev 250 条/1,183.70 秒，eval 251 条/1,233.64 秒；合计约 6.78 小时，最长 16.37 秒。词表 46 tokens。随机初始化，无预训练权重。
- 训练根目录 `/app/jp_tts_tr`，实验 `exp/jsut_basic5000_vits_prosody_v1`，数据 `data/jsut_basic5000_v1`。当前 native trainer PID 2357141，由 supervisor PID 2357086 管理；状态 `/app/jp_tts_tr/logs/jsut_basic5000_vits_prosody_v1.status.json`，pilot 原生日志 `exp/jsut_basic5000_vits_prosody_v1/logs/train-to-epoch-1.log`，launcher 日志 `logs/basic5000-launch-20261102-073131-2357081.log`。
- ESPnet 已实例化 92.99M 参数的 FP32 VITS 并进入 epoch 1；自然 sampler 每轮 325 个批次，按配置循环完成 1,000 次 G/D 更新。前 150 个 batch 的 G/D forward、backward 和 optimizer step 均正常，loss 有限；首个 50-batch 窗口约 126 秒，后续窗口约 0.81–0.86 秒/batch，首段含初始化开销。完整 epoch 耗时、吞吐和总训练时长待实测；共享 GPU 负载会影响吞吐。首轮 checkpoint 仍待生成；满额训练将从已验证 checkpoint 自动继续。
- 启动时 Thor 上已有其他 GPU 服务占用显存（约 27.3GB 与 21.4GB），本进程另占约 7.6GB。它们不属于本实验，未触碰；显存总量与实时利用率指标由该设备的 `nvidia-smi` 部分限制。
- 远端查看：`bash /app/jp_tts_tr/scripts/jsut_basic5000-d17a44171cbecf14/run.sh status`；日志：`tail -f /app/jp_tts_tr/exp/jsut_basic5000_vits_prosody_v1/logs/train-to-epoch-1.log`。持续训练由当前后台 supervisor 按里程碑自动推进；异常退出后可在同名实验目录恢复。

## 2026-11-03 进度复核

截至 2026-11-03 21:17 +08，完整训练已验证到 150,000 batches；第 151 epoch 正在运行。逐轮损失、验证集趋势、checkpoint、吞吐、资源和后续复核建议见 [`reports/2026-11-03/progress-analysis.md`](reports/2026-11-03/progress-analysis.md)，该报告附有同一时点的原始 JSON 快照。11 月 2 日记录中的“pilot 首个 epoch 正在运行”是启动时状态，不是当前状态。

## 2026-11-04 进度复核

截至北京时间 13:47，日志至少达到 214,300 batches（21.43% 预算），20 万次里程碑及 5 条 dev 样本已保存。13:07 后训练明显减速，时间上与另一项 GPU 训练启动吻合；验证集时长/KL 差距继续扩大，尚无人工听审结论。完整分析及原始快照见 [`reports/2026-11-04/progress-analysis.md`](reports/2026-11-04/progress-analysis.md)。原生恢复 checkpoint 每轮保存，外层核验报告和备份每 10 轮更新。
