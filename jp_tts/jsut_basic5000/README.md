# JSUT basic5000：单说话人 VITS 从零训练

完整训练设计见 [PLAN.md](./PLAN.md)。本目录是独立脚本包，既不下载预训练权重，也不自动启动训练。仅 basic5000 的 5,000 条女声录音参与本实验的数据审计与划分，其他 JSUT 子集不进入训练。它训练的是 JSUT 原说话人的固定音色；换成某个新人物，需要该人物的录音并另做微调。

## 依赖和训练设置

| 项目 | 默认值 |
|---|---|
| 远程训练根目录 | `/app/jp_tts_tr`；沿用已有独立 `.venv` |
| 原始语料 | `/app/pj_jp_voice/jsut_ver1.1.zip`，只读 |
| 数据校验 | 原归档 SHA-256 + ZIP CRC；要求 basic5000 正好 5,000 条且 WAV/text 一一对应 |
| ESPnet | `b5b372ab9e065caf8b4f5ee14436b59ca3f28766` |
| 模型 | ESPnet JSUT `train_vits.yaml`，随机初始化，内置波形生成器 |
| 声学配置 | 22,050 Hz，mono PCM16；FFT=1024，hop=256，linear spectrogram，无归一化 |
| 前端 | `jaconv` + `pyopenjtalk_prosody`，OpenJTalk 词典 |
| 批次 | 动态 `batch_bins=1500000`；dev 为其一半 |
| 优化 | G/D AdamW，lr=2e-4，betas=[0.8,0.99]；ExponentialLR gamma=0.999875 **每 epoch**；FP32，accum_grad=1 |
| 训练预算 | 1,000 batch/epoch × 1,000 epoch = 最多 1M batch，单 GPU |
| 检查点 | 每 1k batch 原生保存恢复点与 epoch 权重，保留最近 10 个；分段边界保留前一恢复点 |
| 里程碑 | 1k、10k、50k、100k、200k、500k、1M batch；保存权重及 5 句 dev 样本 |

环境沿用已有记录：Thor ARM64、Python 3.12.3、PyTorch/torchaudio 2.11.0+cu130、CUDA 13.0。需要 `numpy scipy soundfile PyYAML pyopenjtalk jaconv tensorboard` 和可用的 ESPnet VITS monotonic alignment 扩展。`check` 验证实际环境、代码版本、CUDA 和前端；不会自动升级/安装依赖，也不会停掉其他 GPU 服务。若环境不存在，先按原项目 `jp_tts/environment/README.md` 重建。

`batch_bins` 不是固定 batch_size，实际条数和显存由句长决定。GPU 参考环境和全量 9 子集训练的历史结果不等同于本实验；basic5000 的有效小时数以准备报告为准，不能直接称为整个 JSUT 的约 10 小时。

## 从本地 thor_server/ 部署

在本地执行，使用现有 `remote.py` / `connect.cfg`，不复制或打印 SSH 凭据：

```bash
cd /Users/rgwei/pj/pj_agent/thor_server
python3 /Users/rgwei/pj/pj_my/pj_espnet_train/jp_tts/jsut_basic5000/deploy.py --thor-project . --deploy
```

不带 `--deploy` 只生成本地 `jsut_basic5000_bundle/`，包含 tar.gz、文件哈希、此说明和 `REMOTE_COMMANDS.txt`。部署使用不可变版本目录，具体远程路径会打印并写入该命令文件；不会准备数据或启动训练。若 SSH 登录失败，先检查本地 thor_server 连接配置。

以下命令在 **远程 SSH shell** 执行。先 `cd` 到部署打印的版本目录。

```bash
bash run.sh check
bash run.sh prepare
bash run.sh stats
bash run.sh train --until-epoch 1
```

`prepare` 只做数据转换、split、音素符号表和训练配置；`stats` 只收集 train/dev 的长度与统计，不更新权重。pilot 的 1 epoch 是 **1,000 batch，G/D 各更新 1,000 次**，不是完整遍历语料一次；随机初始化模型在此时音频不清晰属预期，先看数值稳定与实际耗时。

检查 `checkpoint-report.json`、dev 波形、GPU 内存及日志后，恢复到完整预算：

```bash
bash launch.sh
bash run.sh status
```

也可用 `bash run.sh train` 在前台跑。`launch.sh` 输出后台 supervisor PID 和日志；这只表示进程已创建，启动成功与否以 `status` 的锁和实际日志为准。重复启动同名实验会被锁拒绝。后台启动不自动执行 prepare/stats 之前的数据准备；train 会验证已有数据，并补齐 stats。

## 数据划分与实验所有权

- 正好读取 5,000 条 basic5000 记录；同文本（NFKC/去空白）、同源音频或同转换音频的传递重复组不能跨集合。组固定 hash 排序，dev/eval 各约 5%，其余 train；实际条数不一定恰为 4500/250/250。
- 全部音频都转换并列入 manifest。低于 0.38 秒的录音标为 excluded；较长录音不因通用 recipe 默认 20 秒上限而静默丢弃。报告包含有效时长、峰值/削波比例及长句列表，需人工复核，不保证原始录音质量完全合格。
- 未继承 JSUT 上游 `.lab` 首尾静音切分，因此这是可复现的 basic5000 训练流程，不是上游已发布权重的逐位复刻。
- 符号表从全部 basic5000 文本的前端符号 inventory 构建，不使用 dev/eval 音频或特征统计；不引入文本语言模型。它是新词表，与之前 accent_with_pause 的 85 token 基座不能直接混用。
- 原始 zip、manifest、WAV 副本、词表、上游配置、脚本和训练参数均锁定。恢复时发现变化会停止，不会忽略 mismatch 继续加载。
- 新实验使用新 `--name`；准备时改动 batch_bins 后，后续命令只需使用同一个 name，无需再次传 batch_bins。不要原地编辑冻结的 train.yaml。

例如 pilot 显存不足且尚未产出可恢复 checkpoint 时，按显存情况创建较小 batch 的独立实验：

```bash
bash run.sh prepare --name basic5000_smallbatch --batch-bins 500000
bash run.sh stats --name basic5000_smallbatch
bash run.sh train --name basic5000_smallbatch --until-epoch 1
bash launch.sh --name basic5000_smallbatch
```

脚本不会自动把多个人写成同一说话人，也不会将之前 smoke 训练权重用作初始化。当前所有 utterance 的 `utt2spk` 为 JSUT，仅适用于这套已知单人语料。

## 日志、停止与恢复

默认实验目录：`/app/jp_tts_tr/exp/jsut_basic5000_vits_prosody_v1`。

```text
train.yaml / experiment.json     冻结输入配置及数据/代码契约
config.yaml                     ESPnet 写出的有效配置
stats/                          train/dev 的形状和统计
logs/train-to-epoch-N.log        每段原生训练日志
checkpoint.pth                  最新完整 epoch 的模型、G/D optimizer、scheduler、reporter
backup/checkpoint.previous.pth   上一段开始前的完整恢复点，最多落后约 10k batch
latest.pth                      最新 epoch 权重链接
milestones/                     长期保存的里程碑权重
checkpoint-report.json          最近完成分段的 epoch、优化器步数与耗时
progress.jsonl                  分段历史，耗时包含验证/保存/进程启动
samples/                        里程碑 dev WAV、文本与 RTF
tensorboard/                    原生训练/验证曲线
```

查看日志和曲线：

```bash
tail -f /app/jp_tts_tr/exp/jsut_basic5000_vits_prosody_v1/logs/train-to-epoch-1.log
/app/jp_tts_tr/.venv/bin/tensorboard --logdir /app/jp_tts_tr/exp/jsut_basic5000_vits_prosody_v1/tensorboard --host 127.0.0.1 --port 6006
```

前台 Ctrl-C，或核对 `status` 中正在运行的 supervisor PID/命令后向它发送 SIGINT。下次运行同一 `train` 会从最近已保存的 epoch 恢复；当前 epoch 的未保存 batch 最多重做约 1,000 个。首次 epoch 尚未保存时再次启动会从随机初始化重跑；不会假装已完成训练。

ESPnet 的 checkpoint 写入本身不是原子操作，强制断电/kill -9 可能损坏正在写入的恢复点。若读取失败，先确认实验锁未占用，保留损坏文件，再用 `backup/checkpoint.previous.pth` 恢复；备份必须属于同一实验。里程碑只保存模型权重，不能替代 optimizer/scheduler 恢复点。脚本不自动跳过损坏检查点或重置优化器。

## 选模、评估与打包

训练期间只看 dev。GAN loss 不能单独代表读音与自然度；1M batch 是预算上限，不是质量保证。比较 100k、200k、500k、1M 的 dev 音频，检查漏字/重复、停顿、数字、外来语、句尾、音色漂移、噪声和长句稳定性。自动里程碑合成失败会打印错误而继续训练，必须人工检查相应日志；早期随机模型可以输出无意义声音。

例如评估 100k batch 的里程碑（epoch=100）：

```bash
bash run.sh sample --model /app/jp_tts_tr/exp/jsut_basic5000_vits_prosody_v1/milestones/100epoch.pth --split dev --count 30
```

在 dev 选定模型并冻结前端/推理设置后，才运行最终 eval。用同一模型在 CPU 4 线程合成全部 eval（count 大于数据集时自动取全部）：

```bash
bash run.sh sample --model /app/jp_tts_tr/exp/jsut_basic5000_vits_prosody_v1/milestones/100epoch.pth --split eval --count 5000 --device cpu --threads 4
bash run.sh package --model /app/jp_tts_tr/exp/jsut_basic5000_vits_prosody_v1/milestones/100epoch.pth
```

`sample` 报告包含前端和推理的 RTF，排除模型加载/预热；需补充冷启动、峰值内存和母语听审，不能仅凭波形非空判定可用。脚本不捆绑 ASR/主观评分模型，也不伪造 MOS/CER 结果。最终质量建议：至少 100 句、8 位日语母语听者盲听，报告 MOS、固定关键读音集错误及完整 eval 的读音问题；具体发布门槛按用途确定。

包输出到 `/app/jp_tts_tr/packages/`，包含权重、内嵌 token list 的 config、词表、依赖版本、SHA-256 和来源；不包含原始语料。不默认认定最新 checkpoint 最好；打包时应显式传入 dev 选出的权重。离线推理仍需要安装兼容 ESPnet/依赖及预置 OpenJTalk 词典，不能只复制 model.pth：

`sample`/`package` 只接受 model-only 权重（`Nepoch.pth` 或里程碑权重），并执行严格的参数名/shape 加载校验；不要传入保存模型及两个优化器的 `checkpoint.pth` 恢复文件。

```python
from espnet2.bin.tts_inference import Text2Speech
tts = Text2Speech(train_config='/path/to/package/config.yaml',
                 model_file='/path/to/package/model.pth',device='cpu')
wav = tts('今日は良い天気です。')['wav']
```

JSUT 原始数据对商业用途要求另行联系。模型训练成功、打包成功不等同于商业分发授权。

## 不同人物的单人录音

如果“每条音频只有一个人在说话，但不同音频来自不同人”，整体仍然是**多说话人数据**。直接混入当前无说话人条件的 VITS 会增加同文本声学目标的差异，可能导致混合音色和角色不稳定。带 speaker ID/embedding 的多说话人训练可以利用这种数据，但要更换模型条件、真实说话人标注、采样与验证方式；不属于当前 basic5000 配置。

如果目标是只合成某一个人，优先保持其数据一致，或以基座→该人的数据微调。女声基座可用于尝试男声适配，但差异更大时所需数据和调参可能增加，不能保证同等效果。当前先用 basic5000 训练单人模型，有利于把训练流程问题与跨人物适配问题分开验证。

## 本地脚本验证

```bash
python -m pytest tests -q
bash -n run.sh launch.sh
python -m compileall -q .
```

测试使用自建小型 WAV/zip，不需要 JSUT 原始语料或 GPU；验证转换、范围、重复泄漏和恢复契约，不代替远端真实 CUDA/GAN 训练测试。

2026-11-02 本地测试在 Python 3.13.9、PyTorch 2.11.0 CPU 环境执行；训练控制集成测试以外部 CLI 模拟器替代昂贵的 GAN 计算。另于 Thor 实际准备全部 basic5000 数据并启动 ESPnet CUDA VITS：训练环境及 92.99M 参数模型已加载，native trainer 已进入首个 epoch。实时数据拆分、日志路径和续训信息见 [PLAN.md](./PLAN.md) 的远端运行记录；首个 epoch checkpoint 与吞吐仍在验证中。
