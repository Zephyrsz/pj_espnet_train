# ESPnet VITS多GPU训练 - 快速启动指南

## 30秒快速答案

```
GPU数   推荐配置              加速倍数  实施时间
2张    DDP+AMP+8M batch      1.9x    30分钟
4张    DDP+AMP+16M batch     3.8x    45分钟
8张    +梯度累积             6.5x    1小时
```

**立即可做的三个改动:**

```yaml
# 原配置 (train_vits.yaml)
batch_bins: 5000000
use_amp: false
optim_conf:
    lr: 2.0e-4
num_workers: 4

# 改为 (train_vits_multi_gpu.yaml)
batch_bins: 8000000          # ← 改这个 (2GPU: 8M, 4GPU: 16M)
use_amp: true                # ← 改这个 (启用混合精度)
optim_conf:
    lr: 2.5e-4               # ← 改这个 (batch增加1.6倍,lr乘sqrt(1.6))
num_workers: 16              # ← 改这个 (增加data loading)
```

---

## 启动命令

```bash
# 2GPU启动
CUDA_VISIBLE_DEVICES=0,1 bash run.sh \
    --stage 11 \
    --stop_stage 12 \
    --gpus "0,1" \
    --tts_task gan_tts \
    --train_config conf/tuning/train_vits_multi_gpu.yaml

# 4GPU启动
CUDA_VISIBLE_DEVICES=0,1,2,3 bash run.sh \
    --stage 11 \
    --stop_stage 12 \
    --gpus "0,1,2,3" \
    --tts_task gan_tts \
    --train_config conf/tuning/train_vits_multi_gpu.yaml
```

---

## 学习率调整公式

```
batch_size增加N倍 → lr乘以 sqrt(N)

例如:
• 2GPU, batch从5M增到8M (增加1.6倍)
  lr = 2e-4 * sqrt(1.6) = 2e-4 * 1.265 ≈ 2.5e-4

• 4GPU, batch从5M增到16M (增加3.2倍)
  lr = 2e-4 * sqrt(3.2) = 2e-4 * 1.789 ≈ 3.6e-4
```

---

## 常见问题速解

| 问题 | 解决 |
|-----|------|
| loss变NaN | ↓ 学习率20% 或 ↓ batch_bins |
| 只快1.2x | ↑ num_workers 或 ↑ batch_bins |
| GPU占用不平衡 | ↑ batch_bins |
| OOM错误 | ↓ batch_bins 回到5M |
| 训练曲线差异 | ✓ 调学习率(参考公式) |

---

## 监控GPU状态

```bash
watch nvidia-smi -l 1

# 目标指标
GPU-Util: >90%
Memory: >80%
```

---

## 完整配置示例 (2GPU)

复制这段到 `conf/tuning/train_vits_2gpu.yaml`:

```yaml
##########################################################
#                  TTS MODEL SETTING                     #
##########################################################
tts: vits
tts_conf:
    generator_type: vits_generator
    generator_params:
        hidden_channels: 192
        # ... 其他参数保持原样 ...
    discriminator_type: hifigan_multi_scale_multi_period_discriminator
    discriminator_params:
        scales: 1
        # ... 其他参数保持原样 ...

##########################################################
#            OPTIMIZER & SCHEDULER SETTING               #
##########################################################
optim: adamw
optim_conf:
    lr: 2.5e-4
    betas: [0.8, 0.99]
    eps: 1.0e-9
    weight_decay: 0.0
scheduler: exponentiallr
scheduler_conf:
    gamma: 0.999875

optim2: adamw
optim2_conf:
    lr: 2.5e-4
    betas: [0.8, 0.99]
    eps: 1.0e-9
    weight_decay: 0.0
scheduler2: exponentiallr
scheduler2_conf:
    gamma: 0.999875

##########################################################
#                OTHER TRAINING SETTING                  #
##########################################################
batch_bins: 8000000
batch_type: numel
num_workers: 16
use_amp: true
cudnn_benchmark: true

# 保持其他参数不变...
num_iters_per_epoch: 1000
max_epoch: 500
accum_grad: 1
grad_clip: -1
log_interval: 50
keep_nbest_models: 10
seed: 777
```

---

## 效果验证

训练开始后检查:

```
✓ GPU利用率: 应该 >90% (nvidia-smi)
✓ 内存占用: 应该 >80% 
✓ Loss曲线: 应该平稳(看tensorboard)
✓ 加速倍数: 用时间比较
  - 单GPU: 100k步 14天
  - 2GPU: 100k步 8-9天 (✓ 1.6-1.75x)
```

---

## 进阶配置 (可选)

如果想进一步优化:

```yaml
# 选项1: 梯度累积(更稳定的GAN)
accum_grad: 2               # 每2步更新
batch_bins: 8000000         # 保持不变

# 选项2: 更大batch(4GPU)
batch_bins: 16000000        # 增加到16M
lr: 3.6e-4                  # lr *= sqrt(3.2)

# 选项3: 极限配置(显存充足的情况)
batch_bins: 20000000        # 再增加
lr: 4.0e-4
accum_grad: 1
```

---

## 成功指标检查表

- [ ] nvidia-smi显示GPU都在被使用
- [ ] 内存占用每个GPU都>75%
- [ ] loss曲线第一个epoch内开始下降
- [ ] 没有NaN出现
- [ ] 实际加速达到预期 (1.8-2.0x for 2GPU)

---

## 遇到问题时

```
1. Loss变NaN
   → 修改lr为原来的80%并重启

2. 显存不足OOM
   → batch_bins: 8000000 → 5000000

3. 加速不明显
   → num_workers: 16 → 32
   → batch_bins增加更多

4. 训练挂了
   → 检查是否有梯度explosion
   → 可尝试关闭AMP: use_amp: false
```

---

*快速参考 - 详细信息见 VITS_MULTI_GPU_TRAINING_ACCELERATION.md*
