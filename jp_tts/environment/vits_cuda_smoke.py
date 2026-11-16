"""One synthetic G/D update with the full JVS VITS configuration.

This tests the training environment; it does not train a usable voice model.
"""
import json
from pathlib import Path
import time

import torch
import yaml
from espnet2.gan_tts.vits import VITS
from espnet2.tts.feats_extract.linear_spectrogram import LinearSpectrogram


def main():
    torch.manual_seed(777)
    torch.set_num_threads(2)
    root = Path('/app/jp_tts_tr')
    conf = yaml.safe_load((root / 'espnet/egs2/jvs/tts1/conf/tuning/finetune_vits.yaml').read_text())
    model = VITS(idim=100, odim=513, **conf['tts_conf']).cuda().train()
    gen_optim = torch.optim.AdamW(model.generator.parameters(), **conf['optim_conf'])
    dis_optim = torch.optim.AdamW(model.discriminator.parameters(), **conf['optim2_conf'])
    speech = torch.randn(1, 16384, device='cuda') * 0.05
    speech_lengths = torch.tensor([16384], device='cuda')
    feats, feats_lengths = LinearSpectrogram().cuda()(speech, speech_lengths)
    inputs = dict(text=torch.randint(1, 99, (1, 16), device='cuda'),
                  text_lengths=torch.tensor([16], device='cuda'),
                  feats=feats, feats_lengths=feats_lengths,
                  speech=speech, speech_lengths=speech_lengths)
    torch.cuda.synchronize()
    started = time.perf_counter()
    losses = {}
    for generator, optimizer, name in [(False, dis_optim, 'discriminator'),
                                       (True, gen_optim, 'generator')]:
        optimizer.zero_grad(set_to_none=True)
        loss = model(forward_generator=generator, **inputs)['loss']
        assert torch.isfinite(loss).all(), f'Nonfinite {name} loss'
        loss.backward()
        grads = [p.grad for group in optimizer.param_groups for p in group['params']
                 if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        optimizer.step()
        losses[name] = float(loss.detach())
    model.eval()
    with torch.no_grad():
        wav = model.inference(text=inputs['text'][0, :8],
                              durations=torch.ones(8, device='cuda', dtype=torch.long))['wav']
        assert wav.numel() > 0 and torch.isfinite(wav).all()
    torch.cuda.synchronize()
    result = dict(status='passed', synthetic_data=True, pretrained_checkpoint=False,
                  config='egs2/jvs/tts1/conf/tuning/finetune_vits.yaml',
                  optimizer_steps=2, losses=losses, inference_samples=wav.numel(),
                  elapsed_seconds=time.perf_counter()-started,
                  peak_torch_cuda_memory_bytes=torch.cuda.max_memory_allocated())
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
