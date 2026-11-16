#!/usr/bin/env python3
"""Bounded GPU backward and compiled alignment checks, independent of training."""
import json
import os
from pathlib import Path


def main():
    import numpy as np
    import torch
    from espnet2.gan_tts.vits.monotonic_align import is_cython_avalable,maximum_path
    from frontend import phonemes
    assert torch.cuda.is_available(), 'CUDA unavailable'
    torch.set_num_threads(2)
    assert is_cython_avalable, 'Compiled monotonic alignment unavailable'
    x=torch.randn(2,1,22050,device='cuda',requires_grad=True)
    conv=torch.nn.Conv1d(1,16,7,padding=3).cuda()
    y=conv(x)
    spec=torch.stft(x[:,0],1024,256,window=torch.hann_window(1024,device='cuda'),return_complex=True)
    matrix=torch.randn(64,64,device='cuda',requires_grad=True)
    loss=y.square().mean()+spec.abs().mean()+(matrix@matrix.T).square().mean()
    loss.backward();torch.cuda.synchronize()
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
    alignment=maximum_path(torch.randn(1,20,5,device='cuda'),torch.ones(1,20,5,device='cuda'))
    assert alignment.shape==(1,20,5) and alignment.sum().item()==20
    symbols=phonemes('今天是2026年11月15日，我们一起学习中文。')
    assert symbols and any(any(c.isdigit() for c in token) for token in symbols)
    result=dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,cuda_build=torch.version.cuda,
                selected_device=os.environ.get('CUDA_VISIBLE_DEVICES'),conv_matmul_stft_backward=True,
                compiled_monotonic_alignment=True,chinese_frontend=True,phonemes=symbols)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
