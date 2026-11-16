"""Verify actual CUDA kernels, Japanese front end and VITS training imports."""
import importlib.metadata as md
import json
import platform

import jaconv
import numpy as np
import soundfile as sf
import torch
import torchaudio
from espnet2.gan_tts.vits.monotonic_align import (
    is_cython_avalable,
    maximum_path,
)
from espnet2.tasks.gan_tts import GANTTSTask
from espnet2.text.phoneme_tokenizer import PhonemeTokenizer


def main():
    assert torch.cuda.is_available(), 'CUDA unavailable'
    assert is_cython_avalable, 'Compiled monotonic alignment unavailable'
    torch.manual_seed(777)
    torch.set_num_threads(2)
    device = torch.device('cuda:0')
    # CUDA matmul, cuDNN convolution, FFT and backward are needed by VITS.
    x = torch.randn(2, 16, 1024, device=device, requires_grad=True)
    conv = torch.nn.Conv1d(16, 32, 3, padding=1).to(device)
    y = conv(x)
    loss = y.square().mean() + (y[0] @ y[0].T).square().mean() * 1e-5
    loss.backward()
    assert torch.isfinite(x.grad).all()
    spectrum = torch.stft(x.detach()[0, 0], n_fft=256,
                          window=torch.hann_window(256, device=device),
                          return_complex=True)
    assert torch.isfinite(spectrum).all()
    path = maximum_path(torch.randn(1, 16, 4, device=device),
                        torch.ones(1, 16, 4, device=device))
    assert path.shape == (1, 16, 4) and path.sum().item() == 16
    torch.cuda.synchronize()
    text = '今日は良い天気です。日本語の音声合成をテストします。'
    tokenizer = PhonemeTokenizer(g2p_type='pyopenjtalk_accent_with_pause')
    tokens = tokenizer.text2tokens(jaconv.normalize(text))
    assert len(tokens) > 10 and all(isinstance(t, str) for t in tokens)
    # Exercise the torchaudio native operations, rather than just importing it.
    resampled = torchaudio.functional.resample(torch.randn(1, 22050), 22050, 16000)
    assert resampled.shape[-1] == 16000
    result = {
        'status': 'passed', 'machine': platform.machine(),
        'python': platform.python_version(), 'torch': torch.__version__,
        'torchaudio': torchaudio.__version__, 'cuda_build': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0),
        'compute_capability': torch.cuda.get_device_capability(0),
        'cuda_arch_list': torch.cuda.get_arch_list(),
        'cudnn': torch.backends.cudnn.version(),
        'cuda_conv_matmul_stft_backward': True, 'monotonic_align_cython': True,
        'gan_tts_task_import': GANTTSTask.__name__,
        'japanese_g2p_token_count': len(tokens), 'japanese_g2p_sample': tokens[:30],
        'torchaudio_resample': True, 'libsndfile': sf.__libsndfile_version__,
        'numpy': np.__version__,
        'packages': {p: md.version(p) for p in
                     ('espnet', 'pyopenjtalk', 'jaconv', 'pyworld', 'Cython')},
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
