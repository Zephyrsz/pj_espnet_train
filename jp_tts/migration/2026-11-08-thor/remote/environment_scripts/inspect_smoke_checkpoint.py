"""Read the locally generated checkpoint with safe loading only."""
import json
from pathlib import Path
import sys

import torch

root = Path('/app/jp_tts_tr')
expected_epoch = int(sys.argv[1])
path = root / 'exp/jsut_vits_smoke/checkpoint.pth'
states = torch.load(path, map_location='cpu', weights_only=True)
reporter = states['reporter']
assert reporter['epoch'] == expected_epoch, reporter.keys()
assert len(states['optimizers']) == 2
optimizer_steps = []
for optimizer in states['optimizers']:
    steps = [float(s['step']) for s in optimizer['state'].values() if 'step' in s]
    assert steps and min(steps) >= 10 * expected_epoch
    optimizer_steps.append(dict(min=min(steps),max=max(steps),parameters_with_state=len(steps)))
assert all(torch.isfinite(t).all() for t in states['model'].values()
           if torch.is_tensor(t) and t.is_floating_point())
print(json.dumps(dict(status='passed', checkpoint=str(path), epoch=expected_epoch,
                      optimizers=optimizer_steps, model_tensors=len(states['model']),
                      finite_model_tensors=True), indent=2))
