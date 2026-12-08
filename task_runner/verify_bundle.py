"""Exercise the deployed recipe with synthetic inputs in this stage directory."""
from array import array
import json
from math import pi, sin
import os
from pathlib import Path
import subprocess
import sys
import wave

import yaml
from tts_task.__main__ import load_pipeline

stage = Path(__file__).resolve().parent
root = stage
if not (root / "runtime/bin/python3.12").is_file():
    raise SystemExit("Run from inside the task directory")

pipeline = load_pipeline()
assert Path(pipeline.__file__).resolve().is_relative_to(root / "runtime")
from prepare_data import SOURCE_COUNT, SOURCE_SHA256, inventory_source
from snapshots import inspect_checkpoint, _verify_snapshot

raw = root / "input/validation-synthetic"
(raw / "wav").mkdir(parents=True)
lines = []
sample_rate = 44100
count = 40
for i in range(count):
    uid = f"jingshanghe_{i + 1:06d}"
    text = f"試験{i + 1}です。"
    lines.append(f"{uid}:{text}\n")
    samples = array("h", (int(5000 * sin(2 * pi * (210 + i) * n / sample_rate))
                          for n in range(int(0.6 * sample_rate))))
    if sys.byteorder != "little":
        samples.byteswap()
    with wave.open(str(raw / "wav" / (uid + ".wav")), "wb") as audio:
        audio.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        audio.writeframes(samples.tobytes())
(raw / "transcript_utf8.txt").write_text("".join(lines), encoding="utf-8")
assert Path(sys.executable).resolve().is_relative_to(root)
import espnet2
import torch
import pyopenjtalk
assert all(Path(module.__file__).resolve().is_relative_to(root)
           for module in (espnet2, torch, pyopenjtalk, yaml))
assert not any(p.startswith("/app/jp_tts_tr/.venv/") for p in sys.path)
_, included_digest = inventory_source(root / "input/jingshanghe", SOURCE_COUNT)
assert included_digest == SOURCE_SHA256
print(f"[smoke] bundled corpus verified: {SOURCE_COUNT}", flush=True)
_, digest = inventory_source(raw, count)

name = "jingshanghe_bundle_smoke"
environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2")
def run(action, *args):
    print(f"[smoke] {action} {' '.join(str(arg) for arg in args)}", flush=True)
    subprocess.run(
        [str(stage / "tts-runner"), action, "--name", name, "--data-name", name,
         "--min-free-gb", "8", *map(str, args)],
        env=environment, check=True,
    )

run("check")
run("prepare", "--source", raw, "--source-sha256", digest, "--expected-count", count,
    "--batch-bins", 50000)
exp = root / "exp" / name
config_file = exp / "train.yaml"
contract_file = exp / "experiment.json"
config = yaml.safe_load(config_file.read_text())
contract = json.loads(contract_file.read_text())
assert config == contract["config"]
config.update(num_iters_per_epoch=2, max_epoch=2, num_workers=0, log_interval=1,
              use_tensorboard=False)
contract["config"] = config
config_file.write_text(yaml.safe_dump(config, sort_keys=False))
contract_file.write_text(json.dumps(contract, indent=2) + "\n")

checkpoints = []
for epoch in (1, 2):
    run("run", "--until-epoch", epoch, "--chunk-epochs", 1, "--threads", 2)
    report = inspect_checkpoint(exp / "checkpoint.pth", 2)
    assert report["epoch"] == epoch and report["train_batches"] == 2 * epoch
    manifest = _verify_snapshot(exp / "snapshots" / f"jingshanghe-{2 * epoch:06d}")
    assert manifest["epoch"] == epoch and manifest["steps"] == 2 * epoch
    assert (exp / "samples" / f"jingshanghe-{2 * epoch:06d}-dev" / "report.json").is_file()
    checkpoints.append(report)

prior = inspect_checkpoint(exp / "backup/checkpoint.previous.pth", 2)
assert prior["epoch"] == 1 and prior["train_batches"] == 2
run("status")
report = {
    "checkpoints": checkpoints, "previous_checkpoint": prior, "status": "passed",
    "synthetic_utterances": count, "fresh_and_resume": True,
    "bundled_corpus_utterances": SOURCE_COUNT, "bundled_corpus_sha256": included_digest,
    "runtime_version": sys.version.split()[0], "torch": torch.__version__,
}
(stage / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report), flush=True)
