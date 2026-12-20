"""Compare both ESPnet snapshots against exported graphs and an optional native CLI."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time
import wave
from unittest.mock import patch

import jaconv
import numpy as np
import onnxruntime as ort
import torch

from portable_tts.export_onnx import CHANNELS, HOP, MAX_FRAMES, MAX_TOKENS, RATE, graphs, read_snapshot

CASES = [
    ("こんにちは。", 777, 1.0, .667, .8),
    ("ﾃｨﾛ･フィナ〜レ。コーヒーを飲みますか？", 42, 1.2, .3, .5),
    ("十一月八日、午前九時三十分に、駅で待ち合わせましょう。料金は千二百八十円です。", 2026, .85, .8, .9),
    ("今日は、いい天気ですね。", 7, 1.0, 0., 0.),
    ("カタカナ、ひらがな。ゆっくり話します。" * 9, 23, 1.1, .667, .8),
    ("は", 18, 1.0, .667, .8),
]


def native_command(args):
    base = ["/usr/bin/sandbox-exec", "-p", "(version 1) (allow default) (deny network*)"] if args.offline_native else []
    return [*base, str(args.native.resolve())]


def verify_rejections(args):
    def rejected(package, text, output, message):
        result = subprocess.run([*native_command(args), str(package), text, str(output)],
                                env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
        assert result.returncode == 1 and message in result.stderr and not output.exists(), result

    with tempfile.TemporaryDirectory(dir=args.output) as temp:
        root = Path(temp)
        wav = root / "rejected.wav"
        rejected(args.package, " ", wav, "Expected 1-200")
        rejected(args.package, "あ" * 201, wav, "Expected 1-200")
        rejected(args.package, "。", wav, "no speakable")
        # Hardlink the unchanged large files. Write replacements via rename,
        # so the package used for the positive checks cannot be modified.
        copy = shutil.copytree(args.package, root / "package", copy_function=os.link)
        manifest = copy / "manifest.json"
        altered = json.loads(manifest.read_text())
        altered["graph_contract"] = "espnet-vits-split-v2"
        changed = root / "changed.json"
        changed.write_text(json.dumps(altered))
        changed.replace(manifest)
        rejected(copy, "こんにちは。", wav, "Unsupported model contract")
        manifest.unlink()
        os.link(args.package / "manifest.json", manifest)
        tokens = copy / "tokens.txt"
        tokens.unlink()
        tokens.write_text("broken\n")
        rejected(copy, "こんにちは。", wav, "integrity check")
    return ["blank_text", "text_over_limit", "punctuation_only", "incompatible_contract", "tampered_vocab"]


def expand(data, d):
    return np.repeat(data, d, axis=2)


def pcm(samples):
    return (np.clip(np.floor(samples.astype(np.float64) * 32768), -32768, 32767)
            .astype("<i2"))


def write_wav(path, samples):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(pcm(samples).tobytes())


def compare(actual, expected):
    assert actual.shape == expected.shape and np.isfinite(actual).all(), (actual.shape, expected.shape)
    delta = actual.astype(np.float64) - expected
    err = (float(np.abs(delta).max()), float(np.sqrt(np.mean(delta ** 2))))
    assert err[0] <= .002 and err[1] <= .0001, err
    return {"max_abs": err[0], "rmse": err[1]}


def reference_with_noise(tts, text, config):
    # Capture the noise that ESPnet actually used, including any RNG state
    # changes made by the upstream inference path before the first draw.
    noise = []

    def record(fn):
        def draw(*args, **kwargs):
            value = fn(*args, **kwargs)
            noise.append(value.clone())
            return value
        return draw

    with patch.object(torch, "randn", record(torch.randn)), patch.object(torch, "randn_like", record(torch.randn_like)):
        out = tts(text, decode_conf=config)
    if len(noise) != 2 or noise[0].shape[1] != 2 or noise[1].shape[1] != CHANNELS:
        raise ValueError("Unexpected ESPnet inference noise layout")
    return out, noise[0] * config["noise_scale_dur"], noise[1] * config["noise_scale"]


@torch.inference_mode()
def verify(args):
    torch.set_num_threads(2)
    full, fm = read_snapshot(args.full)
    compact, cm = read_snapshot(args.compact)
    assert fm["files"]["config.yaml"] == cm["files"]["config.yaml"]
    assert fm["files"]["tokens.txt"] == cm["files"]["tokens.txt"]
    meta = json.loads((args.package / "manifest.json").read_text())
    assert meta["source"]["source_model_sha256"] == fm["files"]["model.pth"]
    assert meta["source"]["files"] == cm["files"]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sessions = [ort.InferenceSession(str(args.package / "graph" / (name + ".onnx")), opts,
                                     providers=["CPUExecutionProvider"]) for name in ("encode", "decode")]
    args.output.mkdir(parents=True, exist_ok=True)
    pending = []
    for idx, (text, seed, speed, noise, dur_noise) in enumerate(CASES, 1):
        clean = jaconv.normalize(text)
        ids = full.preprocess_fn("case", {"text": text})["text"].astype(np.int64)
        np.testing.assert_array_equal(ids, compact.preprocess_fn("case", {"text": text})["text"])
        full.seed = compact.seed = seed
        config = dict(alpha=1/speed, noise_scale=noise, noise_scale_dur=dur_noise)
        expected, dn, ln = reference_with_noise(full, text, config)
        ref = compact(text, decode_conf=config)
        wav, duration = expected["wav"].numpy(), expected["duration"].numpy().astype(np.int64)
        np.testing.assert_array_equal(ref["wav"], wav)
        np.testing.assert_array_equal(ref["duration"], duration)
        assert 0 < len(ids) <= MAX_TOKENS and 0 < duration.sum() <= MAX_FRAMES
        assert wav.size == duration.sum() * HOP and np.abs(wav).max() > .01
        pending.append((idx, text, clean, ids, speed, wav, duration, dn, ln))
    encoder, decoder = graphs(compact)
    results = []
    for idx, text, clean, ids, speed, wav, duration, dn, ln in pending:
        case = args.output / f"case-{idx:02}"
        case.mkdir(exist_ok=True)
        alpha = torch.tensor([1/speed], dtype=torch.float32)
        start = time.perf_counter()
        mean, logs, dur = sessions[0].run(None, {"token_ids": ids[None], "duration_noise": dn.numpy(),
                                                 "alpha": alpha.numpy()})
        np.testing.assert_array_equal(dur.ravel(), duration)
        ort_wav = sessions[1].run(None, {"mean": expand(mean, duration), "logs": expand(logs, duration),
                                         "latent_noise": ln.numpy()})[0].ravel()
        ort_seconds = time.perf_counter() - start
        mean, logs, dur = encoder(torch.from_numpy(ids[None]), dn, alpha)
        np.testing.assert_array_equal(dur.numpy().ravel(), duration)
        wrapped = decoder(mean.repeat_interleave(torch.from_numpy(duration), dim=2),
                          logs.repeat_interleave(torch.from_numpy(duration), dim=2), ln).numpy().ravel()
        dn.numpy().astype("<f4").tofile(case / "duration.f32")
        ln.numpy().astype("<f4").tofile(case / "latent.f32")
        write_wav(case / "reference.wav", wav)
        write_wav(case / "onnx.wav", ort_wav)
        row = {"case": idx, "text": text, "normalized": clean, "token_ids": ids.tolist(),
               "durations": duration.tolist(), "speed": speed,
               "seed": CASES[idx-1][1], "noise_scale": CASES[idx-1][3], "noise_scale_dur": CASES[idx-1][4],
               "samples": wav.size, "audio_seconds": wav.size/RATE,
               "full_compact_bit_exact": True, "torch_split_vs_reference": compare(wrapped, wav),
               "onnx_vs_reference": compare(ort_wav, wav), "onnx_seconds": ort_seconds}
        if args.native:
            cmd = [*native_command(args), str(args.package.resolve()), text, str(case / "native.wav"),
                   str(speed), "--noise-dir", str(case)]
            native = json.loads(subprocess.check_output(cmd, env={"PATH": "/usr/bin:/bin"}, text=True))
            assert native["normalized"] == clean
            assert native["token_ids"] == ids.tolist()
            assert native["durations"] == duration.tolist()
            with wave.open(str(case / "native.wav"), "rb") as out:
                assert (out.getframerate(), out.getnchannels(), out.getsampwidth(), out.getnframes()) == (RATE, 1, 2, wav.size)
                native_pcm = np.frombuffer(out.readframes(wav.size), dtype="<i2")
            row["native_vs_reference"] = compare(native_pcm.astype(np.float32)/32768,
                                                  pcm(wav).astype(np.float32)/32768)
            row["native"] = {k: v for k, v in native.items() if k.endswith("_seconds") or k == "peak_rss_bytes"}
        results.append(row)
        (case / "vector.json").write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k not in ("token_ids", "durations", "text", "normalized")},
                         ensure_ascii=False), flush=True)
    report = {"platform": platform.platform(), "processor": platform.processor(), "torch": torch.__version__,
              "onnxruntime": ort.__version__, "threads": 2, "package_id": meta["package_id"], "cases": results}
    if args.native:
        report["native_network_denied"] = args.offline_native
        report["native_rejections"] = verify_rejections(args)
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("full", "compact", "package", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--offline-native", action="store_true")
    verify(parser.parse_args())
