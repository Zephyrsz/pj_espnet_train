"""Developer-only export of the validated Jingshanghe VITS inference contract."""

import argparse
import hashlib
from importlib.metadata import distribution
import json
import math
from pathlib import Path
import shutil
import tempfile

import torch
from torch import nn
from torch.nn import functional as F
from espnet2.bin.tts_inference import Text2Speech
from espnet2.gan_tts.vits.flow import ConvFlow

from checkpoint_tools.inference_weights import FORMAT, ESPNET_COMMIT, load_weights
from checkpoint_tools.registry import verify_manifest

CHANNELS, HOP, RATE = 192, 256, 22050
MAX_TOKENS, MAX_FRAMES = 512, 2048
ORT_VERSION = "1.24.4"
DICT_HASHES = {
    "char.bin": "888ee94c5a8a7a26d24ab3f1b7155441351954fd51ea06b4a2f78bd742492b2f",
    "matrix.bin": "62fd16b4f64c851d5dc352ef0d5740c5fc83ddc7c203b2b0b1fc5271969a14ce",
    "sys.dic": "ca57d9029691a70a5dfb99afc2844180256161d7130da65b1a867510e129b9a6",
    "unk.dic": "ce97851ecda075914fa3ffe7294a1ab34ee4f6d56ba6bf9197d74143b5dffbfe",
}


def inverse_spline(x, widths, heights, derivatives, bound):
    """ESPnet linear-tail inverse, keeping all elements at their original shape."""
    # Based on the Apache-licensed ESPnet VITS transform (from nflows).
    def edges(v):
        bins = v.shape[-1]
        widths = .001 + (1 - .001 * bins) * v.softmax(-1)
        interior = 2 * bound * widths.cumsum(-1)[..., :-1] - bound
        return F.pad(F.pad(interior, (1, 0), value=-bound), (0, 1), value=bound)

    cw, ch = edges(widths), edges(heights)
    d = .001 + F.softplus(F.pad(derivatives, (1, 1), value=math.log(math.expm1(.999))))
    z = x.clamp(-bound, bound)
    i = ((z.unsqueeze(-1) >= ch[..., :-1]).sum(-1) - 1).unsqueeze(-1)

    def take(v):
        return v.gather(-1, i).squeeze(-1)

    dx, dy = take(cw[..., 1:] - cw[..., :-1]), take(ch[..., 1:] - ch[..., :-1])
    d0, d1 = take(d[..., :-1]), take(d[..., 1:])
    delta = dy / dx
    y = z - take(ch[..., :-1])
    k = y * (d0 + d1 - 2 * delta)
    a, b, c = k + dy * (delta - d0), dy * d0 - k, -delta * y
    root = (2 * c) / (-b - torch.sqrt((b.square() - 4 * a * c).clamp_min(0)))
    return torch.where(x.abs() <= bound, root * dx + take(cw[..., :-1]), x)


class Encode(nn.Module):
    def __init__(self, generator):
        super().__init__()
        self.text = generator.text_encoder
        self.duration = generator.duration_predictor

    def forward(self, token_ids, duration_noise, alpha):
        x = self.text.emb(token_ids) * math.sqrt(self.text.attention_dim)
        mask = torch.ones_like(x[:, :, :1]).transpose(1, 2)
        x, _ = self.text.encoder(x, mask)
        x = x.transpose(1, 2)
        mean, logs = self.text.proj(x).chunk(2, dim=1)
        predictor = self.duration
        g = predictor.proj(predictor.dds(predictor.pre(x), mask))
        z = duration_noise
        for flow in list(reversed(predictor.flows[2:])) + [predictor.flows[0]]:
            if isinstance(flow, ConvFlow):
                a, b = z.chunk(2, dim=1)
                h = flow.proj(flow.dds_conv(flow.input_conv(a), mask, g=g))
                h = h.reshape(1, 1, flow.bins * 3 - 1, a.shape[-1]).transpose(2, 3)
                n, denom = flow.bins, math.sqrt(flow.hidden_channels)
                b = inverse_spline(b, h[..., :n] / denom, h[..., n:2*n] / denom,
                                   h[..., 2*n:], flow.tail_bound)
                z = torch.cat((a, b), dim=1)
            else:
                z = flow(z, mask, g=g, inverse=True)
        return mean, logs, (z[:, :1].exp() * alpha).ceil()


class Decode(nn.Module):
    def __init__(self, generator):
        super().__init__()
        self.flow = generator.flow
        self.decoder = generator.decoder

    def forward(self, mean, logs, latent_noise):
        z = mean + latent_noise * logs.exp()
        return self.decoder(self.flow(z, torch.ones_like(z[:, :1]), inverse=True))


def read_snapshot(folder):
    meta = json.loads((folder / "manifest.json").read_text())
    verify_manifest(folder, meta)
    tts = Text2Speech(train_config=folder / "config.yaml", device="cpu",
                      always_fix_seed=True, seed=777)
    load_weights(tts.model, folder)
    args = tts.train_args
    vocab = (folder / "tokens.txt").read_text().splitlines()
    g = tts.model.tts.generator
    if (args.tts != "vits" or args.cleaner != "jaconv" or args.g2p != "pyopenjtalk_prosody"
            or tts.fs != RATE or len(vocab) != 46 or args.token_list != vocab
            or g.text_encoder.attention_dim != CHANNELS or g.upsample_factor != HOP
            or any(getattr(g, k) is not None for k in ("spks", "spk_embed_dim", "langs"))):
        raise ValueError("Snapshot does not match the Japanese VITS pilot contract")
    return tts, meta


def graphs(tts):
    g = tts.model.tts.generator
    for m in g.modules():
        if hasattr(m, "weight_g") and hasattr(m, "weight_v"):
            nn.utils.remove_weight_norm(m)
    return Encode(g).eval(), Decode(g).eval()


def export_graphs(folder, encode, decode):
    import onnx

    folder.mkdir()
    mean = torch.zeros(1, CHANNELS, 20)
    specs = [
        ("encode", encode, (torch.arange(12)[None], torch.zeros(1, 2, 12), torch.ones(1)),
         ["token_ids", "duration_noise", "alpha"], ["mean", "logs", "durations"],
         {"token_ids": {1: "T"}, **{k: {2: "T"} for k in
                                ("duration_noise", "mean", "logs", "durations")}}),
        ("decode", decode, (mean, mean, mean), ["mean", "logs", "latent_noise"], ["waveform"],
         {**{k: {2: "F"} for k in ("mean", "logs", "latent_noise")}, "waveform": {2: "samples"}}),
    ]
    for name, model, inputs, in_names, out_names, axes in specs:
        path = folder / (name + ".onnx")
        torch.onnx.export(model, inputs, path, opset_version=17, dynamo=False,
                          input_names=in_names, output_names=out_names, dynamic_axes=axes)
        onnx.checker.check_model(str(path), full_check=True)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build_package(snapshot, destination, dictionary):
    torch.set_num_threads(2)
    tts, source = read_snapshot(snapshot)
    if source.get("weights_format") != FORMAT:
        raise ValueError("Use a verified compact FP32 snapshot as the publish source")
    export = json.loads((snapshot / "export.json").read_text())
    if source["id"] != "jingshanghe-600000-infer-fp32" or export["source_version"] != "jingshanghe-600000":
        raise ValueError("The pilot is restricted to Jingshanghe 600000")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(prefix=".portable-", dir=destination.parent) as staging:
        root = Path(staging) / "package"
        root.mkdir()
        shutil.copyfile(snapshot / "tokens.txt", root / "tokens.txt")
        frontend = root / "frontend"
        frontend.mkdir()
        for name, checksum in DICT_HASHES.items():
            shutil.copyfile(dictionary / name, frontend / name)
            if sha(frontend / name) != checksum:
                raise ValueError(f"Unsupported OpenJTalk dictionary resource: {name}")
        notices = root / "notices"
        notices.mkdir()
        shutil.copyfile(dictionary / "COPYING", notices / "OpenJTalk-dictionary.txt")
        shutil.copyfile(Path(__file__).with_name("LOCAL-USE.txt"), notices / "model.txt")
        for dep in ("espnet", "jaconv"):
            license_file = next(p for p in distribution(dep).files if p.name == "LICENSE")
            shutil.copyfile(license_file.locate(), notices / f"{dep}-LICENSE.txt")
        export_graphs(root / "graph", *graphs(tts))
        manifest = {
            "schema_version": 1, "graph_contract": "espnet-vits-split-v1",
            "model_id": "espnet.jingshanghe", "voice_id": "jingshanghe", "model_version": "600000",
            "locale": "ja-JP",
            "variant": {"format": "onnx", "precision": "fp32", "opset": 17},
            "runtime_compatibility": {"platform": "macos-arm64", "onnxruntime": ORT_VERSION, "min_macos": "14.0"},
            "frontend": {"id": "espnet-ja-openjtalk-prosody-v1", "version": "1",
                         "dictionary": "open_jtalk_dic_utf_8-1.11", "token_count": 46},
            "audio": {"sample_rate": RATE, "channels": 1, "format": "pcm_s16le", "hop": HOP},
            "limits": {"tokens": MAX_TOKENS, "frames": MAX_FRAMES, "text_codepoints": 200},
            "source": {"snapshot": source["id"], "files": source["files"],
                       "source_model_sha256": export["source_model_sha256"],
                       "espnet_commit": ESPNET_COMMIT, "torch": torch.__version__,
                       "exporter": "portable_tts-v1", "exporter_sha256": sha(Path(__file__))},
            "files": {p.relative_to(root).as_posix(): {"bytes": p.stat().st_size, "sha256": sha(p)}
                      for p in sorted(root.rglob("*")) if p.is_file()},
        }
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        manifest["package_id"] = hashlib.sha256(canonical.encode("ascii")).hexdigest()
        (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=True, indent=2) + "\n")
        root.rename(destination)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--dictionary", type=Path)
    args = p.parse_args()
    if args.dictionary is None:
        import pyopenjtalk
        args.dictionary = Path(pyopenjtalk.OPEN_JTALK_DICT_DIR.decode())
    build_package(args.snapshot, args.destination, args.dictionary)


if __name__ == "__main__":
    main()
