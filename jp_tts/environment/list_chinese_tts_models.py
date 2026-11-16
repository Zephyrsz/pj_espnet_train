#!/usr/bin/env python3
"""List distinct Chinese ESPnet TTS checkpoints from the model-zoo registry."""

import argparse
import csv
import shlex
import sys
from pathlib import Path


FIELDS = ("model_tag", "aliases", "corpus", "fs", "valid", "url", "download_command")


def select_models(rows, include_invalid=False):
    """Filter Chinese TTS rows and group aliases that share one checkpoint URL."""
    grouped = {}
    for row in rows:
        if row.get("task", "").strip().lower() != "tts":
            continue
        if not row.get("lang", "").strip().lower().startswith("zh"):
            continue
        if not include_invalid and row.get("valid", "").strip().lower() == "false":
            continue

        url = row.get("url", "").strip()
        if not url:
            continue
        item = grouped.setdefault(
            url,
            {
                "aliases": set(),
                "corpus": row.get("corpus", ""),
                "fs": row.get("fs", ""),
                "valid": row.get("valid", ""),
                "url": url,
            },
        )
        name = row.get("name", "").strip()
        if name:
            item["aliases"].add(name)

    models = []
    for item in grouped.values():
        aliases = sorted(item.pop("aliases"), key=lambda name: (len(name), name))
        model_tag = aliases[0] if aliases else ""
        models.append(
            {
                "model_tag": model_tag,
                "aliases": aliases,
                **item,
                "download_command": "espnet_model_zoo_download --unpack true "
                + shlex.quote(model_tag),
            }
        )
    return sorted(models, key=lambda item: (item["corpus"], item["model_tag"]))


def load_rows(table_path=None):
    """Read rows from an explicit CSV or the installed espnet_model_zoo table."""
    if table_path is None:
        try:
            from espnet_model_zoo.downloader import ModelDownloader
        except ImportError as exc:
            raise RuntimeError(
                "espnet_model_zoo is required; install it or pass --table PATH"
            ) from exc
        return ModelDownloader().get_data_frame().to_dict(orient="records")

    with Path(table_path).expanduser().open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(models, stream):
    writer = csv.DictWriter(stream, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(
        {**model, "aliases": ", ".join(model["aliases"])} for model in models
    )


def write_text(models, stream):
    if not models:
        print("No Chinese TTS checkpoints found.", file=stream)
        return
    for index, model in enumerate(models, start=1):
        print(f"[{index}] {model['model_tag']}", file=stream)
        print(f"    corpus: {model['corpus'] or 'unknown'}", file=stream)
        print(f"    sample rate: {model['fs'] or 'unknown'} Hz", file=stream)
        print(f"    valid: {model['valid'] or 'unspecified'}", file=stream)
        if len(model["aliases"]) > 1:
            print(f"    aliases: {', '.join(model['aliases'])}", file=stream)
        print(f"    checkpoint: {model['url']}", file=stream)
        print(f"    download: {model['download_command']}", file=stream)
        if index != len(models):
            print(file=stream)
    print(
        "\nNote: listing is based on registry metadata; verify architecture, token list, "
        "frontend, and checkpoint compatibility with your finetuning recipe.",
        file=stream,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--table",
        help="CSV registry path (default: the table packaged with espnet_model_zoo)",
    )
    parser.add_argument(
        "--include-invalid",
        action="store_true",
        help="include rows marked valid=false in the registry",
    )
    parser.add_argument(
        "--csv", action="store_true", help="write machine-readable CSV instead of text"
    )
    args = parser.parse_args(argv)

    try:
        models = select_models(load_rows(args.table), include_invalid=args.include_invalid)
    except (OSError, RuntimeError, csv.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.csv:
        write_csv(models, sys.stdout)
    else:
        write_text(models, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
