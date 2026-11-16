# TTS Snapshot 对照台：当前设计

更新：2026-11-14。当前规范见 [共享架构](../../checkpoint_tools/docs/design.md)、[操作手册](../../checkpoint_tools/docs/handbook.md) 和 [README](../README.md)。

当前目录结构为 `data/versions`、`data/experiments.json`、`data/source_cache`、`data/runs`；端口18765，只监听127.0.0.1。共享工具独立于前端，A/B各自选择训练目录和快照，HTTP同Origin表单可登记本机目录。模型包只读挂载，裸epoch按需冻结。现有六版本与历史保留，不自动下载远程模型。

以下为2026-11-08原始草案留档，涉及自动下载、端口18766、models目录和禁止HTTP目录登记的段落已被本修订替代。

---

> 2026-11-08 实施修订（优先于下方原始草案）：用户已手动下载 100k、200k、282k、337k、573k 到 `checkpoints/versions/`，本次仅使用这 5 个版本；580k 缺失，不进行远程下载。服务端口按用户指定为 **18765**，已确认无旧隧道占用。模型实际目录为 `tts_web/data/versions/`。环境采用 Python 3.12.11、torch/torchaudio 2.11.0、NumPy 2.5.4；词典保存于本项目 resources 中。详见 README 与 implementation-status.md。

# Local Japanese TTS Snapshot Listening App

## Goal

Create a self-contained local project under `tts_web/` that uses the trained JSUT VITS snapshots on the user's Mac CPU. Preserve the existing Chinese listening UI and its snapshot selection, sequential A/B synthesis, audio playback/download, run history, and inference provenance.

## Scope

- Migrate the current `jp_tts/checkpoint_eval/web/` frontend and the required local HTTP/API behavior into `tts_web/` without making the Thor service a runtime dependency.
- Download every fixed model version currently registered by the Thor checkpoint evaluator, plus the newest completed training snapshot (`580epoch.pth` at design time). Expected set: 100k, 200k, 282k, 337k, 573k, and 580k.
- Preserve each model as a local immutable package containing its model weights, resolved inference configuration, token list, and provenance/hash metadata.
- Run a loopback-only local web service on a configurable port. Prefer `18766` by default so it does not collide with the existing SSH tunnel on `18765`.
- Provide an isolated Python 3.12 CPU environment and document setup/start commands. Use ESPnet commit `b5b372ab9e065caf8b4f5ee14436b59ca3f28766` and compatible CPU PyTorch/audio dependencies.
- Keep training files, the Thor training process, the existing remote service, and its registry unchanged.

## Architecture

`tts_web` owns the frontend, a small standard-library HTTP server, a local version registry, and generated run history. Each model is selected by an immutable ID and SHA-256 verified before first load. One CPU inference backend is cached at a time and requests are serialized, matching the existing service's bounded-memory behavior. The browser calls only same-origin endpoints on `127.0.0.1`; no CDN or external service is required at runtime.

The latest completed snapshot is included with all currently registered fixed snapshots to retain meaningful A/B comparisons. A future snapshot can be imported with a local CLI command using a completed explicit `Nepoch.pth`; the mutable training symlink and recovery checkpoint are not accepted as immutable model versions.

## UI Behavior

- Retain Japanese text input (200-character limit), preset utterances, inference parameter controls, version selectors, single-version synthesis, and sequential A/B comparison.
- Keep the current provenance display: model ID/hash, steps, CPU thread count, seed, elapsed time, warmup/load time, audio duration, and RTF.
- Keep WAV playback/download, metadata JSON download, and recent local synthesis history.
- Default A to the 100k baseline and B to the newest available local snapshot, preserving the current comparison workflow.

## Runtime and Data Layout

```text
tts_web/
  app.py / cli.py / registry.py / engine.py
  web/                    # migrated frontend
  models/<version>/       # immutable local model packages
  data/runs/<run-id>/     # WAV and JSON metadata
  .venv/                  # local Python 3.12 environment (ignored)
  requirements*.txt
```

The server binds only to loopback. It never exposes import/delete operations over HTTP. Model import remains a local CLI operation. The default port is 18766 because the existing SSH tunnel may still occupy 18765; the port can be overridden explicitly.

## Migration and Verification

Copy the existing static frontend and preserve its visible behavior. Add tests for local immutable model registration/hash verification, request validation, serialized CPU inference behavior, and same-origin API responses. Install the pinned runtime in the isolated environment, run unit/compile checks, validate every downloaded model package against its remote SHA-256, and synthesize a short Japanese sentence with each snapshot. Verify returned WAV metadata and the browser UI's six model choices, A/B flow, history, and error state. Do not claim quality or real-time performance from one smoke sentence; report measured RTF separately for each snapshot and CPU environment.

## Open Constraints

- The local host currently has Python 3.14 but no PyTorch, ESPnet, NumPy, YAML, or soundfile packages. The isolated Python 3.12 environment is needed because the available CPU inference stack must be installed and checked as a compatible set.
- Six model files are approximately 2.2 GB in aggregate, before runtime dependencies and generated audio.
- The 580k snapshot is the newest completed weight at design time; training may continue and produce newer snapshots later.
- This is a local CPU test app. Core ML/ANE conversion and iOS deployment remain out of scope.
