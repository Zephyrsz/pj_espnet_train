> 实施修订：按用户后续指示停止远程下载，改用 `checkpoints/versions/` 的 5 个本地包；服务使用 18765；注册目录使用 data/versions。六版本同步任务由手动下载后的本地 manifest 校验替代。以下保留原计划作为设计依据，当前验收范围以 README 和 implementation-status.md 为准。

# Local TTS Web Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a self-contained Mac CPU Japanese TTS web app in `tts_web/` with the existing listening UI and six immutable JSUT VITS snapshots.

**Architecture:** Keep a dependency-light Python HTTP/API layer, local immutable snapshot registry, one cached CPU ESPnet backend, and the existing same-origin frontend. A one-time Thor sync utility downloads the five registered packages and the explicit completed `580epoch.pth`, then verifies all SHA-256 values before publication.

**Tech Stack:** Python 3.12, ESPnet commit `b5b372ab9e065caf8b4f5ee14436b59ca3f28766`, CPU PyTorch, Python standard-library HTTP/unittest, vanilla HTML/CSS/JavaScript, `uv` managed virtual environment.

**Spec:** `tts_web/docs/design.md`

## Global Constraints

- Bind only to `127.0.0.1` and default to port `18766` so the existing `18765` SSH tunnel remains intact.
- Use CPU inference with a two-thread default and serialize synthesis requests.
- Include `jsut-100k`, `jsut-200k`, `jsut-282k`, `jsut-337k`, `jsut-573k`, and `jsut-580k` as immutable local versions.
- Reject mutable `latest.pth` and recovery `checkpoint.pth` as snapshot imports.
- Preserve the UI's 200-character input limit, fixed-seed same-parameter A/B synthesis, audio/JSON downloads, recent history, and provenance.
- Do not alter the Thor training run or the existing remote evaluator.
- Keep downloaded models, virtual environments, and generated WAVs out of source control candidates; this workspace is not a Git repository.

---

### Task 1: Local immutable model registry

**Files:**
- Create: `tts_web/registry.py`
- Create: `tts_web/tests/test_registry.py`

**Interfaces:**
- `Registry(root: Path)` creates/uses `root/versions` and `root/runs`.
- `Registry.list() -> list[dict]` returns verified manifest metadata sorted by steps descending.
- `Registry.get(version: str) -> dict` validates IDs and loads a published manifest.
- `Registry.verify(version: str) -> dict` checks every manifest SHA-256 before model loading.
- `Registry.import_package(package: Path, version: str, label: str) -> dict` publishes a complete package atomically and rejects existing IDs.

- [ ] **Step 1: Write failing registry tests** for ID validation, descending list ordering, SHA mismatch rejection, and immutable duplicate rejection.
- [ ] **Step 2: Run `python3 -m unittest tts_web.tests.test_registry -v`** and confirm tests fail because the registry module is missing.
- [ ] **Step 3: Implement the minimal registry** with temp staging, SHA-256 verification, manifest JSON, and atomic rename.
- [ ] **Step 4: Re-run registry tests** and confirm all pass.

### Task 2: CPU inference engine and local HTTP API

**Files:**
- Create: `tts_web/engine.py`
- Create: `tts_web/server.py`
- Create: `tts_web/cli.py`
- Create: `tts_web/tests/test_service.py`

**Interfaces:**
- `validate(payload) -> (version, text, params)` enforces the existing API limits and parameter bounds.
- `Evaluator(registry, threads=2, backend_factory=None)` provides `health()`, `synthesize(payload)`, `history()`, and `run_path(run_id)`.
- `create_server(("127.0.0.1", port), evaluator)` serves the API and static assets from `web/`.
- `cli.py serve --data-root PATH --host 127.0.0.1 --port 18766 --threads 2` starts the local app.
- `cli.py list --data-root PATH` lists versions; `cli.py import --data-root PATH --package PATH --id ID --label LABEL` adds a prepared immutable package.

- [ ] **Step 1: Write failing service tests** for health, same-origin synthesis, malformed/wrong-origin rejection, WAV storage, serialized busy response, and recent history.
- [ ] **Step 2: Run the new tests** and confirm they fail because the local service modules are absent.
- [ ] **Step 3: Implement validation, evaluator, API routes, loopback-only binding, and static file serving** using standard-library HTTP primitives.
- [ ] **Step 4: Re-run service and registry tests** and confirm all pass without installing ESPnet in the test environment by injecting a deterministic test backend.

### Task 3: Migrate listening UI and end-to-end local workflow

**Files:**
- Create: `tts_web/web/index.html`
- Create: `tts_web/web/app.js`
- Create: `tts_web/web/style.css`
- Create: `tts_web/tests/test_frontend_contract.py`

**Interfaces:**
- Browser endpoints remain `/api/health`, `/api/models`, `/api/synthesize`, `/api/runs`, `/api/runs/<id>`, and `/api/runs/<id>/audio`.
- The UI uses the current API payload keys and displays latest model by steps while retaining the 100k baseline default for A.

- [ ] **Step 1: Write a failing frontend contract test** that requires the six initial model IDs, all three static assets, and the A/B, audio, metadata, and history controls.
- [ ] **Step 2: Run the test** and confirm it fails because the local `web/` directory is missing.
- [ ] **Step 3: Migrate the existing frontend assets** from `jp_tts/checkpoint_eval/web/` into `tts_web/web/`; change only defaults or copy that need to describe a local CPU service.
- [ ] **Step 4: Run the contract test and `node --check tts_web/web/app.js`** and confirm both pass.

### Task 4: Thor snapshot synchronization and runtime setup

**Files:**
- Create: `tts_web/sync_snapshots.py`
- Create: `tts_web/requirements-cpu.txt`
- Create: `tts_web/.gitignore`
- Create: `tts_web/README.md`
- Modify: `tts_web/tests/test_registry.py`

**Interfaces:**
- `sync_snapshots.py --thor-project PATH --versions jsut-100k,...,jsut-580k` fetches exact remote immutable packages and the completed 580 epoch model, and writes them under `tts_web/models/`.
- Sync reads remote credentials only through the existing Thor connector/config; it does not print credentials or write them into the project.
- Requirements pin the compatible CPU inference runtime and the ESPnet source commit.

- [ ] **Step 1: Add failing tests** for sync manifest expectations and refusal to publish when a downloaded file hash differs from the remote manifest.
- [ ] **Step 2: Run the tests** and confirm they fail because the sync validation is not implemented.
- [ ] **Step 3: Implement staged download and validation**: query remote model manifests, download registered packages plus `580epoch.pth`, create a 580k package from the frozen experiment config/token list, verify SHA-256, then atomically publish.
- [ ] **Step 4: Create the local runtime** with `uv python install 3.12`, `uv venv --python 3.12 .venv`, and install the pinned CPU requirements; record Python, torch, and ESPnet versions in a generated local `runtime.json`.
- [ ] **Step 5: Run sync and verify all six model hashes** against the remote manifests and the 580 epoch source hash.

### Task 5: Real CPU synthesis, browser validation, and operator documentation

**Files:**
- Modify: `tts_web/README.md`
- Create: `tts_web/tests/test_snapshot_smoke.py`
- Generated: `tts_web/reports/2026-11-08/`

- [ ] **Step 1: Add a smoke command** that loads each local snapshot on CPU, synthesizes one Japanese sentence, validates mono 22,050 Hz PCM16 WAV output, and records elapsed time, audio duration, RTF, and model SHA.
- [ ] **Step 2: Run the smoke test across all six snapshots** and capture any incompatibility as a failing result instead of silently skipping that version.
- [ ] **Step 3: Start the local server on `127.0.0.1:18766`** and verify health and all six model entries.
- [ ] **Step 4: Verify the visible browser UI** supports A/B synthesis, playback/download, and local history; save a screenshot under the report directory.
- [ ] **Step 5: Document exact setup/start/stop commands, snapshot sizes/hashes, CPU RTF measurements, and the fact that these measurements are not iPhone or Core ML results.**

## Execution Notes

Run tasks inline in dependency order with TDD red/green cycles. Use the Thor connection only to read/copy registered snapshots and the latest completed epoch model. Do not restart the remote service or stop training. The workspace has no Git metadata, so validation artifacts and the plan are saved as files without commit operations.
