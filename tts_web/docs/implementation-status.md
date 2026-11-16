> 2026-11-14 多训练目录重构已实施。当前模块划分、挂载与CLI以 [README](../README.md) 和 [新验收报告](../../checkpoint_tools/reports/2026-11-14/verification.md) 为准。下面保留首次迁移记录。

# Local TTS implementation ledger — 2026-11-08

Plan: `docs/superpowers/plans/2026-11-08-local-tts-web.md`.

- Existing registry, evaluator, HTTP API, and frontend migrated from `jp_tts/checkpoint_eval/` in the prior session; initial 12 tests pass.
- User downloaded registered packages into `/Users/rgwei/pj/pj_my/pj_espnet_train/checkpoints/versions`.
- Five local versions exist: 100k, 200k, 282k, 337k, 573k. All original manifest hashes checked and immutable copies imported to `tts_web/data/versions`.
- Ruling: proceed with the five available versions; 580k is absent locally, and prior user instruction stopped automatic snapshot downloads. Do not contact Thor to fetch it.
- Ruling: run on requested `127.0.0.1:18765`, currently free; retain configurable CLI port and loopback-only binding.
- Runtime correction: the pinned ESPnet commit requires torch/torchaudio 2.11 and NumPy 2.x. Replace the incompatible draft 2.6/NumPy 1.26 pins with torch/torchaudio 2.11.0 and NumPy 2.5.4; installation completed in Python 3.12.11 `.venv`.
- Import integrity regressions added: corruption against source manifest and unsafe manifest filename must fail before publishing. Both red failures reproduced and green verified after fix.
- Real CPU smoke: all five snapshots produced valid mono 22,050 Hz PCM16 WAVs; RTF 0.1085–0.1257 on Apple M5 Max, two CPU threads. See reports/2026-11-08/snapshot-smoke.json.
- Browser: five version choices, default A=100k/B=573k, sequential fixed-seed A/B completed, playback entered playing state, WAV and JSON downloaded and byte-compared with saved runs. Screenshot saved under reports/2026-11-08/listening-page.png.
- Fixed metadata response to include Content-Disposition: attachment after browser download did not produce a download event; regression reproduced and passing.
- Fresh final checks: 17 unit tests passed; JavaScript syntax and Python compile passed; all 67 installed packages compatible.
- Local service restarted with fixes on 127.0.0.1:18765; real post-restart 573k synthesis passed; eight persisted history entries verified. See reports/2026-11-08/service-verification.json.
- Local dictionary provenance, license, SHA-256 manifest and installed runtime versions saved in resources/dictionary-manifest.json and runtime.json.
- README updated for actual five versions, source/destination paths, port 18765, start/stop, import, dependencies and performance limits.

Workspace has no Git metadata; changes remain under `tts_web` and downloaded checkpoint source is retained.

## 573k inference-only FP32 follow-up

- Added `jsut-573k-infer-fp32`, derived solely from original local 573k; original SHA unchanged.
- Pure tensor state_dict reduced 372,547,997 → 136,066,839 bytes (63.48% smaller); 33,975,197 inference parameters.
- Dedicated explicit format loader prunes training-only modules and strictly loads retained keys. Original packages retain strict full loading.
- Four paired cases: raw FP32 waveform, duration and PCM16 WAV bit-exact; maximum waveform absolute error 0. See inference-equivalence.json.
- Browser A=original 573k/B=compact FP32 completed through restarted HTTP server; playback verified; browser pair WAVs byte-identical.
- Final 21 tests passed, Python compile and JS syntax passed, 67 installed dependencies compatible.
- Screenshot: reports/2026-11-08/inference-ab-page.png. HTTP evidence: inference-http-verification.json. Operator notes: docs/573k-inference-export.md.
