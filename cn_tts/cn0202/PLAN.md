# cn0202 Chinese VITS training plan

## Goal and decisions
Deploy an independent ESPnet2 single-speaker Chinese text-to-waveform experiment at `/app/tts_tr/tr/cn0202`. Keep `/app/tts_tr/data/cn0202` read-only. Reuse the proven jingshanghe supervision, recovery and immutable snapshot design, replacing the Japanese frontend with ESPnet CSMSC's `pypinyin_g2p_phone` (initials + tone-bearing finals). Preserve neutral-tone behavior of the pinned frontend. Train from random initialization; Japanese weights and speaker embeddings are not used.

The 2026-11-15 header audit found 10,298 recordings, 10.9599 hours, all 44.1 kHz, 10,000 mono and 298 stereo, duration 0.46–18.482 seconds. `merge_report.json` identifies 10,000 `csmsc_fish_remote_full` and 298 `0202cn` recordings. A single-speaker run on all data requires confirmation these are the same voice. If different, choose a separate source subset or a separately designed Chinese base/fine-tuning experiment. Never merge different voices silently. Existing GPU services must remain running; select one shared L20 explicitly, with bounded CPU threads.

## Model and schedule
Use pinned ESPnet commit `b5b372ab9e065caf8b4f5ee14436b59ca3f28766` and the actual CSMSC VITS configuration: hidden 192, 6 Conformer text blocks, 2 attention heads, stochastic duration predictor, 4 flows, integrated HiFiGAN decoder, 22.05 kHz, FFT 1024/hop 256, 80 mel bins. Separate generator/discriminator AdamW optimizers, lr 0.0002, betas [0.8,0.99], eps 1e-9; loss weights mel45, feature2, KL1, duration1, adversarial1. FP32, one GPU, dynamic batch_bins1,500,000; dev750,000; workers4; seed777.

500 updates constitute a scheduling epoch, not a complete pass through all recordings. LR decay per epoch is sqrt(0.999875), preserving the Japanese schedule per update. Maximum1200 epochs/600k updates; initial training target800 epochs/400k updates (updated by user request on2026-11-15), review at50k/100k/200k/300k/400k; extend to1200 epochs/600k only after a later decision. No automatic claim of speech quality from losses or iteration count. First validate a real500-update checkpoint and resume boundary. Snapshot epochs1,2,10,20,50,100,200,300,400,600,800,1000,1200. Keep recent6 epoch weights; full recovery states at1,100,200,400,800,1200; latest full checkpoint every500 updates. Supervisor segments at most10 epochs and keeps a previous full checkpoint. Stop submitting new segments below20GB free disk.

## Preprocessing and frontend contract
Strict UTF-8 `id:text` parsing, unique IDs and exact WAV/text identity, provenance metadata from merge_manifest. Hash raw WAVs, metadata and text into the source contract before publication. Accept mono/stereo; downmix stereo by channel mean, reject cancellation, silence, nonfinite audio or >1% near-clipped samples. Accept0.4–25s. Resample with scipy resample_poly and save actual22.05kHz mono PCM16 files; wav.scp must reference these files. Attenuate only resampling overshoot; do not normalize loudness or trim recordings automatically.

Normalize NFKC and Arabic numbers through pinned cn2an, canonicalize punctuation. Reject unsupported Latin words/unknown symbols with an explicit rejected-records report; do not fabricate pronunciation. One observed record contains `color`;19 contain digits. Keep original and normalized text. Runtime clients must call bundled `frontend.normalize_text` before Text2Speech (cleaner none). Snapshot includes the frontend and dependency metadata. This baseline frontend preserves lexical tones but does not implement a dedicated contextual tone-sandhi model; listening review must cover 一/不/third tones, polyphones and neutral tones.

Group duplicates transitively using normalized text, raw audio hash and converted audio hash, then deterministic90/5/5 group splitting. Build vocabulary from frontend symbols across the text inventory (no held-out audio statistics); reject unknown/unpronounceable output. Publish checksummed data manifest, split files, rejection reasons, source breakdown, frontend report and token list. Dev for periodic listening; eval remains reserved for final evaluation.

## Implementation and verification checklist
- [x] Tests: malformed/missing pairs, raw isolation, real stereo resampling, number normalization, unsupported English, transitive duplicate split isolation, checksum tampering, frozen configuration and portable snapshot/recovery checks.
- [x] Implement preprocessing + shared Chinese inference normalizer; adapt supervisor and snapshot publisher under this directory.
- [x] Build isolated remote venv/source (no modifications to service environments), compile monotonic alignment, run pip check and CUDA/frontend smoke checks.
- [x] Deploy source with content hashes; audit corpus, prepare normalized data/tokens and native ESPnet statistics.
- [x] Confirm corpus speaker identity before full voice training and validate its first500-update checkpoint. Synthetic native GAN checkpoint/resume/snapshot/synthesis integration already passed at2→4 updates (2026-11-15).
- [x] Save observed dependency lock, server evidence, final configuration, source/split reports and running instructions locally.

## Old recipe audit
The parent `run.sh` uses the non-GAN trainer and incompatible arguments, and does not actually collect statistics. The old YAML contains parameters unsupported by ESPnet VITS. Its audio conversion is disconnected from the wav.scp preparation, and its CSMSC converter cannot reconstruct Chinese text reliably from phoneme TextGrids. Preserve these historical files; use this independent directory for the deployed experiment.

## Observed deployment result — 2026-11-15

10,295 usable clips (10.9566 hours), 9,265 train / 515 dev / 515 eval;190 tokens. Three text exclusions: `cn0202_002365` (full-width P), `cn0202_002762` (full-width B), `cn0202_010245` (color). All preserved in rejected.json and original corpus. Chinese frontend report has no errors. Native statistics and all11 regression tests passed, as did CUDA backward/compiled alignment and synthetic GAN2→4-update full resume and portable synthesis. The final frozen experiment/data/shape identities and absence of duplicate leakage were verified. No production speaker checkpoint or full training run exists yet: the two merged source datasets still require same-speaker confirmation.

## Speaker confirmation and training start — 2026-11-15

The user confirmed that both merged sources contain the same target voice and authorized training on both. The confirmed experiment is `cn0202_vits_phone_confirmed_v1`, using the same audited10,295 usable clips and3 documented exclusions. The original supervisor targeted400 scheduling epochs/200,000 GAN updates on GPU0. The current target is800 scheduling epochs/400,000 updates on physical GPU5; the frozen upper bound remains1200 epochs/600,000 updates. The original unconfirmed experiment remains as a preparation/validation record. See `reports/RUNNING-2026-11-15.md` for verified live progress and artifact paths.

## Stage budget change — 2026-11-15

At the user’s request, the Chinese launch-stage target is now800 scheduling epochs /400,000 updates, matching the Japanese stage budget. The existing immutable configuration already allows1200 epochs /600,000 updates, so the model, optimizer, scheduler and dataset contracts do not change. The supervisor is relaunched with `CUDA_VISIBLE_DEVICES=5` and `--until-epoch 800`, restoring full optimizer/scheduler state from the latest verified checkpoint. A later extension to600k uses `--until-epoch 1200` after the running supervisor exits; do not launch overlapping trainers. The600k upper bound is available, not automatically scheduled. See `reports/target400k-change.json` and `reports/target400k-verified.json`.

## Frontend version 2 — 2026-12-07

Listening in the iOS client showed wrong readings of polyphonic characters. The cause is in the labels: `pypinyin_g2p_phone` reads 银行行长 as `yin2 xing2 xing2 zhang3`, so the first experiment was trained on phones that disagree with the audio wherever pypinyin lacks a phrase. The frontend now takes dictionary phrases first, g2pW for other characters when pypinyin lists the reading, and writes phones during `prepare` (README, "Chinese frontend"). The model, optimizer and schedule are unchanged.

Not done by this change: no data has been prepared with version 2 and nothing has been trained. `cn0202_vits_phone_confirmed_v1` and its snapshots remain version 1. A new run needs `bootstrap.sh` on the server for the g2pW dependencies, then `prepare` with new `--data-name` and `--name`. The token list is rebuilt from the corpus and may differ from the 190 tokens of version 1, which also matters to clients that embed the token table.
