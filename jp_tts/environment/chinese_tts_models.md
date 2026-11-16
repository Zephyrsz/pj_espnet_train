# ESPnet Chinese TTS Checkpoints for Fine-Tuning

Source: `espnet_model_zoo/table.csv`, queried from the local ESPnet Model Zoo checkout.
The seven rows below are distinct CSMSC archive URLs; aliases that point to the same
archive are grouped together. The two entries marked `valid=false` in the registry are
not included.

| Model ID | Architecture | Rate | Recipe/config | Fine-tuning path | Main distinction |
|---|---|---:|---|---|---|
| `kan-bayashi/csmsc_tacotron2` | Tacotron 2, autoregressive | 24 kHz | Public: `egs2/csmsc/tts1/conf/tuning/train_tacotron2.yaml` | Adapt `egs2/jvs/tts1/conf/tuning/finetune_tacotron2.yaml`; load weights with `--init_param ...:tts:tts` | Attention-based text-to-mel model; a practical teacher for duration extraction |
| `kan-bayashi/csmsc_transformer` | Transformer TTS, autoregressive | 24 kHz | Public: `egs2/csmsc/tts1/conf/tuning/train_transformer.yaml` | No CSMSC fine-tune preset; adapt a Transformer fine-tune config such as `egs2/cmu_arctic/tts1/conf/tuning/finetune_transformer.yaml` | Transformer encoder-decoder with guided attention; keep the checkpoint's exact architecture and frontend |
| `kan-bayashi/csmsc_fastspeech` | FastSpeech, non-autoregressive | 24 kHz | Public: `egs2/csmsc/tts1/conf/tuning/train_fastspeech.yaml` | No CSMSC fine-tune preset; prepare compatible durations/teacher targets, then adapt a FastSpeech recipe | Fast inference; duration supervision/alignment is required |
| `kan-bayashi/csmsc_fastspeech2` | FastSpeech 2, non-autoregressive | 24 kHz | Public: `egs2/csmsc/tts1/conf/tuning/train_fastspeech2.yaml` | Adapt `egs2/jvs/tts1/conf/tuning/finetune_fastspeech2.yaml`; prepare duration targets and matching teacher outputs | Adds duration, pitch, and energy predictors; requires corresponding feature extraction/statistics |
| `kan-bayashi/csmsc_conformer_fastspeech2` | Conformer FastSpeech 2, non-autoregressive | 24 kHz | Public: `egs2/csmsc/tts1/conf/tuning/train_conformer_fastspeech2.yaml` | No matching CSMSC fine-tune preset; use the conformer architecture config plus FastSpeech2 alignment/feature pipeline | FastSpeech2 controls with Conformer encoder/decoder; cannot initialize from plain FastSpeech2 weights |
| `kan-bayashi/csmsc_vits` | VITS, adversarial end-to-end text-to-waveform | 22.05 kHz | Public: `egs2/csmsc/tts1/conf/tuning/train_vits.yaml` | Best-matched public template: `egs2/jvs/tts1/conf/tuning/finetune_vits.yaml` | One-stage waveform synthesis; recommended first candidate for compatible 22.05 kHz Chinese voice adaptation |
| `kan-bayashi/csmsc_full_band_vits` | Full-band VITS | 44.1 kHz | Public: `egs2/csmsc/tts1/conf/tuning/train_full_band_vits.yaml` | Adapt `egs2/tsukuyomi/tts1/conf/tuning/finetune_full_band_vits.yaml` | Higher-rate full-band output; 44.1 kHz config and decoder upsampling must match this checkpoint |

The registry's `fs` values above are the model sample rates. Download URLs and the
canonical tags are in [chinese_tts_models.csv](chinese_tts_models.csv); the listing
script is [list_chinese_tts_models.py](list_chinese_tts_models.py).

## Training recipes and checkpoint availability

The ESPnet recipe is public. `egs2/csmsc/tts1/README.md`, `run.sh`, the model training
YAMLs, and the corpus preparation script are in the ESPnet source tree. Its README records
the checkpoint result versions, source commit, and original training commands. Those
training recipes document how the family was trained on CSMSC; they are not all
fine-tuning recipes.

The pretrained archives are also public, but the current Zoo table points to Zenodo. The
short canonical names and long experiment-style names in the table are aliases for the
same archive, not separate checkpoints.

For fine-tuning, keep the checkpoint's original model family, `tts_conf`, frontend,
sample rate, and token inventory. `--init_param <weights>:tts:tts` initializes model
parameters; it is different from `--resume`, which restores a training run including its
optimizer state. The target recipe/config must match the checkpoint structure. Use the
checkpoint's own `config.yaml` as the source of truth, and inspect its `meta.yaml` to find
the exact model file and config paths after download.

## Model differences and fine-tuning notes

- **Tacotron 2** generates mel frames autoregressively using attention. ESPnet publishes
  a direct fine-tuning example in the JVS recipe. It is the least complicated way to
  fine-tune an attention TTS checkpoint and can also serve as a teacher for non-AR models.
- **Transformer TTS** is also autoregressive, but uses Transformer self-attention blocks
  instead of Tacotron's recurrent decoder/attention design. The general fine-tune example
  is in CMU Arctic; adapt it to the checkpoint's CSMSC configuration and Chinese frontend.
- **FastSpeech / FastSpeech 2 / Conformer FastSpeech 2** are non-autoregressive and
  predict durations to expand phonemes into acoustic frames. Fine-tuning needs compatible
  duration supervision. ESPnet's JVS example first adapts an autoregressive teacher,
  obtains durations using teacher-forced inference, then trains FastSpeech 2. FastSpeech 2
  additionally predicts pitch and energy; Conformer FastSpeech 2 changes the encoder and
  decoder blocks, so its weights/configuration must be treated as a separate architecture.
- **VITS 22.05 kHz** combines text-to-acoustic alignment and waveform generation in an
  adversarial model. The JVS VITS fine-tune instructions match its sample rate. This is the
  most direct candidate if your target is a Chinese voice and your target audio can be
  prepared at 22.05 kHz.
- **Full-band VITS 44.1 kHz** is a separate VITS configuration with different decoder
  upsampling and spectrogram settings. Use the 44.1 kHz fine-tune template; do not load its
  weights under the 22.05 kHz VITS config or resample the target and leave the config
  unchanged.

There is no CSMSC-specific fine-tune YAML for each of the seven models. Public fine-tune
examples are task/model templates from JVS, CMU Arctic, and Tsukuyomi. Adapt one only after
comparing every architecture and frontend field against the downloaded checkpoint config.
The old CSMSC checkpoints were trained using ESPnet 0.9/0.10-era code; the CSMSC README
records those source versions. Loading and fine-tuning them with a newer ESPnet checkout
should be smoke-tested before a long run.

## Target corpus format

The native ESPnet2 TTS recipe expects Kaldi-style data directories. Each split (`train`,
`valid`, `eval`) normally contains:

```text
data/<split>/wav.scp      # <utterance-id> <wav path>
data/<split>/text         # <utterance-id> <UTF-8 transcript>
data/<split>/utt2spk      # <utterance-id> <speaker-id>
data/<split>/spk2utt      # <speaker-id> <utterance-id> [utterance-id ...]
```

`wav.scp` points at the raw audio; ESPnet reads it with `--feats_type raw`. Use clean,
single-channel utterances with the checkpoint's exact sample rate, or explicitly resample
to it. Keep IDs identical across files, split at speaker/session level where applicable,
and remove empty or badly clipped utterances. The exact minimum/maximum duration limits
should be chosen for the recipe and checkpoint, not copied blindly.

All seven CSMSC checkpoints were trained with phoneme tokens (`token_type: phn`) and
`pypinyin_g2p_phone`. The CSMSC recipe converts Chinese transcripts into phone sequences
such as `k a3 er3 p u3 ...`; tone-bearing phones, cleaner behavior, and token IDs must match
the pretrained vocabulary. Reuse the downloaded checkpoint's `tokens.txt` and verify that
the target transcripts produce no out-of-vocabulary phones. A character tokenizer or a
different pinyin G2P is not a drop-in replacement.

FastSpeech-family targets also need duration supervision; FastSpeech 2 variants need
compatible pitch and energy extraction/statistics. Raw transcript+audio alone is not
enough for the documented ESPnet non-AR fine-tuning path. Tacotron 2, Transformer, and VITS
are the more direct choices when only paired utterance audio and transcripts are available.

## Suggested choice

For Chinese single-speaker adaptation with paired audio/text, start with
`kan-bayashi/csmsc_vits` if you can match 22.05 kHz and the pypinyin phone inventory. Its
architecture has an ESPnet VITS fine-tune example and does not require a separate duration
teacher. If the target pipeline already uses 24 kHz mel features or needs an autoregressive
teacher, try `kan-bayashi/csmsc_tacotron2`. Choose the 44.1 kHz full-band checkpoint only
when its output rate and matching full-band recipe are deliberate requirements.

Do not start a long run until a short load/one-batch fine-tuning smoke test confirms that
the model config, checkpoint keys, token list, audio rate, and data manifests agree.
