# Manual weight download guide

Some environments (air-gapped, limited bandwidth, behind restrictive firewalls)
cannot use the auto-download mechanism. This document explains exactly where
each weight file must be placed, what to download, and how to configure the
search paths.

## Asset directory structure

By default `ds2svc` looks for weights under ``assets/`` from the project root.
Override via the environment variable ``DS2SVC_ASSETS``:

```
set DS2SVC_ASSETS=D:\my_weights
# or on Linux / macOS:
export DS2SVC_ASSETS=/data/weights
```

The expected layout:

```
assets/
├── contentvec/
│   └── content-vec-best/          # ← HF transformers format (folder with config.json + pytorch_model.bin)
├── rmvpe/
│   └── model.pt                   # ← the rmvpe checkpoint (renamed from rmvpe.pt)
├── pc_nsf_hifigan/
│   └── model.onnx                 # ← pc-nsf-hifigan ONNX (44.1k / hop512 / 128bin)
└── (fcpe is shipped inside the torchfcpe pip package — no download needed)
```

---

## 1. ContentVec

**What:** ``lengyue233/content-vec-best``, a HuggingFace `transformers`-format
HuBERT checkpoint (``config.json`` + ``pytorch_model.bin``).

**Auto-download:** ``transformers`` will download and cache this automatically
when first used. The cache lives at HuggingFace's default location
(``~\.cache\huggingface\hub\`` on Windows, ``~/.cache/huggingface/hub/`` on
Linux/macOS).

**Manual download:**

1. Visit https://huggingface.co/lengyue233/content-vec-best
2. Click "Files and versions"
3. Download **all files** (``config.json``, ``pytorch_model.bin``, etc.)
4. Place them into ``assets/contentvec/content-vec-best/``

If you already have the checkpoint in another location, you can either:
- Symlink it into the expected path, or
- Set ``DS2SVC_ASSETS`` to the parent directory (the ``content-vec-best/`` folder
  name is hardcoded).

**Alternative source:** The original ContentVec checkpoint from Tencent Music
(``contentvec_clean1.pkl``) can be converted to a HuggingFace-format checkpoint
using the script at
https://huggingface.co/lengyue233/content-vec-best/tree/main/convert.

---

## 2. rmvpe pitch extractor

**What:** The ``rmvpe.pt`` checkpoint from the RVC project.

**Auto-download:** Downloaded from HuggingFace repo
``lj1995/VoiceConversionWebUI`` (file ``rmvpe.pt``) on first use and cached as
``assets/rmvpe/model.pt``.

**Manual download:**

1. Download ``rmvpe.pt`` from one of:
   - https://huggingface.co/lj1995/VoiceConversionWebUI/blob/main/rmvpe.pt
   - Or from the RVC project release assets
   - Or extract from an existing RVC installation (``assets/rmvpe/rmvpe.pt``)
2. Place it at ``assets/rmvpe/model.pt`` (renamed from ``rmvpe.pt``).

The file is ~130 MB.

---

## 3. pc-nsf-hifigan vocoder (DDSP models only)

**What:** The ``pc-nsf-hifigan`` mel→waveform neural vocoder at 44.1 kHz / hop 512 /
128 mel bins. Two formats are accepted — **PyTorch checkpoint (preferred)** and
**ONNX** (fallback).

### PyTorch checkpoint (preferred)

**Source:** The ``model.ckpt`` file shipped with the **DiffSinger** project at
``checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/`` (this is the
officially released DiffSinger vocoder checkpoint with ``mini_nsf``).

1. Obtain the checkpoint and config from any DiffSinger repository checkout:
   - ``model.ckpt`` (~57 MB)
   - ``config.json`` (the hyperparameter file)
2. Place them at:
   - ``assets/pc_nsf_hifigan/model.ckpt``
   - ``assets/pc_nsf_hifigan/config.json``

### ONNX fallback

Extract from a legitimate OpenUTAU DiffSinger bank:

1. Obtain a legit bank with a ``dsvocoder/`` folder containing
   ``pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.onnx``.
2. Copy it to ``assets/pc_nsf_hifigan/model.onnx``.

The PyTorch backend is preferred because it gives slightly better output and
avoids ONNX import overhead, but both produce identical-quality audio.

---

## 4. fcpe pitch extractor

**No manual download needed.** FCPE is shipped inside the ``torchfcpe`` Python
package. Install it with:

```
pip install torchfcpe
```

The model weights are bundled in the package and loaded automatically.

---

## Configuration example

```yaml
# Example: placing all weights in a USB drive at D:\svc_weights
set DS2SVC_ASSETS=D:\svc_weights

D:\svc_weights\
├── contentvec\
│   └── content-vec-best\
│       ├── config.json
│       ├── pytorch_model.bin
│       └── ... (other HF files)
├── rmvpe\
│   └── model.pt
└── pc_nsf_hifigan\
    └── model.onnx
```

## Verification

After placing all files, run:

```bash
ds2svc detect path/to/sample-legit.zip       # should show "legit"
ds2svc infer artifacts/sample-rvc --in test.wav --out out.wav --f0 fcpe
```

If a weight is missing, the pipeline will print a clear error message indicating
which file was not found and where it looked.