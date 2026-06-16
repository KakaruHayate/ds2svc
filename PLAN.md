# ds2svc — Implementation Plan

> Restore SVC models that have been disguised as OpenUTAU-compatible DiffSinger
> voicebanks, and provide inference (WebUI + realtime).
> Targets: **UTAI** (RVC-based) and **DDSP-SVS** (DDSP-SVC-based).

---

## 0. Findings from sample analysis (ground truth)

Analyzed three packed voicebanks (kept locally, names redacted; referred to by
anonymized IDs below):

| Bank ID | Type | Payload ONNX (from yaml) | Native I/O of payload |
|---------|------|--------------------------|------------------------|
| `sample-legit` | **Legit** DiffSinger | `<aco>.onnx` | tokens,dur,f0,variances → mel[128] |
| `sample-rvc` | **UTAI / RVC** | `dsvocoder/model.onnx` | **mel[1,T,768]=cvec, f0[1,T] → waveform** |
| `sample-ddsp` | **DDSP-SVS** | `assets/<aco>.onnx` | tokens,dur,f0,breathiness,tension,steps → mel[128] |

### 0.1 Detection signatures (validated against the legit bank)

**Do NOT rely on DSP-op presence alone** — the legit (`sample-legit`) acoustic also contains
`Sin/Cos/CumSum/RandomNormalLike` (DiffSinger diffusion sinusoidal embeddings).
Robust signals are graph **module scopes** + the **`STFT` op** + vocoder config:

- **UTAI/RVC**: vocoder graph contains scopes `net_g/enc_p`, **`net_g/flow`**
  (normalizing-flow / ResidualCoupling — the decisive RVC tell), `net_g/dec`;
  weight `emb_g[109,256]`, `emb_phone[192,768]`. Config tell: `vocoder.yaml` /
  `dsconfig.yaml` have `num_mel_bins: 768`, `hop_size: 882` and name
  `s2h_rvc_vocoder` (a real mel vocoder is 128 bins / hop 512).
- **DDSP-SVS**: acoustic graph contains **`STFT` op (count ≥ 1; legit = 0)** plus
  scopes `ddsp_model/unit2ctrl`, `ddsp_model/istft_method`, `ddsp_model/melext`,
  `backend_reflow./velocity_fn`. Config looks legit (128 bins / hop 512), so the
  graph must be inspected — config alone is insufficient.
- **Legit**: only `fs2/`, `aux_decoder/`, `diffusion/velocity_fn` scopes; no `STFT`;
  vocoder = real `pc_nsf_hifigan_44.1k_hop512_128bin`.

### 0.2 Extraction boundaries

- **UTAI/RVC** — `dsvocoder/model.onnx` *is already* the SVC model with our exact
  target I/O `(cvec_units[768], f0) → waveform`. RVC v2 `SynthesizerTrnMs768NSFsid`,
  upsample `[24,20,4,4]`, `big_npy=[0,768]` (no index baked → `index_rate=0`).
  Restoration ≈ verify + strip OpenUTAU-specific glue (44.1k resample tail, SP
  silence masking) and re-expose clean inputs. The `acoustic.onnx` is a throwaway
  S2H stub and is discarded.
- **DDSP-SVS** — the `sample-ddsp` acoustic chains `fs2 → aux_decoder → (Slice) → ddsp_model
  → backend_reflow → mel[128]`. The genuine SVC model is everything from
  `ddsp_model` onward (= DDSP-SVC `Unit2Wav`: `CombSubSuperFast` +
  `RectifiedFlow/LYNXNet2`), with native I/O `(units[768], f0, volume) →
  mel[128]`, then `pc-nsf-hifigan`. The `fs2`+`aux_decoder` prefix is the disguise
  and is discarded.

**Key enabler:** in both disguised models the ONNX **initializer names map directly
to the original PyTorch module paths** (`voc.net_g.*`; `backend_mel.backend.ddsp_model.*`,
`velocity_fn.*`) and `weight_norm` `g/v` pairs are preserved → we can **port weights
into a fresh `torch` module and re-export a clean ONNX**, rather than doing fragile
graph surgery. Graph-surgery is the fallback.

### 0.3 Inference building blocks (from DDSP-SVC reference)
- **ContentVec**: `lengyue233/content-vec-best`, loaded as `HubertModelWithFinalProj`
  (transformers), use `last_hidden_state` → 768-dim units (encoder `contentvec768l12`,
  16 kHz / hop 320). TTA-2x variant available.
- **F0**: keep **rmvpe** + **fcpe** (DDSP-SVC `ddsp/vocoder.py::F0_Extractor`).
- **Volume**: `Volume_Extractor` (needed by DDSP-SVS backend; RVC ignores it).
- **Vocoder for DDSP-SVS mel**: `pc_nsf_hifigan_44.1k_hop512_128bin` — *shipped inside
  a legit bank's `dsvocoder/`*, and standard in DDSP-SVC `pretrain/`.

---

## 1. Repository layout (proposed)

```
ds2svc/
  ds2svc/
    __init__.py
    detect/
      signatures.py        # scope/op/config rules, returns DetectionReport
      onnx_probe.py        # load graph (no external data), scope+op histogram, io
    voicebank/
      reader.py            # open ZIP, locate dsconfig.yaml/vocoder.yaml, resolve
                           #   onnx paths RELATIVE TO YAML (paths can move)
      schema.py            # parsed bank model (acoustic, vocoder, dsvariance...)
    extract/
      base.py              # Extractor ABC -> produces SVCModel artifact + meta.json
      utai_rvc.py          # RVC: rebuild SynthesizerTrnMs768NSFsid, port weights,
                           #   re-export clean (cvec,f0)->wav onnx
      ddsp_svs.py          # DDSP: rebuild Unit2Wav, port weights, re-export
                           #   encoder.onnx + velocity.onnx (+ svc.json)
      weight_port.py       # onnx initializer -> {name:ndarray}, strip prefix,
                           #   merge weight_norm, load_state_dict(strict=False)
      graph_surgery.py     # FALLBACK: cut subgraph by scope, rewire inputs/outputs
    svc/
      contentvec.py        # units encoder (port from DDSP-SVC modules/contentvec)
      f0.py                # rmvpe + fcpe (port F0_Extractor subset)
      volume.py            # Volume_Extractor
      vocoder.py           # pc-nsf-hifigan onnx wrapper (mel[128]->wav)
      pipeline.py          # RVCSvcModel / DdspSvcModel unified .infer(audio|units,f0)
    webui/
      app.py               # streamlit: upload zip -> detect -> extract -> infer
    realtime/
      stream.py            # sounddevice I/O, block buffer, crossfade (ref DDSP-SVC gui_reflow)
      gui.py               # PySimpleGUI/tk, mirrors DDSP-SVC realtime UX
  tools/
    inspect_onnx.py        # (already prototyped in _inspect/) graph dumper
  assets/
    rmvpe/  fcpe/  contentvec/  pc_nsf_hifigan/   # downloaded weights (gitignored)
  tests/
    test_detect.py         # asserts sample-rvc=UTAI, sample-ddsp=DDSP, sample-legit=legit
    test_extract_rvc.py    # parity: extracted onnx vs original within tol
    test_extract_ddsp.py
  requirements.txt
  README.md
```

---

## 2. Phased implementation

### Phase 1 — Voicebank reader + detector  *(foundation, no heavy deps)*
1. `voicebank/reader.py`: open ZIP (handle both top-level-folder and flat layouts —
   the 3 samples differ), find `dsconfig.yaml`, read `vocoder` field → locate
   `vocoder.yaml`/`model`, **resolve every onnx path relative to the yaml that
   references it** (per user note: relative paths may change).
2. `detect/onnx_probe.py`: `onnx.load(..., load_external_data=False)`; extract
   op-type histogram, depth-2 node-name scopes, graph I/O, key initializer dims.
3. `detect/signatures.py`: rule engine returning
   `{verdict: legit|utai_rvc|ddsp_svs|unknown, confidence, evidence[]}` using §0.1.
4. `tests/test_detect.py` against the 3 bundled banks. **Gate: 3/3 correct.**

### Phase 2 — UTAI / RVC extraction  *(simplest payoff first)*
1. `extract/weight_port.py`: generic onnx-init → state-dict porter (prefix strip,
   `weight_norm` merge optional since RVC stores pre-merged here).
2. `extract/utai_rvc.py`:
   - derive config from weight shapes (`emb_phone[192,768]`→cvec768; `emb_g[109,256]`;
     `ups` rates) — no external config.json needed.
   - rebuild `SynthesizerTrnMs768NSFsid` (vendored from `rvc-webui/infer/lib/infer_pack`).
   - port `voc.net_g.*` weights; re-export ONNX with clean inputs
     `units[1,T,768], f0[1,T] → waveform[1,N]`, **dropping** OpenUTAU glue
     (forced 44.1k resample, SP energy masking) — keep them as optional flags.
3. `tests/test_extract_rvc.py`: run original `model.onnx` and extracted onnx on
   same `(units,f0)`; assert waveform parity (tol for the removed resample).

### Phase 3 — DDSP-SVS extraction  *(weight-port path)*
1. Vendor DDSP-SVC backend (`backend/ddsp/...` from `ddsp-svs`): `Unit2Wav`,
   `CombSubSuperFast`, `Unit2Control`, `RectifiedFlow`, `LYNXNet2`, `iSTFT`.
2. `extract/ddsp_svs.py`:
   - read backend dims from initializer shapes (`encoder_out_channels`, `n_chans`,
     `n_layers`, `n_spk`, `block_size`/`win_length` from `window`/STFT consts).
   - port `backend_mel.backend.ddsp_model.*` → `ddsp_model`, `velocity_fn.*` →
     `reflow_model.velocity_fn`; merge `weight_norm` g/v (present here).
   - re-export DDSP-SVC's **native two-file** form (`encoder.onnx` + `velocity.onnx`
     + `svc.json`) exactly like `export_ddsp_backend_onnx.py`, so output is a
     standard DDSP-SVC model. Inputs `(units768, f0, volume) → mel[128]`.
3. Pair with `pc-nsf-hifigan` (extract from a legit bank or download) for mel→wav.
4. `tests/test_extract_ddsp.py`: parity of extracted `ddsp_model`+reflow vs the
   `ddsp_model`/`backend_reflow` subgraph of the `sample-ddsp` acoustic on random units.
   *(Fallback `graph_surgery.py` if any weight fails to round-trip.)*

### Phase 4 — Inference frontend (shared)
1. `svc/contentvec.py`, `svc/f0.py` (rmvpe+fcpe), `svc/volume.py` — port minimal
   subset from DDSP-SVC; weights auto-downloaded to `assets/`.
2. `svc/vocoder.py`: pc-nsf-hifigan onnx (mel[128]+f0 → wav).
3. `svc/pipeline.py`: `audio → (units, f0, volume) → model → wav`
   - `RVCSvcModel`: units+f0 → wav (built-in NSF, ignores volume).
   - `DdspSvcModel`: units+f0+volume → encoder→reflow→mel → pc-nsf-hifigan → wav.

### Phase 5 — Streamlit WebUI
`webui/app.py`: upload ZIP → detection report → one-click extract (download
artifacts) → inference tab (upload audio, choose f0 extractor / key shift / steps,
play + download). Reuse `pipeline.py`.

### Phase 6 — Realtime
`realtime/`: port DDSP-SVC `gui_reflow.py` UX — `sounddevice` blocked I/O, sliding
context window, crossfade, f0=fcpe (low latency). Both model types behind the same
`pipeline` interface.

---

## 3. Risks / decisions
- **DDSP weight-port vs graph-surgery**: prefer rebuild+port (clean, retrainable
  artifact). Keep `graph_surgery.py` as fallback if dims can't be fully recovered
  from initializers. *(Open: confirm `n_aux_layers/n_aux_chans` are inferable —
  they affect `ConformerNaiveEncoder` only, which lives in `unit2ctrl.decoder`.)*
- **License/ethics**: README must state this is for community safety / lawful
  recovery of one's own or open models; mirror upstream RVC/DDSP-SVC licenses.
- **Weights download**: rmvpe/fcpe/contentvec/pc-nsf-hifigan fetched on first run
  (HuggingFace), cached in `assets/` (gitignored).
- **SVCFusion merge** (TODO in README): keep `extract/*` importable as a library so
  SVCFusion can call `detect()` / `extract()` directly.

---

## 4. Suggested first commit
Phase 1 + Phase 2 (reader, detector, RVC extractor, detection tests) — delivers a
working end-to-end path for the `sample-rvc` bank and the detection gate for all three.
