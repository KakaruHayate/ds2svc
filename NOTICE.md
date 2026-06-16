# Third-party code vendored in ds2svc

This project vendors inference-only code from the following open-source projects.
Their original licenses apply to the vendored files.

## ds2svc/extract/vendored/

- `ddsp_model.py`, `reflow.py` — adapted from:
  - **DDSP-SVC** (https://github.com/yxlllc/DDSP-SVC) — MIT License,
    Copyright (c) 2023 yxlllc
  - **DDSP-SVS** (https://github.com/myueqf/DDSP-SVS) — Apache License 2.0
  - `model_conformer_naive.py` originally from Diffusion-SVC
    (https://github.com/CNChTu/Diffusion-SVC) — MIT License

  Only the inference path (model definitions, forward passes, the ONNX-friendly
  real-arithmetic STFT/iSTFT) is retained. Training code, data loaders, and
  multi-speaker mixdown helpers are omitted.

## ds2svc/svc/vendored_nsf_hifigan/

- The ``pc-nsf-hifigan`` neural vocoder (``models.py``, ``env.py``, ``utils.py``,
  ``nvSTFT.py``) is vendored from **DiffSinger / OpenVPI**
  (https://github.com/openvpi/DiffSinger) — Apache License 2.0.

  The architecture is ``hifigan`` with ``mini_nsf`` (neural source filter) based
  on the NSF (Neural Source-Filter) vocoder family. Training code is omitted;
  only the ``Generator`` inference path and weight loader are kept.

## ds2svc/pe/rmvpe/

- The rmvpe pitch extractor is vendored from **DDSP-SVC** (MIT).

## Reference (not vendored, used for analysis only)

- **RVC** (https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) — MIT
- **RVC-Packer-for-OpenUTAU** (https://github.com/SaigyoYuyuko/RVC-Packer-for-OpenUTAU)
- **DiffSinger / OpenVPI** (https://github.com/openvpi/DiffSinger) — Apache-2.0
- ContentVec implementation: lengyue233/content-vec-best (HuggingFace)
