"""ds2svc command-line interface.

Subcommands:
    ds2svc detect   BANK.zip [...]
    ds2svc extract  BANK.zip --out artifacts/<id>
    ds2svc infer    MODEL_DIR --in vocal.wav --out converted.wav [--key 0] [--f0 fcpe|rmvpe]
    ds2svc realtime MODEL_DIR
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .detect.signatures import detect, detect_zip, Verdict
from .voicebank.reader import VoicebankReader, VoicebankError


def _cmd_detect(args) -> int:
    rc = 0
    for zp in args.zips:
        print(f"\n=== {zp} ===")
        try:
            with VoicebankReader(zp) as vb:
                manifest = vb.manifest
                print(manifest.summary())
                report = detect(manifest, vb)
            print(report.summary())
        except VoicebankError as e:
            print(f"  ERROR: {e}")
            rc = 2
    return rc


def _cmd_extract(args) -> int:
    out_dir = Path(args.out)
    with VoicebankReader(args.zip) as vb:
        manifest = vb.manifest
        report = detect(manifest, vb)
        print(f"verdict: {report.verdict.value} (confidence {report.confidence:.2f})")
        if report.verdict is Verdict.UTAI_RVC:
            from .extract.utai_rvc import UtaiRvcExtractor
            result = UtaiRvcExtractor(vb, manifest).extract(out_dir)
        elif report.verdict is Verdict.DDSP_SVS:
            from .extract.ddsp_svs import DdspSvsExtractor
            result = DdspSvsExtractor(vb, manifest).extract(
                out_dir, steps=args.steps, t_start=args.t_start)
        elif report.verdict is Verdict.LEGIT:
            print("Nothing to extract: this is a legitimate DiffSinger bank.")
            return 0
        else:
            print(f"Cannot extract: verdict={report.verdict.value}")
            return 2
    print(result.summary())
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ds2svc", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("detect", help="classify voicebank zip(s)")
    d.add_argument("zips", nargs="+")
    d.set_defaults(func=_cmd_detect)

    e = sub.add_parser("extract", help="extract the SVC model from a disguised bank")
    e.add_argument("zip")
    e.add_argument("--out", required=True, help="output directory for artifacts")
    e.add_argument("--steps", type=int, default=20,
                   help="DDSP-SVS ReFlow steps baked into the ONNX (default 20)")
    e.add_argument("--t-start", type=float, default=0.0,
                   help="DDSP-SVS ReFlow t_start (default 0.0)")
    e.set_defaults(func=_cmd_extract)

    i = sub.add_parser("infer", help="run inference with an extracted model")
    i.add_argument("model_dir", help="extraction output directory (with ds2svc_meta.json)")
    i.add_argument("--in", dest="input_wav", required=True,
                   help="input vocal WAV (dry, single-channel)")
    i.add_argument("--out", dest="output_wav", default="converted.wav",
                   help="output WAV path")
    i.add_argument("--key", type=float, default=0.0, help="key shift in semitones")
    i.add_argument("--f0", choices=["fcpe", "rmvpe"], default="fcpe",
                   help="pitch extraction method")
    i.set_defaults(func=_cmd_infer)

    r = sub.add_parser("realtime", help="launch the realtime inference GUI")
    r.add_argument("model_dir", help="extraction output directory")
    r.set_defaults(func=_cmd_realtime)

    return p


def _cmd_infer(args) -> int:
    import soundfile as sf
    from .svc.pipeline import load_model
    audio, sr = sf.read(args.input_wav)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    m = load_model(args.model_dir)
    wav, out_sr = m.infer(audio.astype(np.float32), sr, key_shift=args.key,
                          f0_method=args.f0)
    sf.write(args.output_wav, wav, out_sr)
    print(f"{args.output_wav}  (out_sr={out_sr}, length={len(wav) / out_sr:.2f}s)")
    return 0


def _cmd_realtime(args) -> int:
    from .realtime.gui import run
    run(args.model_dir)
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

