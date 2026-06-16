"""Streamlit WebUI for ds2svc — drag-drop SVC inference.

Usage:
    streamlit run ds2svc/webui/app.py
    (then choose the model directory in the sidebar)

Upload a dry vocal WAV, select an extracted model (RVC or DDSP, auto-detected),
adjust pitch/f0, convert, preview and download.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import streamlit as st

st.set_page_config(page_title="ds2svc", page_icon="🎤", layout="centered")


@st.cache_resource(show_spinner="Loading model…")
def _load_cached(model_dir: str):
    from ds2svc.svc.pipeline import load_model
    return load_model(model_dir)


def main():
    if "converted" not in st.session_state:
        st.session_state.converted = None
        st.session_state.out_sr = None

    st.title("🎤 ds2svc — SVC inference")
    st.markdown("Drop a **dry vocal WAV** and convert it with an extracted model.")

    # ── Sidebar ─────────────────────────────────────────────────────────
    st.sidebar.header("Model directory")
    model_dir_input = st.sidebar.text_input(
        "Path containing ds2svc_meta.json",
        value="artifacts/sample-rvc",
    )
    model_dir = Path(model_dir_input.strip())

    meta = None
    meta_path = model_dir / "ds2svc_meta.json"
    if not meta_path.exists():
        st.sidebar.warning("No ds2svc_meta.json found — extract a bank first.")
        st.stop()
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        kind = meta.get("kind", "?")
        out_sr = meta.get("meta", {}).get("output_sample_rate",
                  meta.get("output_sample_rate", 44100))
        st.sidebar.success(f"**{kind}**  ·  {out_sr} Hz")
        if kind == "ddsp_svs":
            st.sidebar.caption("DDSP models need the pc-nsf-hifigan vocoder in assets/")

    st.sidebar.header("Parameters")
    key_shift = st.sidebar.slider("Key shift (semitones)", -12.0, 12.0, 0.0, 0.5)
    f0_method = st.sidebar.selectbox("F0 method", ["fcpe", "rmvpe"], index=0)
    st.sidebar.markdown("---")
    st.sidebar.markdown("[Manual downloads](MANUAL_DOWNLOADS.md)")

    # ── Audio upload ────────────────────────────────────────────────────
    st.header("Input")
    uploaded = st.file_uploader("Drop or select a dry vocal WAV", type=["wav"])
    if uploaded is None:
        st.info("Upload a WAV file to begin.")
        st.stop()

    audio, sr = sf.read(uploaded)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    dur = len(audio) / sr
    st.audio(uploaded, format="audio/wav")
    st.caption(f"{dur:.1f}s · {sr} Hz · mono")

    # ── Infer ───────────────────────────────────────────────────────────
    if st.button("Convert", type="primary", use_container_width=True):
        with st.spinner(f"Converting ({dur:.1f}s audio, f0={f0_method})…"):
            try:
                model = _load_cached(str(model_dir.resolve()))
                wav, out_sr = model.infer(
                    audio.astype(np.float32), sr,
                    key_shift=key_shift,
                    f0_method=f0_method,
                )
            except Exception as e:
                st.error(f"Conversion failed: {e}")
                st.stop()

        st.success(f"Done — {len(wav) / out_sr:.2f}s @ {out_sr} Hz")
        st.session_state.converted = wav
        st.session_state.out_sr = out_sr

    # ── Output ──────────────────────────────────────────────────────────
    if st.session_state.converted is not None:
        wav = st.session_state.converted
        out_sr = st.session_state.out_sr
        st.header("Output")
        st.audio(wav, format="audio/wav", sample_rate=out_sr)
        buf = io.BytesIO()
        sf.write(buf, wav, out_sr, format="WAV")
        st.download_button(
            label="Download WAV",
            data=buf.getvalue(),
            file_name="converted.wav",
            mime="audio/wav",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
