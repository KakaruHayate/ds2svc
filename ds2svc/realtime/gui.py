"""Realtime SVC inference GUI (FreeSimpleGUI + sounddevice).

Architecture mirrors DDSP-SVC's ``gui_reflow.py`` (MIT):

* Sliding input buffer, block-time based callback via ``sounddevice.Stream``.
* SOLA (Synchronous Overlap-Add) with crossfade + correlation-based shift
  alignment for artifact-free streaming.
* Both RVC and DDSP model types are supported — auto-detected from the extracted
  artifact's ``ds2svc_meta.json``.
* Config is persisted as ``<model_dir>/realtime_config.pkl``.

Performance notes:
* f0 uses **fcpe** by default (fastest for realtime). rmvpe is available but
  slower — expect higher latency.
* DDSP models are heavier (~255 MB, ReFlow loop unrolled). RVC (~115 MB) is
  lighter.
"""
from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import FreeSimpleGUI as sg
import numpy as np
import sounddevice as sd
import torch
import torch.nn.functional as F

from ..svc.pipeline import SvcModel, InferConfig, load_model


# ── Config ─────────────────────────────────────────────────────────────────

@dataclass
class RealtimeConfig:
    samplerate: int = 44100
    block_time: float = 0.5               # s — audio chunk length
    crossfade_time: float = 0.04          # s — crossfade overlap duration
    extra_time: float = 2.0               # s — extra inference context
    f0_method: str = "fcpe"               # "fcpe" | "rmvpe"
    key_shift: float = 0.0                # semitones
    threshold_db: float = -45             # silence threshold (dB)
    use_phase_vocoder: bool = False
    sounddevices: list = field(default_factory=lambda: ["", ""])

    def save(self, path: Path) -> None:
        path.write_bytes(pickle.dumps(asdict(self)))

    @classmethod
    def load(cls, path: Path) -> Optional["RealtimeConfig"]:
        try:
            return cls(**pickle.loads(path.read_bytes()))
        except Exception:
            return None


# ── SSOLAD phase vocoder ────────────────────────────────────────────────────

def _phase_vocoder(a: torch.Tensor, b: torch.Tensor,
                   fade_out: torch.Tensor, fade_in: torch.Tensor) -> torch.Tensor:
    window = torch.sqrt(fade_out * fade_in)
    fa = torch.fft.rfft(a * window)
    fb = torch.fft.rfft(b * window)
    absab = torch.abs(fa) + torch.abs(fb)
    n = a.shape[0]
    if n % 2 == 0:
        absab[1:-1] *= 2
    else:
        absab[1:] *= 2
    phia = torch.angle(fa)
    phib = torch.angle(fb)
    deltaphase = phib - phia
    deltaphase -= 2 * np.pi * torch.floor(deltaphase / 2 / np.pi + 0.5)
    w = 2 * np.pi * torch.arange(n // 2 + 1, device=a.device) + deltaphase
    t = torch.arange(n, device=a.device).unsqueeze(-1) / n
    result = (a * (fade_out ** 2) + b * (fade_in ** 2)
              + torch.sum(absab * torch.cos(w * t + phia), -1) * window / n)
    return result


# ── Realtime GUI ────────────────────────────────────────────────────────────

class RealtimeGui:
    """FreeSimpleGUI window driving a sounddevice Stream with SVC inference."""

    # f0 methods always available
    F0_MODES = ["fcpe", "rmvpe"]

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self.config_path = self.model_dir / "realtime_config.pkl"
        self.cfg = RealtimeConfig()
        loaded = RealtimeConfig.load(self.config_path) if self.config_path.exists() else None
        if loaded:
            self.cfg = loaded

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model: Optional[SvcModel] = None
        self._stream: Optional[sd.Stream] = None
        self._running = False

        # buffers computed from current config
        self._block_frame: int = 0
        self._crossfade_frame: int = 0
        self._sola_search_frame: int = 0
        self._last_delay_frame: int = 0
        self._extra_frame: int = 0
        self._input_frame: int = 0
        self._input_wav: np.ndarray = np.zeros(0, dtype=np.float32)
        self._sola_buffer: torch.Tensor = torch.zeros(0)
        self._fade_in_window: Optional[torch.Tensor] = None
        self._fade_out_window: Optional[torch.Tensor] = None
        self._resample_kernels: dict = {}

        self._build_ui()

    # ── UI ────────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        sg.theme("DarkBlue12")
        layout = [
            [sg.Frame("Model", [[
                sg.Text(self.model_dir.name, key="model_label"),
            ]])],
            [sg.Frame("Pitch & Key", [
                [sg.Text("f0 method"),
                 sg.Combo(self.F0_MODES, key="f0_mode",
                          default_value=self.cfg.f0_method, enable_events=True)],
                [sg.Text("Key shift"),
                 sg.Slider(range=(-12, 12), orientation="h", key="key_shift",
                           resolution=0.5, default_value=self.cfg.key_shift,
                           enable_events=True)],
                [sg.Text("Silence threshold (dB)"),
                 sg.Slider(range=(-60, 0), orientation="h", key="threshold",
                           resolution=1, default_value=self.cfg.threshold_db,
                           enable_events=True)],
            ])],
            [sg.Frame("Performance", [
                [sg.Text("Block time (s)"),
                 sg.Slider(range=(0.1, 3.0), orientation="h", key="block",
                           resolution=0.05, default_value=self.cfg.block_time,
                           enable_events=True)],
                [sg.Text("Crossfade (s)"),
                 sg.Slider(range=(0.01, 0.15), orientation="h", key="crossfade",
                           resolution=0.01, default_value=self.cfg.crossfade_time,
                           enable_events=True)],
                [sg.Text("Extra context (s)"),
                 sg.Slider(range=(0.05, 5), orientation="h", key="extra",
                           resolution=0.05, default_value=self.cfg.extra_time,
                           enable_events=True)],
                [sg.Checkbox("Phase vocoder", default=self.cfg.use_phase_vocoder,
                             key="use_phase_vocoder", enable_events=True)],
            ])],
            [sg.Frame("Audio device", [
                [sg.Text("Input"),
                 sg.Combo(self._input_devices(), key="in_dev",
                          default_value=self.cfg.sounddevices[0] or self._default_input(),
                          enable_events=True)],
                [sg.Text("Output"),
                 sg.Combo(self._output_devices(), key="out_dev",
                          default_value=self.cfg.sounddevices[1] or self._default_output(),
                          enable_events=True)],
            ])],
            [sg.Button("Start", key="start"), sg.Button("Stop", key="stop"),
             sg.Text("Latency: 0 ms", key="latency")],
        ]
        self._window = sg.Window(f"ds2svc — {self.model_dir.name}", layout, finalize=True)

    def _event_loop(self) -> None:
        while True:
            event, values = self._window.read()
            if event in (sg.WINDOW_CLOSED, "Exit"):
                self._stop()
                break
            if event == "start" and not self._running:
                self._read_values(values)
                self._start()
            elif event == "stop" and self._running:
                self._stop()
            else:
                self._on_param_change(event, values)

    def _read_values(self, values: dict) -> None:
        self.cfg.f0_method = values["f0_mode"]
        self.cfg.key_shift = float(values["key_shift"])
        self.cfg.threshold_db = float(values["threshold"])
        self.cfg.block_time = float(values["block"])
        self.cfg.crossfade_time = float(values["crossfade"])
        self.cfg.extra_time = float(values["extra"])
        self.cfg.use_phase_vocoder = values["use_phase_vocoder"]
        self.cfg.sounddevices = [values["in_dev"], values["out_dev"]]

    def _on_param_change(self, event: str, values: dict) -> None:
        if event == "f0_mode":
            self.cfg.f0_method = values["f0_mode"]
        elif event == "key_shift":
            self.cfg.key_shift = float(values["key_shift"])
        elif event == "threshold":
            self.cfg.threshold_db = float(values["threshold"])
        elif event == "block":
            self.cfg.block_time = float(values["block"])
        elif event == "crossfade":
            self.cfg.crossfade_time = float(values["crossfade"])
        elif event == "extra":
            self.cfg.extra_time = float(values["extra"])
        elif event == "use_phase_vocoder":
            self.cfg.use_phase_vocoder = values["use_phase_vocoder"]

    # ── Audio stream ──────────────────────────────────────────────────────

    def _start(self) -> None:
        self.cfg.save(self.config_path)
        self._compute_buffers()
        self._input_wav = np.zeros(self._input_frame, dtype=np.float32)
        self._sola_buffer = torch.zeros(self._crossfade_frame, device=self.device)
        self._fade_in_window = torch.sin(
            torch.pi * torch.arange(0, 1, 1 / self._crossfade_frame, device=self.device) / 2) ** 2
        self._fade_out_window = 1 - self._fade_in_window
        self._resample_kernels = {}

        # Load model once (ONNX sessions are persistent)
        try:
            self.model = load_model(self.model_dir, device=self.device)
        except Exception as e:
            sg.popup_error(f"Failed to load model: {e}")
            return

        self._running = True
        self._stream = sd.Stream(
            samplerate=self.cfg.samplerate,
            blocksize=self._block_frame,
            dtype=np.float32,
            channels=2,
            callback=self._callback,
        )
        self._stream.start()

    def _stop(self) -> None:
        self._running = False
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self.model = None
        self._window["latency"].update("Stopped")

    def _compute_buffers(self) -> None:
        sr = self.cfg.samplerate
        self._block_frame = int(self.cfg.block_time * sr)
        self._crossfade_frame = int(self.cfg.crossfade_time * sr)
        self._sola_search_frame = int(0.01 * sr)
        self._last_delay_frame = int(0.02 * sr)
        self._extra_frame = int(self.cfg.extra_time * sr)
        self._input_frame = max(
            self._block_frame + self._crossfade_frame + self._sola_search_frame + 2 * self._last_delay_frame,
            self._block_frame + self._extra_frame,
        )

    def _callback(self, indata: np.ndarray, outdata: np.ndarray,
                  frames: int, times, status) -> None:
        if not self._running or self.model is None:
            outdata.fill(0)
            return
        t_start = time.perf_counter()

        # Roll buffer + fill latest block
        self._input_wav = np.roll(self._input_wav, -self._block_frame)
        self._input_wav[-self._block_frame:] = indata.mean(axis=1)

        # Infer
        wav, model_sr = self.model.infer(
            self._input_wav, self.cfg.samplerate,
            key_shift=self.cfg.key_shift,
            f0_method=self.cfg.f0_method,
        )

        # Resample to output SR if needed
        wav_t = torch.from_numpy(wav).float().to(self.device)
        if model_sr != self.cfg.samplerate:
            key = f"{model_sr}_{self.cfg.samplerate}"
            if key not in self._resample_kernels:
                from torchaudio.transforms import Resample
                self._resample_kernels[key] = Resample(
                    model_sr, self.cfg.samplerate, lowpass_filter_width=128
                ).to(self.device)
            wav_t = self._resample_kernels[key](wav_t)

        # Slice the output chunk for SOLA
        chunk = wav_t[
            -self._block_frame - self._crossfade_frame - self._sola_search_frame - self._last_delay_frame:
            -self._last_delay_frame
        ]

        # SOLA shift (correlation-based alignment)
        cor_nom = F.conv1d(
            chunk[:self._crossfade_frame + self._sola_search_frame][None, None, :],
            self._sola_buffer[None, None, :],
        )
        cor_den = torch.sqrt(F.conv1d(
            chunk[:self._crossfade_frame + self._sola_search_frame][None, None, :] ** 2,
            torch.ones(1, 1, self._crossfade_frame, device=self.device),
        ) + 1e-8)
        sola_shift = torch.argmax(cor_nom[0, 0] / cor_den[0, 0])
        chunk = chunk[sola_shift: sola_shift + self._block_frame + self._crossfade_frame]

        # Crossfade with previous overlap
        if self.cfg.use_phase_vocoder:
            chunk[:self._crossfade_frame] = _phase_vocoder(
                self._sola_buffer, chunk[:self._crossfade_frame],
                self._fade_out_window, self._fade_in_window,
            )
        else:
            chunk[:self._crossfade_frame] *= self._fade_in_window
            chunk[:self._crossfade_frame] += self._sola_buffer * self._fade_out_window

        self._sola_buffer = chunk[-self._crossfade_frame:]

        # Write to output buffer (stereo)
        out_wav = chunk[:-self._crossfade_frame].float().cpu().numpy()
        outdata[:, 0] = out_wav[:frames]
        outdata[:, 1] = out_wav[:frames]

        dt_ms = int((time.perf_counter() - t_start) * 1000)
        self._window["latency"].update(f"{dt_ms} ms")

    # ── Device helpers ────────────────────────────────────────────────────

    @staticmethod
    def _list_devices(with_input: bool) -> list[str]:
        sd._terminate()
        sd._initialize()
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
        for ha in hostapis:
            for di in ha["devices"]:
                devices[di]["hostapi_name"] = ha["name"]
        return [
            f"{d['name']} ({d['hostapi_name']})"
            for d in devices
            if (d["max_input_channels"] > 0 if with_input else d["max_output_channels"] > 0)
        ]

    @classmethod
    def _input_devices(cls) -> list[str]:
        return cls._list_devices(True)

    @classmethod
    def _output_devices(cls) -> list[str]:
        return cls._list_devices(False)

    @staticmethod
    def _default_input() -> str:
        return sd.default.device[0]

    @staticmethod
    def _default_output() -> str:
        return sd.default.device[1]

    # ── Run ───────────────────────────────────────────────────────────────

    def run(self) -> None:
        try:
            self._event_loop()
        finally:
            self._stop()


def run(model_dir: str | Path) -> None:
    RealtimeGui(model_dir).run()
