"""Vendored DDSP synthesiser core (CombSubSuperFast / Unit2Control / iSTFT).

Adapted from ``backend/ddsp/ddsp/vocoder.py``, ``backend/ddsp/ddsp/model_conformer_naive.py``,
and ``scripts/export_ddsp_backend_onnx.py`` in myueqf/DDSP-SVS (Apache-2.0).

We carry only the *inference* path. Training helpers, multi-speaker mixdown, and the
ReFlow wrapper are omitted — ReFlow lives in :mod:`vendored.reflow`.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm


# ── MLP building blocks (from model_conformer_naive.py) ─────────────────────

class Transpose(nn.Module):
    def __init__(self, dims): super().__init__(); self.dims = dims
    def forward(self, x): return x.transpose(*self.dims)


class SwiGLU(nn.Module):
    def __init__(self, dim=-1): super().__init__(); self.dim = dim
    def forward(self, x):
        out, gate = torch.split(x, x.size(self.dim) // 2, dim=self.dim)
        return out * F.silu(gate)


class ConformerConvModule(nn.Module):
    def __init__(self, dim, expansion_factor=1, kernel_size=31, dropout=0.,
                 use_norm=False):
        super().__init__()
        inner_dim = dim * expansion_factor
        self.net = nn.Sequential(
            nn.LayerNorm(dim) if use_norm else nn.Identity(),
            Transpose((1, 2)),
            nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim),
            Transpose((1, 2)),
            nn.Linear(dim, inner_dim * 2),
            SwiGLU(),
            nn.Linear(inner_dim, inner_dim * 2),
            SwiGLU(),
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class CFNEncoderLayer(nn.Module):
    """Conformer encoder layer (conv-only when conv_only=True).

    Matches the naming hierarchy used by the DDSP-SVS weight checkpoint:
    ``conformer.net.N.weight``.
    """
    def __init__(self, dim_model, num_heads=8, use_norm=False, conv_only=True,
                 conv_dropout=0., atten_dropout=0.1):
        super().__init__()
        self.conformer = ConformerConvModule(dim_model, expansion_factor=1,
                                             kernel_size=31, dropout=conv_dropout,
                                             use_norm=use_norm)
        if not conv_only:
            self.attn = nn.TransformerEncoderLayer(
                d_model=dim_model, nhead=num_heads,
                dim_feedforward=dim_model * 4,
                dropout=atten_dropout, activation='gelu')
            self.norm = nn.LayerNorm(dim_model)
        else:
            self.attn = None

    def forward(self, x, mask=None):
        if self.attn is not None:
            x = x + (self.attn(self.norm(x), mask))
        x = x + self.conformer(x)
        return x


class ConformerNaiveEncoder(nn.Module):
    """Conv-only conformer (no attention).

    Contains ``CFNEncoderLayer`` instances so the ``conformer.`` name prefix
    matches ONNX weight paths.
    """
    def __init__(self, num_layers, num_heads=8, dim_model=256,
                 use_norm=False, conv_only=True, conv_dropout=0., atten_dropout=0.1):
        super().__init__()
        self.num_layers = num_layers
        self.encoder_layers = nn.ModuleList([
            CFNEncoderLayer(dim_model, num_heads, use_norm, conv_only,
                           conv_dropout, atten_dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x, mask=None):
        for layer in self.encoder_layers:
            x = layer(x, mask)
        return x


# ── STFT helpers ────────────────────────────────────────────────────────────

class LinearSpectrogram(nn.Module):
    def __init__(self, n_fft=2048, win_length=2048, hop_length=512, center=False):
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.center = center
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

    def forward(self, y):
        if y.ndim == 3:
            y = y.squeeze(1)
        y = F.pad(y.unsqueeze(1), (
            (self.win_length - self.hop_length) // 2,
            (self.win_length - self.hop_length + 1) // 2,
        ), mode="reflect").squeeze(1)
        spec = torch.stft(y, self.n_fft, hop_length=self.hop_length,
                          win_length=self.win_length, window=self.window,
                          center=self.center, pad_mode="reflect",
                          normalized=False, onesided=True, return_complex=False)
        return torch.sqrt(spec.pow(2).sum(-1) + 1e-9)


class LogMelSpectrogram(nn.Module):
    def __init__(self, sample_rate=44100, n_fft=2048, win_length=2048,
                 hop_length=512, n_mels=128, center=False, f_min=40., f_max=16000.):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.center = center
        self.n_mels = n_mels
        self.f_min = f_min
        self.f_max = f_max
        self.spectrogram = LinearSpectrogram(n_fft, win_length, hop_length, center)
        from librosa.filters import mel as librosa_mel_fn
        mel_basis = torch.from_numpy(
            librosa_mel_fn(sr=sample_rate, n_fft=n_fft, n_mels=n_mels,
                          fmin=f_min, fmax=f_max))
        self.register_buffer("mel_basis", mel_basis, persistent=False)

    def forward(self, x):
        linear = self.spectrogram(x)
        spec = torch.matmul(self.mel_basis, linear)
        return torch.log(torch.clamp(spec, min=1e-5))


class iSTFT(nn.Module):
    """Inverse STFT via transposed convolution (DDSP-SVS method)."""
    def __init__(self, win_len=1024, win_hop=512, fft_len=1024,
                 window=None, enframe_mode="continue", win_sqrt=False):
        super().__init__()
        assert enframe_mode in ("break", "continue")
        assert fft_len >= win_len
        self.win_len = win_len
        self.win_hop = win_hop
        self.fft_len = fft_len
        self.mode = enframe_mode
        self.win_sqrt = win_sqrt
        self.pad_amount = fft_len // 2
        if window is None:
            window = torch.hann_window(win_len)
        ifft_k, ola_k = self._init_kernel(window)
        self.register_buffer("ifft_k", ifft_k, persistent=False)
        self.register_buffer("ola_k", ola_k, persistent=False)

    def _init_kernel(self, window):
        tmp = torch.fft.rfft(torch.eye(self.fft_len))
        fft_kernel = torch.stack([tmp.real, tmp.imag], dim=2)
        if self.mode == "break":
            fft_kernel = fft_kernel[:self.win_len]
        fft_kernel = torch.cat([fft_kernel[:, :, 0], fft_kernel[:, :, 1]], dim=1)
        ifft_kernel = torch.pinverse(fft_kernel)[:, None, :]
        if self.mode == "continue":
            left_pad = (self.fft_len - self.win_len) // 2
            right_pad = left_pad + (self.fft_len - self.win_len) % 2
            window = F.pad(window, (left_pad, right_pad))
        if self.win_sqrt:
            self.padded_window = window
            window = torch.sqrt(window)
        else:
            self.padded_window = window ** 2
        ifft_kernel = ifft_kernel * window
        ola_kernel = torch.eye(self.fft_len)[:self.win_len, None, :] if self.mode == "break" \
            else torch.eye(self.fft_len)[:, None, :self.fft_len]
        return ifft_kernel, ola_kernel

    def forward(self, spec):
        if torch.is_complex(spec):
            real, imag = spec.real, spec.imag
        else:
            real, imag = spec[..., 0], spec[..., 1]
        inputs = torch.cat([real, imag], dim=1)
        outputs = F.conv_transpose1d(inputs, self.ifft_k, stride=self.win_hop)
        t = self.padded_window[None, :, None].repeat(1, 1, inputs.size(-1))
        coff = F.conv_transpose1d(t, self.ola_k, stride=self.win_hop)
        rm_start, rm_end = self.pad_amount, -self.pad_amount
        outputs = outputs[..., rm_start:rm_end]
        coff = coff[..., rm_start:rm_end]
        coff = torch.where(coff > 1e-8, coff, torch.ones_like(coff))
        return (outputs / coff).squeeze(1)


# ── Unit2Control (the Conformer-based parameter predictor) ──────────────────

class Unit2Control(nn.Module):
    def __init__(self, input_channel, block_size, n_spk, output_splits,
                 num_layers=3, dim_model=256, use_norm=False,
                 use_attention=False, use_pitch_aug=False):
        super().__init__()
        self.output_splits = output_splits
        self.f0_embed = nn.Linear(1, dim_model)
        self.phase_embed = nn.Linear(1, dim_model)
        self.volume_embed = nn.Linear(1, dim_model)
        self.n_spk = n_spk
        if n_spk is not None and n_spk > 1:
            self.spk_embed = nn.Embedding(n_spk, dim_model)
        if use_pitch_aug:
            self.aug_shift_embed = nn.Linear(1, dim_model, bias=False)
        else:
            self.aug_shift_embed = None
        self.stack = nn.Sequential(
            weight_norm(nn.Conv1d(input_channel, 512, 3, 1, 1)),
            nn.PReLU(num_parameters=512),
            weight_norm(nn.Conv1d(512, dim_model, 3, 1, 1)),
        )
        self.stack2 = nn.Sequential(
            weight_norm(nn.Conv1d(2 * block_size, 512, 3, 1, 1)),
            nn.PReLU(num_parameters=512),
            weight_norm(nn.Conv1d(512, dim_model, 3, 1, 1)),
        )
        self.decoder = ConformerNaiveEncoder(
            num_layers=num_layers,
            num_heads=8,
            dim_model=dim_model,
            use_norm=use_norm,
            conv_only=not use_attention,
            conv_dropout=0,
            atten_dropout=0.1,
        )
        self.norm = nn.LayerNorm(dim_model)
        self.n_out = sum(output_splits.values()) if isinstance(output_splits, dict) else sum(output_splits)
        self.o_sp = list(output_splits.values()) if isinstance(output_splits, dict) else output_splits
        self.dense_out = weight_norm(nn.Linear(dim_model, self.n_out))
        self.gin_channels = dim_model

    def forward(self, units, source, noise, volume, g):
        exciter = torch.cat((source, noise), dim=-1).transpose(1, 2)
        x = self.stack(units.transpose(1, 2)) + self.stack2(exciter)
        x = x.transpose(1, 2) + self.volume_embed(volume)
        if self.n_spk is not None and self.n_spk > 1 and g is not None:
            x = x + g
        x = self.decoder(x)
        x = self.norm(x)
        e = self.dense_out(x)
        return torch.split(e, self.o_sp, dim=-1)


# ── CombSubSuperFast (the main DDSP synthesiser) ────────────────────────────

class CombSubSuperFast(nn.Module):
    """Combtooth-subtractive synthesiser with harmonic+noise filters.

    Takes ``(cvec_units, mel2ph, f0, volume, g, noise)`` and returns
    ``(normed_mel, raw_mel)``.
    """
    def __init__(self, sampling_rate=44100, block_size=512, win_length=2048,
                 n_unit=768, n_spk=1, num_layers=3, dim_model=256,
                 use_norm=False, use_attention=False, use_pitch_aug=False,
                 f0_min=65):
        super().__init__()
        self.register_buffer("sampling_rate", torch.tensor(sampling_rate))
        self.register_buffer("block_size", torch.tensor(block_size))
        self.register_buffer("win_length", torch.tensor(win_length))
        self.register_buffer("window", torch.hann_window(win_length))
        self.sr = sampling_rate
        self.bs = block_size
        self.wl = win_length
        split_sizes = {
            "harmonic_magnitude": win_length // 2 + 1,
            "harmonic_phase": win_length // 2 + 1,
            "noise_magnitude": win_length // 2 + 1,
            "noise_phase": win_length // 2 + 1,
        }
        self.unit2ctrl = Unit2Control(
            n_unit, block_size, n_spk, split_sizes,
            num_layers=num_layers, dim_model=dim_model,
            use_norm=use_norm, use_attention=use_attention,
            use_pitch_aug=use_pitch_aug,
        )
        self.istft_method = iSTFT(
            win_len=win_length, win_hop=block_size, fft_len=win_length,
            window=self.window,
        )
        self.melext = LogMelSpectrogram(
            sampling_rate, win_length, win_length, block_size,
            128, False, 40, 16000,
        )
        self.spec_max = 2
        self.spec_min = -12
        self.f0_min = f0_min

    def fast_source_gen(self, f0_frames):
        n = torch.arange(self.bs, device=f0_frames.device)
        s0 = f0_frames / self.sr
        ds0 = F.pad(s0[:, 1:, :] - s0[:, :-1, :], (0, 0, 0, 1))
        rad = s0 * (n + 1) + 0.5 * ds0 * n * (n + 1) / self.bs
        s0 = s0 + ds0 * n / self.bs
        rad2 = torch.fmod(rad[..., -1:].float() + 0.5, 1.0) - 0.5
        rad_acc = rad2.cumsum(dim=1).fmod(1.0).to(f0_frames)
        rad += F.pad(rad_acc[:, :-1, :], (0, 0, 1, 0))
        rad -= torch.round(rad)
        return self.msinc(rad / (s0 + 1e-5)).reshape(f0_frames.shape[0], -1)

    @staticmethod
    def msinc(input_):
        input_ = np.pi * input_
        return torch.where(torch.abs(input_) < 1e-5,
                           torch.ones_like(input_),
                           torch.sin(input_) / input_)

    def norm_spec(self, x):
        return (x - self.spec_min) / (self.spec_max - self.spec_min) * 2 - 1

    def align_frame_inputs(self, mel2ph, f0_frames, volume_frames, combtooth):
        target_frames = combtooth.shape[1] // self.bs
        target_samples = target_frames * self.bs
        combtooth = combtooth[:, :target_samples]
        mel2ph = mel2ph[:, :target_frames]
        f0_frames = f0_frames[:, :target_frames]
        volume_frames = volume_frames[:, :target_frames]
        return mel2ph, f0_frames, volume_frames, combtooth

    def align_noise_to_source(self, noise, source):
        target_samples = source.shape[1]
        if noise is None:
            return torch.zeros_like(source)
        return noise[:, :target_samples]

    @staticmethod
    def complex_exp(real, imag):
        mod = torch.exp(real)
        return torch.cat((torch.cos(imag), torch.sin(imag)), dim=-1) * mod

    @staticmethod
    def complex_mul(left, right):
        real = (left[:, :, :, 0] * right[:, :, :, 0] - left[:, :, :, 1] * right[:, :, :, 1]).unsqueeze(-1)
        imag = (left[:, :, :, 0] * right[:, :, :, 1] + left[:, :, :, 1] * right[:, :, :, 0]).unsqueeze(-1)
        return torch.cat((real, imag), dim=-1)

    def forward(self, units_frames, mel2ph, f0_frames, volume_frames,
                g=None, noise=None):
        '''ONNX-friendly path: real-arithmetic complex ops + conv-based iSTFT
        (``istft_method``), avoiding ``torch.istft``/complex tensors which do not
        export to ONNX. This mirrors DDSP-SVS's ``tforward``.

            units_frames: B x n_frames x n_unit
            f0_frames: B x n_frames
            volume_frames: B x n_frames
        Returns: (normed_mel[B,1,128,T], raw_mel[B,128,T])
        '''
        combtooth = self.fast_source_gen(f0_frames.unsqueeze(-1))
        mel2ph, f0_frames, volume_frames, combtooth = self.align_frame_inputs(
            mel2ph, f0_frames, volume_frames, combtooth)
        combtooth_frames = combtooth.view(1, -1, self.bs)

        noise = self.align_noise_to_source(noise, combtooth)
        noise_frames = noise.view(1, -1, self.bs)

        mel2ph_ = mel2ph.unsqueeze(2).repeat([1, 1, units_frames.shape[-1]])
        units_frames = torch.gather(units_frames, 1, mel2ph_)

        volume_frames = volume_frames.unsqueeze(-1)

        harmonic_magnitude, harmonic_phase, noise_magnitude, noise_phase = self.unit2ctrl(
            units_frames, combtooth_frames, noise_frames, volume_frames, g
        )

        src_filter = self.complex_exp(
            harmonic_magnitude.unsqueeze(-1),
            torch.ones_like(harmonic_magnitude).unsqueeze(-1) * np.pi * harmonic_phase.unsqueeze(-1)
        )
        src_filter = torch.cat((src_filter, src_filter[:, -1:, :]), 1)

        noise_filter = self.complex_exp(
            noise_magnitude.unsqueeze(-1),
            torch.ones_like(noise_magnitude).unsqueeze(-1) * np.pi * noise_phase.unsqueeze(-1)
        ) / 128
        noise_filter = torch.cat((noise_filter, noise_filter[:, -1:, :]), 1)

        pad_mode = 'reflect' if combtooth.shape[-1] > self.wl // 2 else 'constant'
        combtooth_stft = torch.stft(
            combtooth, n_fft=self.wl, win_length=self.wl, hop_length=self.bs,
            window=self.window, center=True, return_complex=False, pad_mode=pad_mode)
        noise_stft = torch.stft(
            noise, n_fft=self.wl, win_length=self.wl, hop_length=self.bs,
            window=self.window, center=True, return_complex=False, pad_mode=pad_mode)

        signal_stft = self.complex_mul(combtooth_stft, src_filter.permute(0, 2, 1, 3)) \
            + self.complex_mul(noise_stft, noise_filter.permute(0, 2, 1, 3))
        signal = self.istft_method(signal_stft)

        mel = self.melext(signal)
        return self.norm_spec(mel).unsqueeze(1), mel


# ── Unit2Wav top-level (DDSP + ReFlow, bundled but ReFlow kept separate) ──

class Unit2Wav(nn.Module):
    """Top-level DDSP-SVC model: ``CombSubSuperFast + RectifiedFlow/LYNXNet2``.

    The ``reflow_model`` is built as an attribute but we only use
    ``reflow_model.velocity_fn`` inside ``SvcDDSPOnnx``.
    """
    def __init__(self, sampling_rate, block_size, win_length, n_unit, n_spk,
                 use_norm=False, use_attention=False, use_pitch_aug=False,
                 out_dims=128, n_aux_layers=3, n_aux_chans=256,
                 n_layers=6, n_chans=512, f0_min=65):
        super().__init__()
        self.sampling_rate = sampling_rate
        self.block_size = block_size
        self.ddsp_model = CombSubSuperFast(
            sampling_rate, block_size, win_length, n_unit, n_spk,
            n_aux_layers, n_aux_chans, use_norm, use_attention,
            use_pitch_aug, f0_min,
        )
        # ReFlow is built here so weight-port matches; its velocity_fn is
        # accessed by SvcDDSPOnnx.
        from .reflow import RectifiedFlow, LYNXNet2
        self.reflow_model = RectifiedFlow(
            LYNXNet2(in_dims=out_dims, dim_cond=out_dims,
                     n_layers=n_layers, n_chans=n_chans),
            out_dims=out_dims,
        )


class DotDict(dict):
    def __getattr__(*args):
        val = dict.get(*args)
        return DotDict(val) if type(val) is dict else val
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__
