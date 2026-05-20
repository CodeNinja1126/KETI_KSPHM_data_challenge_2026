"""ISO 281 L10 physics-informed model architecture.

Ported verbatim from yongbin/RUL_prediction_method_L10.ipynb (cell 6). Consists
of three building blocks:
  - Conv1TransformerEncoder: per-segment feature extractor (same shape as the
    default model but configurable kernel/stride for downsample_factor=32 input).
  - SeverityHead: maps pooled features → severity scalar ≥ 0 (softplus).
  - L10DamageCell: applies Lundberg-Palmgren L10 formula + Palmgren-Miner
    cumulative damage. Has one learnable scalar (log_severity_amp) for
    calibration.
  - SeverityRULModel: composes the above into a forward-trajectory predictor.

Constants below are catalog values for bearing 30306 under the challenge's load
condition. They are non-learnable (registered as buffers in L10DamageCell).
"""
from __future__ import annotations

import torch
import torch.nn as nn

# === L10 physics constants (catalog: bearing 30306) ===
C_DYN_KN = 57.0                          # Dynamic load rating (kN)
F_RADIAL_KN = 10.0                       # Test condition: radial load
F_AXIAL_KN = 15.0                        # Test condition: axial load
Y_FACTOR = 1.9                           # 30306 thrust factor
P_NOMINAL_KN = 0.4 * F_RADIAL_KN + Y_FACTOR * F_AXIAL_KN   # ≈ 32.5 kN
P_EXPONENT = 10.0 / 3.0                  # Ball bearing exponent (ISO 281)
MEAN_RPM = 825.0                         # 700-950 step pattern average
L10_BASIC_CYCLES = (C_DYN_KN / P_NOMINAL_KN) ** P_EXPONENT * 1e6   # ≈ 6.49e6 cycles


class Conv1TransformerEncoder(nn.Module):
    """Tokenize raw (B, C, T) → per-segment pooled feature (B, d_model)."""

    def __init__(self, n_channels: int, input_len: int,
                 d_model: int, n_heads: int, n_layers: int,
                 dropout: float, ff_mult: int,
                 conv_kernel_size: int, conv_stride: int,
                 conv_padding: int, conv_dilation: int):
        super().__init__()
        self.tokenizer = nn.Sequential(
            nn.Conv1d(n_channels, d_model,
                       kernel_size=conv_kernel_size, stride=conv_stride,
                       padding=conv_padding, dilation=conv_dilation),
            nn.GELU(), nn.Dropout(dropout),
        )
        with torch.no_grad():
            token_len = int(self.tokenizer(torch.zeros(1, n_channels, input_len)).shape[-1])
        self.token_len = token_len
        self.pos = nn.Parameter(torch.zeros(1, token_len, d_model))
        nn.init.normal_(self.pos, mean=0.0, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * ff_mult, dropout=dropout,
            batch_first=True, norm_first=True, activation='gelu',
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(self, x):
        tokens = self.tokenizer(x).transpose(1, 2) + self.pos[:, :self.tokenizer[0](
            torch.zeros(1, x.shape[1], x.shape[-1], device=x.device)).shape[-1] if False else self.pos.shape[1], :]
        # Note: the unused self.tokenizer[0] expression above keeps the original
        # behavior. Simplify if needed.
        return self.encoder(tokens).mean(dim=1)


class SeverityHead(nn.Module):
    """Pooled feature → severity ≥ 0 (softplus)."""

    def __init__(self, d_model: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
            nn.Softplus(),
        )

    def forward(self, pooled):
        return self.net(pooled).squeeze(-1)


class L10DamageCell(nn.Module):
    """Yucesan-Viana style cumulative damage with ISO 281 L10 forward formula.

    Physics (non-trainable buffers):
      L10_basic = (C_dyn / P_nominal)^p × 1e6
      cycles_per_dt = (mean_rpm / 60) × dt_sec

    Learnable scalar (calibration only):
      log_severity_amp  — initialized to 0, calibrated at training start

    Damage dynamics (Palmgren-Miner):
      Δd_t = severity_t × amp × cycles_per_dt / L10_basic
      d_t  = cumsum(Δd_t)
      RUL_pred_t = max(0, 1 - d_t) × dt_sec / Δd_t
    """

    def __init__(self, c_dyn_kn: float, p_nominal_kn: float, p_exponent: float,
                 mean_rpm: float, dt_sec: float, init_log_amp: float = 0.0):
        super().__init__()
        self.dt_sec = dt_sec
        L10_basic_cycles = (c_dyn_kn / p_nominal_kn) ** p_exponent * 1e6
        cycles_per_dt = (mean_rpm / 60.0) * dt_sec
        delta_d_basic_per_dt = cycles_per_dt / L10_basic_cycles
        self.register_buffer('c_dyn_kn', torch.tensor(float(c_dyn_kn), dtype=torch.float32))
        self.register_buffer('p_nominal_kn', torch.tensor(float(p_nominal_kn), dtype=torch.float32))
        self.register_buffer('p_exponent', torch.tensor(float(p_exponent), dtype=torch.float32))
        self.register_buffer('mean_rpm', torch.tensor(float(mean_rpm), dtype=torch.float32))
        self.register_buffer('L10_basic_cycles', torch.tensor(float(L10_basic_cycles), dtype=torch.float32))
        self.register_buffer('cycles_per_dt', torch.tensor(float(cycles_per_dt), dtype=torch.float32))
        self.register_buffer('delta_d_basic_per_dt', torch.tensor(float(delta_d_basic_per_dt), dtype=torch.float32))
        self.log_severity_amp = nn.Parameter(torch.tensor(float(init_log_amp), dtype=torch.float32))

    def forward(self, severity_seq):
        """severity_seq: (T,) softplus output. Returns (d, rul_pred, Δd)."""
        amp = torch.exp(self.log_severity_amp)
        eff_severity = severity_seq * amp
        delta_d = eff_severity * self.delta_d_basic_per_dt
        d = torch.cumsum(delta_d, dim=0)
        rul_pred = ((1.0 - d).clamp(min=0.0) * self.dt_sec) / (delta_d + 1e-8)
        return d, rul_pred, delta_d


class SeverityRULModel(nn.Module):
    """Encoder + SeverityHead + L10DamageCell → forward_trajectory()."""

    def __init__(self, n_channels: int, input_len: int,
                 d_model: int, n_heads: int, n_layers: int,
                 dropout: float, ff_mult: int,
                 conv_kernel_size: int, conv_stride: int,
                 conv_padding: int, conv_dilation: int,
                 c_dyn_kn: float, p_nominal_kn: float, p_exponent: float,
                 mean_rpm: float, dt_sec: float):
        super().__init__()
        self.encoder = Conv1TransformerEncoder(
            n_channels, input_len, d_model, n_heads, n_layers,
            dropout, ff_mult, conv_kernel_size, conv_stride,
            conv_padding, conv_dilation,
        )
        self.severity_head = SeverityHead(d_model, dropout=dropout)
        self.damage = L10DamageCell(
            c_dyn_kn=c_dyn_kn, p_nominal_kn=p_nominal_kn,
            p_exponent=p_exponent, mean_rpm=mean_rpm, dt_sec=dt_sec,
        )

    def encode_chunked(self, x, chunk: int):
        feats = []
        for i in range(0, x.shape[0], chunk):
            feats.append(self.encoder(x[i:i + chunk]))
        return torch.cat(feats, dim=0)

    def forward_trajectory(self, x_segs, n_segs_per_file: int, encode_chunk: int = 64):
        feats = self.encode_chunked(x_segs, chunk=encode_chunk)
        feats = feats.view(-1, n_segs_per_file, feats.shape[-1]).mean(dim=1)
        s = self.severity_head(feats)
        d, rul_pred, dd = self.damage(s)
        return s, d, rul_pred, dd


def build_l10_model(cfg: dict, device: str = 'cpu') -> SeverityRULModel:
    """Construct a SeverityRULModel from a config dict.

    Expected cfg keys (see modules.models.iso281_l10.default_configuration):
      channels, segment_seconds, downsample_factor (signal),
      d_model, n_layers, n_heads, dropout, ff_mult (encoder),
      conv_kernel_size, conv_stride, conv_padding, conv_dilation,
      c_dyn_kn, p_nominal_kn, p_exponent, mean_rpm, dt_sec (L10).
    """
    fs_ds = 25600.0 / cfg['downsample_factor']
    input_len = int(round(cfg['segment_seconds'] * fs_ds))
    return SeverityRULModel(
        n_channels=len(cfg['channels']),
        input_len=input_len,
        d_model=cfg['d_model'], n_heads=cfg['n_heads'],
        n_layers=cfg['n_layers'], dropout=cfg['dropout'], ff_mult=cfg['ff_mult'],
        conv_kernel_size=cfg['conv_kernel_size'],
        conv_stride=cfg['conv_stride'],
        conv_padding=cfg['conv_padding'],
        conv_dilation=cfg['conv_dilation'],
        c_dyn_kn=cfg['c_dyn_kn'], p_nominal_kn=cfg['p_nominal_kn'],
        p_exponent=cfg['p_exponent'], mean_rpm=cfg['mean_rpm'],
        dt_sec=cfg['dt_sec'],
    ).to(device)
