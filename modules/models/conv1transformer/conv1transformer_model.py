"""Conv1Transformer nn.Module definition.

Architecture (must match training weights):
  Conv1d(in=4, out=BASE_EMBED, kernel=128, stride=64, padding=0)
  → GELU → Dropout(0.3)
  → learned positional embedding (std=0.02)
  → TransformerEncoder(num_layers=2, d_model=64, n_heads=4, ff=4×, norm_first, GELU)
  → mean-pool over time
  → LayerNorm → Linear(64→64) → GELU → Dropout → Linear(64→1)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from modules.params.conv1transformer_params import (
    BASE_EMBED, BASE_LAYERS, BASE_HEADS, BASE_FF_MULT, BASE_DROPOUT,
    BASE_CONV_KERNEL, BASE_CONV_STRIDE, BASE_CONV_PAD,
)
from modules.params.signal_params import SEG_LEN


class Conv1Transformer(nn.Module):
    """Outputs a single scalar per segment: z-normalized RUL_norm.

    Caller must denormalize via `pred * y_std + y_mean` (target stats stored in
    the per-fold summary.json — see load_fold_weights.py).
    """

    def __init__(self):
        super().__init__()
        self.tokenizer = nn.Sequential(
            nn.Conv1d(4, BASE_EMBED, kernel_size=BASE_CONV_KERNEL,
                       stride=BASE_CONV_STRIDE, padding=BASE_CONV_PAD),
            nn.GELU(), nn.Dropout(BASE_DROPOUT),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 4, SEG_LEN)
            token_len = int(self.tokenizer(dummy).shape[-1])
        self.pos = nn.Parameter(torch.zeros(1, token_len, BASE_EMBED))
        nn.init.normal_(self.pos, mean=0.0, std=0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=BASE_EMBED, nhead=BASE_HEADS,
            dim_feedforward=BASE_EMBED * BASE_FF_MULT,
            dropout=BASE_DROPOUT, batch_first=True,
            norm_first=True, activation='gelu',
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=BASE_LAYERS)
        self.head = nn.Sequential(
            nn.LayerNorm(BASE_EMBED),
            nn.Linear(BASE_EMBED, BASE_EMBED),
            nn.GELU(),
            nn.Dropout(BASE_DROPOUT),
            nn.Linear(BASE_EMBED, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 4, T) → (B,) z-normalized RUL_norm."""
        tokens = self.tokenizer(x).transpose(1, 2) + self.pos[:, :self.pos.shape[1], :]
        encoded = self.encoder(tokens).mean(dim=1)
        return self.head(encoded).squeeze(-1)
