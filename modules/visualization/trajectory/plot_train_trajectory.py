"""4-panel train (4-fold OOF) trajectory plot.

For each fold, overlays:
  - segment-level base prediction (gray scatter)
  - file-level base prediction (light-blue scatter)
  - online_floor prediction (red solid)
  - ground truth RUL (blue solid)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from modules.visualization.trajectory.color_palette import (
    COLOR_SEG, COLOR_FILE, COLOR_ONLINE, COLOR_GT,
)


def plot(cv_details: list[dict], train_base_pred: dict, out_path: Path,
         cs_summary: dict | None = None) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.9))
    for ax, d in zip(axes.flat, cv_details):
        val_f = d['fold']
        bp = train_base_pred[val_f]
        t_seg_h = bp['seg_t'] / 3600.0
        t_hr = d['t_ordered'] / 3600.0
        ax.scatter(t_seg_h, bp['seg_pred'], s=5, alpha=0.25,
                   color=COLOR_SEG, label='Base seg prediction (raw)', zorder=1)
        ax.scatter(t_hr, d['base_pred_ordered'], s=18, alpha=0.7,
                   color=COLOR_FILE, label='Base file prediction (median)', zorder=2)
        ax.plot(t_hr, d['pred_online'], color=COLOR_ONLINE, linewidth=2.0,
                label='Online prediction (causal)', zorder=4)
        ax.plot(t_hr, d['actual_ordered'], color=COLOR_GT, linewidth=2.0,
                label='Ground truth RUL', zorder=5)
        ax.set_xlabel('Elapsed time (hours)')
        ax.set_ylabel('Remaining Useful Life (sec)')
        ax.set_title(f'Train{val_f}  (n={d["n"]} files, cs={d["cs"]:.4f})')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_ylim(bottom=0)
    if cs_summary is not None:
        fig.suptitle(f'Train validation — 4-fold honest OOF '
                     f'(mean cs {cs_summary["mean"]:.4f} ± {cs_summary["std"]:.4f})',
                     y=1.00, fontsize=12)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=130, bbox_inches='tight')
    plt.close(fig)
