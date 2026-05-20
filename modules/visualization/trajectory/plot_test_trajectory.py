"""6-panel test trajectory plot (no ground truth)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from modules.visualization.trajectory.color_palette import (
    COLOR_SEG, COLOR_FILE, COLOR_ONLINE, COLOR_OFFLINE,
)


def plot(test_results: list[dict], out_path: Path) -> None:
    """test_results: list of dicts per bearing with keys:
       't', 'seg_t', 'seg_pred', 'file_base_pred',
       'pred_online', 'pred_offline' (optional), 'test_id'.
    """
    fig, axes = plt.subplots(2, 3, figsize=(19.8, 11.0))
    for ax, r in zip(axes.flat, test_results):
        tid = r['test_id']
        t_hr = r['t'] / 3600.0
        seg_t_hr = r['seg_t'] / 3600.0
        ax.scatter(seg_t_hr, r['seg_pred'], s=5, alpha=0.25,
                   color=COLOR_SEG, label='Base seg prediction (raw)', zorder=1)
        ax.scatter(t_hr, r['file_base_pred'], s=18, alpha=0.7,
                   color=COLOR_FILE, label='Base file prediction (mean)', zorder=2)
        ax.plot(t_hr, r['pred_online'], color=COLOR_ONLINE, linewidth=2.0,
                label='Online prediction (causal)', zorder=4)
        if r.get('pred_offline') is not None:
            ax.plot(t_hr, r['pred_offline'], color=COLOR_OFFLINE, linewidth=2.0,
                    linestyle='--', label='Offline prediction (non-causal)', zorder=3)
        ax.set_xlabel('Elapsed time (hours)')
        ax.set_ylabel('Remaining Useful Life (sec)')
        ax.set_title(f'Test{tid}  (n={r["n_files"]} files)')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_ylim(bottom=0)
    fig.suptitle('Test trajectories', y=1.00, fontsize=12)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=100, bbox_inches='tight')
    plt.close(fig)
