"""(EDA) Dual-axis plot of one TDMS file's 4-channel vibration + the matching
Operation CSV (RPM / Torque / temperature). Ported from plot_tdms.ipynb.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from nptdms import TdmsFile

from modules.data_io.operation.read_operation_csv import read as _read_op


def plot(tdms_path: str | Path, op_csv_path: str | Path | None = None,
         save_path: str | Path | None = None) -> None:
    """Render the vibration waveform (4 CHs) and (optionally) the matching
    Operation CSV channels (RPM, Torque, TC SP Front / Rear).

    If `save_path` is given, the figure is saved instead of shown.
    """
    plt.rcParams['axes.unicode_minus'] = False
    tdms = TdmsFile.read(str(tdms_path))
    df_tdms = tdms.as_dataframe()

    if op_csv_path is None:
        # Single-plot mode: vibration only
        fig, ax = plt.subplots(figsize=(15, 6))
        for col in df_tdms.columns:
            ax.plot(df_tdms.index, df_tdms[col], label=col, linewidth=0.6)
        ax.set_title(f'Vibration — {Path(tdms_path).name}')
        ax.set_xlabel('No. of Samples')
        ax.set_ylabel('Vibration Amplitude')
        ax.legend(loc='upper right', bbox_to_anchor=(1.15, 1), fontsize=8)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
    else:
        df_op = _read_op(op_csv_path)
        df_op.columns = [c.strip() for c in df_op.columns]
        if 'Time[sec]' in df_op.columns:
            df_op.set_index('Time[sec]', inplace=True)

        n_op = len(df_op.columns)
        fig, axes = plt.subplots(nrows=n_op + 1, ncols=1, figsize=(15, 3 + 2 * n_op),
                                   sharex=False)
        # Vibration on top
        for col in df_tdms.columns:
            axes[0].plot(df_tdms.index, df_tdms[col], label=col, linewidth=0.6)
        axes[0].set_title(f'Vibration — {Path(tdms_path).name}')
        axes[0].set_ylabel('Vibration')
        axes[0].legend(loc='upper right', fontsize=7)
        axes[0].grid(True, alpha=0.3)
        # Operation channels below
        for i, col in enumerate(df_op.columns):
            ax = axes[i + 1]
            ax.plot(df_op.index, df_op[col], color=f'C{i}', linewidth=1.5)
            ax.set_ylabel(col)
            ax.grid(True, alpha=0.3)
        axes[-1].set_xlabel('Time [sec]')
        plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=120, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()
