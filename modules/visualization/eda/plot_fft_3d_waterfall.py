"""(EDA) 3D Plotly waterfall FFT plot for a Train bearing's file sequence.
Ported from fft_3d.ipynb.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from nptdms import TdmsFile
from scipy.fft import fft, fftfreq

from modules.data_io.tdms.list_tdms_files import list_train
from modules.params.signal_params import FS


def plot(train_id: int, save_path: str | Path | None = None,
         stride: int = 3, channel: int = 0,
         freq_max_hz: float = 2000.0,
         downsample_factor: int = 20) -> None:
    """Render an interactive 3D waterfall plot of FFT amplitude across file index.

    train_id           : which train bearing to plot
    stride             : take every Nth file (default every 3rd)
    channel            : 0-indexed channel to FFT (default CH1)
    freq_max_hz        : upper frequency bound for the plot
    downsample_factor  : decimate FFT bins by this factor for plotting
    save_path          : if given, save Plotly HTML; else fig.show()
    """
    import plotly.graph_objects as go
    import plotly.colors as pc

    files = list_train(train_id)
    selected = files[::stride]
    if not selected:
        raise ValueError(f'No TDMS files found for Train{train_id}.')

    fig = go.Figure()
    colors = pc.sample_colorscale('Viridis', max(len(selected), 1))

    for idx, fpath in enumerate(selected):
        tdms = TdmsFile.read(str(fpath))
        group = tdms.groups()[0]
        chan = group.channels()[channel]
        data = chan.read_data()

        N = len(data)
        yf = fft(data)
        xf = fftfreq(N, 1.0 / FS)
        keep = (xf >= 0) & (xf <= freq_max_hz)
        xf_f = xf[keep]
        amp_f = (2.0 / N) * np.abs(yf[keep])

        xf_p = xf_f[::downsample_factor]
        amp_p = amp_f[::downsample_factor]
        y_val = [idx * stride] * len(xf_p)

        fig.add_trace(go.Scatter3d(
            x=xf_p, y=y_val, z=amp_p,
            mode='lines',
            line=dict(color=colors[idx], width=2),
            showlegend=False,
        ))

    fig.update_layout(
        title=f'3D Waterfall FFT — Train{train_id} (CH{channel + 1})',
        scene=dict(
            xaxis=dict(title='Frequency (Hz)', range=[0, freq_max_hz]),
            yaxis=dict(title='File Sequence (Time progression)'),
            zaxis=dict(title='FFT Amplitude', range=[0, 0.1]),
        ),
        width=900, height=700, margin=dict(r=20, b=10, l=10, t=40),
    )

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(save_path))
    else:
        fig.show()
