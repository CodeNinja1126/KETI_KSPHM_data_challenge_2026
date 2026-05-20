"""Default configuration for the L10 model (mirrors the L10 notebook constants)."""
from __future__ import annotations

from modules.models.iso281_l10.iso281_l10_model import (
    C_DYN_KN, P_NOMINAL_KN, P_EXPONENT, MEAN_RPM,
)

CHANNELS = ['CH1', 'CH2', 'CH3', 'CH4']
SEGMENT_SECONDS = 10.0
N_SEGMENTS_PER_FILE = 6                  # = 60 / 10
DOWNSAMPLE_FACTOR = 32
DT_SEC = 600.0                           # one file interval (training)

# Encoder hyperparameters
D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
DROPOUT = 0.3
FF_MULT = 4
CONV_KERNEL_SIZE = 64
CONV_STRIDE = 32
CONV_PADDING = 0
CONV_DILATION = 1

# Loss
LAMBDA_FAILURE = 5.0
OVER_PRED_WEIGHT = 2.5

# Training
SEED = 46
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 60
PATIENCE = 12
ENCODE_CHUNK = 64
GRAD_CLIP = 1.0


def build_cfg() -> dict:
    """Returns a config dict suitable for build_l10_model()."""
    return {
        'channels': CHANNELS,
        'segment_seconds': SEGMENT_SECONDS,
        'n_segs_per_file': N_SEGMENTS_PER_FILE,
        'downsample_factor': DOWNSAMPLE_FACTOR,
        'dt_sec': DT_SEC,
        'd_model': D_MODEL, 'n_layers': N_LAYERS, 'n_heads': N_HEADS,
        'dropout': DROPOUT, 'ff_mult': FF_MULT,
        'conv_kernel_size': CONV_KERNEL_SIZE,
        'conv_stride': CONV_STRIDE,
        'conv_padding': CONV_PADDING,
        'conv_dilation': CONV_DILATION,
        'c_dyn_kn': C_DYN_KN, 'p_nominal_kn': P_NOMINAL_KN,
        'p_exponent': P_EXPONENT, 'mean_rpm': MEAN_RPM,
    }
