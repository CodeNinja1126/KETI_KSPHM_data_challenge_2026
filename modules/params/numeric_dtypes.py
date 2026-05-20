"""Numerical dtype + z-norm clipping constants."""

import numpy as np

DTYPE = np.float32           # float dtype used throughout (submission rule)
ZNORM_CLIP = 8.0             # clip per-segment z-normalized inputs to [-ZNORM_CLIP, +ZNORM_CLIP]
