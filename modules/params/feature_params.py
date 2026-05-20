"""Cyclostationary feature extractor parameters."""

NPY_NW = 512                 # primary CSC STFT window (numpy backend)
AUX_NW = 384                 # auxiliary CSC STFT window (torch backend, different resolution)
# Channel indices are 0-INDEXED. CH2 (1-indexed) = index 1; CH3 (1-indexed) = index 2.
PRIMARY_CHANNELS = (1, 2)    # 0-indexed channels for primary CSC = CH2 + CH3 (1-indexed)
AUX_CHANNEL = 2              # 0-indexed channel for auxiliary CSC = CH3 (1-indexed)
ALPHA_MAX_HZ = 500.0         # cyclic frequency limit for CMS
