"""Vibration signal acquisition + segmentation constants."""

FS = 25600.0          # sampling frequency (Hz)
MID_SEC = 10.0        # use the middle MID_SEC seconds of each 60-s TDMS file
DOWNSAMPLE = 16       # block-mean factor applied to the cropped 10-s window
SEG_LEN = int(MID_SEC * FS // DOWNSAMPLE)   # 16000 samples per segment after downsample
