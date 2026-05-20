"""Conv1Transformer base predictor hyperparameters (must match training weights)."""

BASE_EMBED = 64          # token embedding dimension (= d_model)
BASE_LAYERS = 2          # number of Transformer encoder layers
BASE_HEADS = 4           # multi-head attention heads
BASE_FF_MULT = 4         # feed-forward inner width = BASE_EMBED * BASE_FF_MULT
BASE_DROPOUT = 0.3       # dropout in tokenizer / encoder / head

# Conv1D tokenizer
BASE_CONV_KERNEL = 128
BASE_CONV_STRIDE = 64
BASE_CONV_PAD = 0
