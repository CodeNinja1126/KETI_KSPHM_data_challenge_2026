"""ISO 281 L10 physics-informed pipeline (Layer 1 swapped). Stub-dependent.

When iso281_l10 base model is fully ported, this preset becomes runnable.
"""

CONFIG = {
    'base_model': 'iso281_l10',
    'features':   [],
    'stacker':    None,
    'posthoc':    'online_floor',
    'output_csv_base': 'l10_test_predictions',
}
