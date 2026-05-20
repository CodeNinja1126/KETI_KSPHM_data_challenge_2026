"""Layer 1 + Layer 4 only — Conv1Transformer + online_floor, no features, no stacker.

Used to isolate the base model's contribution. Expected val cs ≈ 0.58.
"""

CONFIG = {
    'base_model': 'conv1transformer',
    'features':   [],
    'stacker':    None,
    'posthoc':    'online_floor',
    'output_csv_base': 'conv1t_only_validation',
}
