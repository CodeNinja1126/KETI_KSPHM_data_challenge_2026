"""Default preset = current submission (Conv1Transformer + CSC + Huber + online_floor).

Reproduces val cs 0.7685 ± 0.048 (4-fold), honest nested-CV 0.7379 ± 0.023.
"""

CONFIG = {
    'base_model': 'conv1transformer',
    'features':   ['csc_primary', 'csc_aux', 'life_stage'],
    'stacker':    'huber',
    'posthoc':    'online_floor',
    'output_csv_base': 'team_validation',
}
