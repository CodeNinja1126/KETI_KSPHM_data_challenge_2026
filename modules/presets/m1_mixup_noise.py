"""Experiment preset: M1_mixup_noise

Uses base Conv1Transformer fold weights from
experiments/runs/rul_torch/M1_mixup_noise/fold_val{N}/best_model.pt
on top of the default CSC + Huber + online_floor pipeline.
"""

CONFIG = {
    'base_model': 'conv1transformer',
    'features':   ['csc_primary', 'csc_aux', 'life_stage'],
    'stacker':    'huber',
    'posthoc':    'online_floor',
    'output_csv_base': 'm1_mixup_noise_validation',
    'weights_dir':    'experiments/runs/rul_torch/M1_mixup_noise',
    'weights_layout': 'experiment',
}
