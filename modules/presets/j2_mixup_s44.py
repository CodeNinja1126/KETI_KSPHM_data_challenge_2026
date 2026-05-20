"""Experiment preset: J2_mixup_s44

Uses base Conv1Transformer fold weights from
experiments/runs/rul_torch/J2_mixup_s44/fold_val{N}/best_model.pt
on top of the default CSC + Huber + online_floor pipeline.
"""

CONFIG = {
    'base_model': 'conv1transformer',
    'features':   ['csc_primary', 'csc_aux', 'life_stage'],
    'stacker':    'huber',
    'posthoc':    'online_floor',
    'output_csv_base': 'j2_mixup_s44_validation',
    'weights_dir':    'experiments/runs/rul_torch/J2_mixup_s44',
    'weights_layout': 'experiment',
}
