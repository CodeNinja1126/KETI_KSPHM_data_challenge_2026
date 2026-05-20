"""Experiment preset: overw3_lr2e4_E64P20

Uses base Conv1Transformer fold weights from
experiments/runs/rul_torch/overw3_lr2e4_E64P20/fold_val{N}/best_model.pt
on top of the default CSC + Huber + online_floor pipeline.
"""

CONFIG = {
    'base_model': 'conv1transformer',
    'features':   ['csc_primary', 'csc_aux', 'life_stage'],
    'stacker':    'huber',
    'posthoc':    'online_floor',
    'output_csv_base': 'overw3_lr2e4_e64p20_validation',
    'weights_dir':    'experiments/runs/rul_torch/overw3_lr2e4_E64P20',
    'weights_layout': 'experiment',
}
