"""Experiment preset: G2_overw4_s44

Uses base Conv1Transformer fold weights from
experiments/runs/rul_torch/G2_overw4_s44/fold_val{N}/best_model.pt
on top of the default CSC + Huber + online_floor pipeline.
"""

CONFIG = {
    'base_model': 'conv1transformer',
    'features':   ['csc_primary', 'csc_aux', 'life_stage'],
    'stacker':    'huber',
    'posthoc':    'online_floor',
    'output_csv_base': 'g2_overw4_s44_validation',
    'weights_dir':    'experiments/runs/rul_torch/G2_overw4_s44',
    'weights_layout': 'experiment',
}
