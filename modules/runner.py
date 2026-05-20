"""Generic 4-layer pipeline runner.

Supports separate `train` and `test` phases:
  - train: prepare / optionally train base weights, run train CV, fit stacker
  - test : load saved weights + stacker bundle, generate submission CSV
  - run  : train then test in one process
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from modules import registry
from modules.evaluation.cv.leave_one_bearing_out_cv import evaluate as _lobo_cv
from modules.evaluation.cv.summarize_fold_metrics import summarize as _summarize
from modules.features.concatenate_feature_blocks import (
    compose_for_train as _compose_train,
    compose_for_test as _compose_test,
)
from modules.params import bearing_ids, paths
from modules.stacking.utils.blend_predictions import combine as _blend
from modules.stacking.utils.predict_residual_correction import predict as _predict_residual
from modules.submission.print_summary import print_ as _print_summary
from modules.submission.write_submission_csv import write as _write_csv
from modules.visualization.trajectory.plot_train_trajectory import plot as _plot_train
from modules.visualization.trajectory.plot_test_trajectory import plot as _plot_test


def normalize_config(config: dict) -> dict:
    """Normalize legacy configs to the single-posthoc contract."""
    cfg = dict(config)
    if 'posthoc' in cfg and cfg['posthoc']:
        cfg.pop('posthocs', None)
        return cfg
    posthocs = cfg.pop('posthocs', None)
    if posthocs:
        cfg['posthoc'] = posthocs[0]
        return cfg
    raise KeyError("CONFIG must define 'posthoc' (or legacy 'posthocs').")


def _resolve_weights_source(base, config: dict) -> None:
    weights_dir = config.get('weights_dir')
    weights_layout = config.get('weights_layout', 'flat')
    if weights_dir is not None and hasattr(base, 'set_weights_source'):
        base.set_weights_source(Path(weights_dir), layout=weights_layout)


def _load_stacker_bundle(stacker_pkl: str | Path) -> dict:
    with open(stacker_pkl, 'rb') as f:
        return pickle.load(f)


def run_train(config: dict, skip_viz: bool = False) -> dict:
    """Run the train-only phase: base weight prep + CV + final stacker fit."""
    config = normalize_config(config)
    base = registry.load_base_model(config['base_model'])
    feats = [registry.load_feature(fid) for fid in config['features']]
    stck = registry.load_stacker(config['stacker']) if config.get('stacker') else None
    _resolve_weights_source(base, config)

    state: dict = {'config': config, 'phase': 'train'}

    if config.get('base_source', 'load') == 'train':
        if not hasattr(base, 'train_folds'):
            raise ValueError(f"Base model {config['base_model']} does not support training from raw data.")
        weights_dir = Path(config.get('weights_dir', paths.WEIGHTS_DIR))
        print(f'[Layer 1 train] training base weights -> {weights_dir}')
        state['base_training_summary'] = base.train_folds(
            output_dir=weights_dir,
            seed=int(config.get('seed', 46)),
            batch_size=int(config.get('batch_size', 32)),
            max_epochs=int(config.get('max_epochs', 32)),
            patience=int(config.get('patience', 10)),
            learning_rate=float(config.get('learning_rate', 4e-4)),
            weight_decay=float(config.get('weight_decay', 1e-3)),
            device=str(config.get('device', 'auto')),
            loss=str(config.get('loss', 'asymmetric_smooth_l1')),
            over_pred_weight=float(config.get('over_pred_weight', 3.0)),
            force=bool(config.get('force_retrain', False)),
        )
        _resolve_weights_source(base, {**config, 'weights_dir': str(weights_dir), 'weights_layout': 'flat'})

    # === Layer 1 on all train bearings (always — needed for CV + final fit) ===
    print('[Layer 1] base predictor on train bearings...')
    state['train_base_pred'] = {tid: base.predict_train(tid)
                                  for tid in bearing_ids.TRAIN_IDS}

    # === Layer 2 (composable; can be empty) ===
    if feats:
        print(f'[Layer 2] features = {[f.FEATURE_ID for f in feats]}')
        state['train_features'] = _compose_train(feats, bearing_ids.TRAIN_IDS)

    # === Layer 3 (optional — only meaningful with features) ===
    if stck and feats:
        print(f'[Layer 3] stacker = {config["stacker"]}, 4-fold CV...')
        cv_details = _lobo_cv(state['train_features'], state['train_base_pred'], stck)
        state['cv_details'] = cv_details
        state['cv_summary'] = _summarize(cv_details)

        if not skip_viz:
            _plot_train(cv_details, state['train_base_pred'],
                          out_path=paths.RESULTS_DIR / 'train_trajectories.png',
                          cs_summary=state['cv_summary'])

        # Fit final stacker on all 4 bearings
        X_all = np.vstack([state['train_features'][tid] for tid in bearing_ids.TRAIN_IDS])
        y_all = np.concatenate([
            state['train_base_pred'][tid]['actual'] - state['train_base_pred'][tid]['base_pred']
            for tid in bearing_ids.TRAIN_IDS
        ])
        state['stacker_bundle'] = stck.fit_final(
            X_all,
            y_all,
            save_pkl=True,
            pkl_path=Path(config.get('stacker_pkl', paths.WEIGHTS_DIR / 'stacking_model.pkl')),
        )

    # === Summary ===
    _print_summary(state)
    return state


def run_test(config: dict, skip_viz: bool = False, state: dict | None = None) -> dict:
    """Run the test-only phase from saved weights + optional stacker pickle."""
    config = normalize_config(config)
    base = registry.load_base_model(config['base_model'])
    feats = [registry.load_feature(fid) for fid in config['features']]
    stck = registry.load_stacker(config['stacker']) if config.get('stacker') else None
    posthoc = registry.load_posthoc(config['posthoc'])
    csv_base = config.get('output_csv_base', 'submission')
    _resolve_weights_source(base, config)

    state = {'config': config, 'phase': 'test', **(state or {})}

    print(f'[Layer 1 → test] {len(bearing_ids.TEST_IDS)} test bearings...')
    state['test_base'] = {tid: base.predict_test(tid) for tid in bearing_ids.TEST_IDS}

    if stck and feats:
        stacker_bundle = state.get('stacker_bundle')
        if stacker_bundle is None:
            stacker_bundle = _load_stacker_bundle(config.get('stacker_pkl', paths.WEIGHTS_DIR / 'stacking_model.pkl'))
            state['stacker_bundle'] = stacker_bundle
        residuals = {}
        for tid in bearing_ids.TEST_IDS:
            X_t = _compose_test(feats, tid)
            residuals[tid] = _predict_residual(stacker_bundle, X_t)
        state['test_combined'] = {
            tid: _blend(state['test_base'][tid]['base_pred'], residuals[tid])
            for tid in bearing_ids.TEST_IDS
        }
    else:
        state['test_combined'] = {
            tid: state['test_base'][tid]['base_pred'].copy()
            for tid in bearing_ids.TEST_IDS
        }

    print(f'[Layer 4] posthoc = {config["posthoc"]}')
    floored = {
        tid: posthoc.apply(state['test_combined'][tid], state['test_base'][tid]['t'])
        for tid in bearing_ids.TEST_IDS
    }
    state['posthoc_results'] = {posthoc.POSTHOC_ID: floored}
    out_path = paths.RESULTS_DIR / f"{csv_base}.csv"
    _write_csv(floored, state['test_base'], out_path)

    if not skip_viz:
        test_plot_data = []
        for tid in bearing_ids.TEST_IDS:
            tb = state['test_base'][tid]
            test_plot_data.append({
                'test_id': tid,
                'n_files': tb['n_files'],
                't': tb['t'],
                'seg_t': tb['seg_t'],
                'seg_pred': tb['seg_pred'],
                'file_base_pred': tb['base_pred'],
                'pred_online': floored[tid],
                'pred_offline': None,
            })
        _plot_test(test_plot_data, out_path=paths.RESULTS_DIR / 'test_trajectories.png')

    _print_summary(state)
    return state


def run(config: dict, skip_viz: bool = False) -> dict:
    """Execute train then test sequentially with the same config."""
    train_state = run_train(config, skip_viz=skip_viz)
    return run_test(config, skip_viz=skip_viz, state=train_state)
