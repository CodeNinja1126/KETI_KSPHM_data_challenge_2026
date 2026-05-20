"""Console summary printed at end of a pipeline run."""
from __future__ import annotations

from modules.params.paths import RESULTS_DIR, WEIGHTS_DIR


def print_(state: dict) -> None:
    print('=' * 70)
    print('Bearing RUL Prediction — Pipeline Summary')
    print('=' * 70)
    cv = state.get('cv_summary')
    if cv:
        print(f"  Validation (4-fold OOF CV):  {cv['mean']:.4f} ± {cv['std']:.4f}\n")
        print(f"  Per-fold cs:")
        for pf in cv['per_fold']:
            print(f"    Train{pf['fold']}: {pf['cs']:.4f} (n={pf['n']} files)")
    cfg = state.get('config', {})
    print(f"\n  Pipeline config:")
    print(f"    base_model = {cfg.get('base_model')}")
    print(f"    features   = {cfg.get('features')}")
    print(f"    stacker    = {cfg.get('stacker')}")
    print(f"    posthoc    = {cfg.get('posthoc')}")
    if 'phase' in state:
        print(f"    phase      = {state.get('phase')}")
    print(f"\n  Outputs (in {RESULTS_DIR}):")
    for p in sorted(RESULTS_DIR.glob('*')):
        print(f"    {p.name}")
    print(f"\n  Weights (in {WEIGHTS_DIR}):")
    for p in sorted(WEIGHTS_DIR.glob('*')):
        print(f"    {p.name}")
