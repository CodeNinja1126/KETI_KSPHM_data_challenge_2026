"""KETI KSPHM 2026 — layered pluggable bearing RUL pipeline (CLI entry).

Quick examples:
  python main.py train                                   # fit/load train-side assets only
  python main.py test                                    # inference only
  python main.py run --posthoc offline_floor             # full pipeline with one posthoc
  python main.py train --base-source train               # train base weights from raw data
  python main.py test --weights-dir outputs/weights      # load fold weights from path
"""
from __future__ import annotations

import argparse
import importlib
import pkgutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from modules import registry, runner
import modules.presets as _presets_pkg


def _list_all() -> None:
    presets = sorted(m.name for m in pkgutil.iter_modules(_presets_pkg.__path__))
    print('Presets:\n  ' + '\n  '.join(presets))
    print('\nLayer 1 (base models):')
    for key, display, desc in registry.describe_components(registry.BASE_MODELS, registry.BASE_MODEL_INFO):
        print(f'  - {key:<22} {display} — {desc}')
    print('\nLayer 2 (features):')
    for key, display, desc in registry.describe_components(registry.FEATURES, registry.FEATURE_INFO):
        print(f'  - {key:<22} {display} — {desc}')
    print('\nLayer 3 (stackers):')
    for key, display, desc in registry.describe_components(registry.STACKERS, registry.STACKER_INFO):
        print(f'  - {key:<22} {display} — {desc}')
    print('  - None                   Skip residual correction')
    print('\nLayer 4 (posthocs):')
    for key, display, desc in registry.describe_components(registry.POSTHOCS, registry.POSTHOC_INFO):
        print(f'  - {key:<22} {display} — {desc}')


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--list', action='store_true', help='list presets + components')
    sub = p.add_subparsers(dest='command')

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument('--preset', default='default',
                        help='preset name(s), comma-separated. Default: default')
        sp.add_argument('--base-model', help='override Layer 1')
        sp.add_argument('--features', help='override Layer 2 (comma-separated)')
        sp.add_argument('--add-feature', help='append to Layer 2 list')
        sp.add_argument('--remove-feature', help='remove from Layer 2 list')
        sp.add_argument('--stacker', help='override Layer 3')
        sp.add_argument('--no-stacker', action='store_true', help='skip Layer 3')
        sp.add_argument('--posthoc', choices=sorted(registry.POSTHOCS), help='select exactly one Layer 4 posthoc')
        sp.add_argument('--weights-dir', help='base weight directory to load from or save into')
        sp.add_argument('--weights-layout', choices=['flat', 'experiment'], default='flat',
                        help='base weight directory layout when loading existing weights')
        sp.add_argument('--stacker-pkl', help='path to stacking_model.pkl')
        sp.add_argument('--skip-viz', action='store_true', help='skip plots')

    for name in ('run', 'train', 'test'):
        add_common(sub.add_parser(name))

    train_p = next(a for a in sub.choices.values() if a.prog.endswith(' train'))
    train_p.add_argument('--base-source', choices=['load', 'train'], default='load',
                         help='load existing base weights or train new ones from raw data')
    train_p.add_argument('--seed', type=int, default=46)
    train_p.add_argument('--batch-size', type=int, default=32)
    train_p.add_argument('--max-epochs', type=int, default=32)
    train_p.add_argument('--patience', type=int, default=10)
    train_p.add_argument('--learning-rate', type=float, default=4e-4)
    train_p.add_argument('--weight-decay', type=float, default=1e-3)
    train_p.add_argument('--loss', default='asymmetric_smooth_l1')
    train_p.add_argument('--over-pred-weight', type=float, default=3.0)
    train_p.add_argument('--device', default='auto')
    train_p.add_argument('--force-retrain', action='store_true')

    run_p = next(a for a in sub.choices.values() if a.prog.endswith(' run'))
    run_p.add_argument('--base-source', choices=['load', 'train'], default='load',
                       help='load existing base weights or train new ones from raw data')
    run_p.add_argument('--seed', type=int, default=46)
    run_p.add_argument('--batch-size', type=int, default=32)
    run_p.add_argument('--max-epochs', type=int, default=32)
    run_p.add_argument('--patience', type=int, default=10)
    run_p.add_argument('--learning-rate', type=float, default=4e-4)
    run_p.add_argument('--weight-decay', type=float, default=1e-3)
    run_p.add_argument('--loss', default='asymmetric_smooth_l1')
    run_p.add_argument('--over-pred-weight', type=float, default=3.0)
    run_p.add_argument('--device', default='auto')
    run_p.add_argument('--force-retrain', action='store_true')
    return p


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = _build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in {'run', 'train', 'test'} and not argv[0].startswith('-'):
        argv = ['run', *argv]
    if not argv:
        argv = ['run']
    return parser.parse_args(argv)


def _apply_overrides(cfg: dict, a: argparse.Namespace) -> dict:
    cfg = dict(cfg)
    if a.base_model:     cfg['base_model'] = a.base_model
    if a.features:       cfg['features']   = a.features.split(',')
    if a.add_feature:    cfg['features']   = list(cfg['features']) + [a.add_feature]
    if a.remove_feature: cfg['features']   = [f for f in cfg['features'] if f != a.remove_feature]
    if a.stacker:        cfg['stacker']    = a.stacker
    if a.no_stacker:     cfg['stacker']    = None
    if getattr(a, 'posthoc', None):        cfg['posthoc']    = a.posthoc
    if getattr(a, 'weights_dir', None):    cfg['weights_dir'] = a.weights_dir
    if getattr(a, 'weights_layout', None): cfg['weights_layout'] = a.weights_layout
    if getattr(a, 'stacker_pkl', None):    cfg['stacker_pkl'] = a.stacker_pkl
    if getattr(a, 'base_source', None):    cfg['base_source'] = a.base_source
    for key in ('seed', 'batch_size', 'max_epochs', 'patience', 'learning_rate',
                'weight_decay', 'loss', 'over_pred_weight', 'device', 'force_retrain'):
        if hasattr(a, key):
            cfg[key] = getattr(a, key)
    return cfg


def main() -> None:
    args = _parse_args()
    if args.list:
        _list_all()
        return
    for preset_name in args.preset.split(','):
        cfg = importlib.import_module(f'modules.presets.{preset_name}').CONFIG
        cfg = _apply_overrides(cfg, args)
        print(f'\n===== {preset_name} =====\n  CONFIG: {cfg}')
        if args.command == 'train':
            runner.run_train(cfg, skip_viz=args.skip_viz)
        elif args.command == 'test':
            runner.run_test(cfg, skip_viz=args.skip_viz)
        else:
            runner.run(cfg, skip_viz=args.skip_viz)


if __name__ == '__main__':
    main()
