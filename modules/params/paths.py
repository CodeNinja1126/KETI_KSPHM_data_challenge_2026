"""Filesystem path discovery.

Submission rule: paths should resolve to `/data` if it exists, else fall back to
a repo-relative `data/` directory.
"""
from pathlib import Path

_THIS = Path(__file__).resolve()
_REPO_ROOT = _THIS.parent.parent.parent          # modules/params/paths.py → repo root

_CANDIDATES = [
    Path('/data'),
    _REPO_ROOT / 'data',
]
DATA_ROOT = next((c for c in _CANDIDATES if (c / 'Train').exists() and (c / 'Test').exists()), None)
if DATA_ROOT is None:
    raise RuntimeError(
        f'Cannot find data root. Looked in: {", ".join(str(c) for c in _CANDIDATES)}'
    )

DATA_TRAIN = DATA_ROOT / 'Train'
DATA_TEST = DATA_ROOT / 'Test'

WEIGHTS_DIR = _REPO_ROOT / 'outputs' / 'weights'
RESULTS_DIR = _REPO_ROOT / 'outputs' / 'results'
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
