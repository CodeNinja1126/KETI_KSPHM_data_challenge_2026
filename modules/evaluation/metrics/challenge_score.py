"""Wraps src.linear_posthoc.challenge_score (asymmetric exponential metric).

Single source of truth — never re-implement here.
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(_REPO))

from src.linear_posthoc import challenge_score   # noqa: E402,F401  (re-export)

__all__ = ['challenge_score']
