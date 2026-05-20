"""String-ID → module path registries for all 4 layers.

Imports are resolved lazily so optional/experimental dependencies do not break
basic CLI entry, listing, or unit tests.
"""
from __future__ import annotations

import importlib

BASE_MODELS = {
    'conv1transformer': 'modules.models.conv1transformer',
    'iso281_l10': 'modules.models.iso281_l10',
}

FEATURES = {
    'csc_primary': 'modules.features.cyclostationary.primary_cyclostationary_features',
    'csc_aux': 'modules.features.cyclostationary.auxiliary_cyclostationary_features',
    'life_stage': 'modules.features.temporal.life_stage',
    'top4_harmonic': 'modules.features.harmonic.top4_harmonic_bands',
    'envelope_spectrum': 'modules.features.envelope.envelope_spectrum',
    'squared_envelope_spectrum': 'modules.features.envelope.squared_envelope_spectrum',
    'wavelet_cepstrum': 'modules.features.wavelet.wavelet_cepstrum',
}

STACKERS = {
    'huber': 'modules.stacking.regressors.huber',
    'ridge': 'modules.stacking.regressors.ridge',
    'elastic_net': 'modules.stacking.regressors.elastic_net',
    'gradient_boosting': 'modules.stacking.regressors.gradient_boosting',
}

POSTHOCS = {
    'online_floor': 'modules.posthoc.online_floor',
    'offline_floor': 'modules.posthoc.offline_floor',
    'online_mean_floor': 'modules.posthoc.online_mean_floor',
    'online_trimmed_floor': 'modules.posthoc.online_trimmed_floor',
    'r0_prior_blend_floor': 'modules.posthoc.r0_prior_blend_floor',
}

BASE_MODEL_INFO = {
    'conv1transformer': ('Conv1Transformer', 'learned 1D conv + transformer base predictor'),
    'iso281_l10': ('ISO281 L10', 'physics-informed baseline using ISO281-style trajectory'),
}

FEATURE_INFO = {
    'csc_primary': ('Primary CSC', 'main cyclostationary block: CMS + SK + kurtogram on selected channels'),
    'csc_aux': ('Auxiliary CSC', 'lighter auxiliary CSC block at an alternate window/channel'),
    'life_stage': ('Life-stage', 'elapsed-life progression features per file'),
    'top4_harmonic': ('Top-4 harmonic bands', 'harmonic energy features around dominant orders'),
    'envelope_spectrum': ('Envelope spectrum', 'Hilbert-envelope spectral summary features'),
    'squared_envelope_spectrum': ('Squared envelope spectrum', 'bearing-fault SES band energy features'),
    'wavelet_cepstrum': ('Wavelet cepstrum', 'wavelet subband + cepstral peak features'),
}

STACKER_INFO = {
    'huber': ('Huber regressor', 'robust linear residual correction'),
    'ridge': ('Ridge regressor', 'L2-regularized linear residual correction'),
    'elastic_net': ('Elastic Net', 'sparse + shrinkage residual correction'),
    'gradient_boosting': ('Gradient boosting', 'non-linear residual correction'),
}

POSTHOC_INFO = {
    'online_floor': ('Online floor', 'causal running floor for submission-time use'),
    'offline_floor': ('Offline floor', 'non-causal full-trajectory comparison floor'),
    'online_mean_floor': ('Online mean floor', 'causal mean-based floor'),
    'online_trimmed_floor': ('Online trimmed floor', 'causal trimmed-mean floor'),
    'r0_prior_blend_floor': ('R0 prior blend floor', 'blend train-life prior with online floor estimate'),
}


def _resolve(mapping: dict[str, str], key: str):
    try:
        module_path = mapping[key]
    except KeyError as exc:
        raise KeyError(f'Unknown component id: {key}') from exc
    return importlib.import_module(module_path)


def load_base_model(key: str):
    return _resolve(BASE_MODELS, key)


def load_feature(key: str):
    return _resolve(FEATURES, key)


def load_stacker(key: str):
    return _resolve(STACKERS, key)


def load_posthoc(key: str):
    return _resolve(POSTHOCS, key)


def describe_components(mapping: dict[str, str], info_mapping: dict[str, tuple[str, str]]) -> list[tuple[str, str, str]]:
    """Return sorted (id, display_name, description) rows for user-facing help."""
    rows = []
    for key in sorted(mapping):
        display, description = info_mapping.get(key, (key, ''))
        rows.append((key, display, description))
    return rows
