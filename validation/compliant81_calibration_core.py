"""Fixed-setting calibration math, not a deployment or promotion runner.

No dataset loading, fitting CLI, score evaluation, file output or parameter
search is provided here. Production callers must first verify the ten-case
upstream PASS, checkpoint and exact allowed calibration243 provenance. Cap
fitting must consume predictions from the frozen actual candidate runtime,
not assume that the NumPy reference is bit-identical to Torch/CUDA.
"""
from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HELPER_SHA256 = {
    'optimize_sps_bounds': '23ddd340c4af496a9a432bebaf5d475e12b2bd7827111d2ec5356c2a62a08fd6',
    'sweep_channel_lags': '95209deaa8edb6987d2760fef2a6b8a2a45b6f3ffa36117bd61a312b51b2db92',
    'sweep_temporal_postprocess': '0d0ce1318107bdcc1663b68bf2ebc598e7780364871c0a92f9595ec6cfcd67db',
    'sweep_probe_mean_calibration': '412d44d1a5788e5e156b833f2fef65e9d78f1a54f9c4fbfc4738fa507a44e05e',
    'sweep_probe_regression_features': '3c3d1f16f8a372636a8907e2feba15154e4eb95ce16dfe70a1749c8fc94a5045',
    'sweep_input_energy_interpolation': '95b32205dcc0bff24c07fe839a63235ff54ef843d76c2d1d6e654ade20c23e94',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frozen_helpers():
    """Reuse pinned pure fit functions; never invoke any sweep's main()."""
    root = Path(__file__).resolve().parents[1] / 'training'
    paths = {name: root / (name + '.py') for name in HELPER_SHA256}
    for name, path in paths.items():
        require(hashlib.sha256(path.read_bytes()).hexdigest() == HELPER_SHA256[name],
                'Frozen calibration helper hash mismatch: ' + name)
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).resolve() == path.resolve(),
                    'Unexpected already-imported helper: ' + name)
    sys.path.insert(0, str(root))
    try:
        modules = {name: importlib.import_module(name) for name in paths}
    finally:
        sys.path.pop(0)
    for name, module in modules.items():
        require(Path(module.__file__).resolve() == paths[name].resolve(), 'Wrong helper origin')
        require(hashlib.sha256(paths[name].read_bytes()).hexdigest() == HELPER_SHA256[name],
                'Calibration helper changed during import')
    return SimpleNamespace(
        align=modules['optimize_sps_bounds'].calibrate,
        lag=modules['sweep_channel_lags'].channel_lag,
        mask=modules['sweep_probe_mean_calibration'].mvpe_probe_mask,
        probe=modules['sweep_probe_regression_features'],
        energy=modules['sweep_input_energy_interpolation'],
    )


def fixed_settings():
    """Return a fresh record; inherited hyperparameters are not new evidence."""
    return {
        'feature_set': 'temporal8', 'sharing': 'per_x', 'ridge_ratio': 0.3,
        'point_parameters': [1.11, 1.056, 0.036, -0.060], 'channel_lag': [2, 0],
        'energy_prior': 0.1, 'energy_rho': 0.05,
        'lambda_clip': [0.0, 0.8], 'gain_clip': [0.5, 2.0],
        'cap_quantile': 0.9, 'channel_scales': [0.95, 1.025, 1.0],
        'inherited_center_beta': [0.475, 0.175, 0.0],
        'inherited_static_epsilon': 0.003,
        'inherited_asset_provenance_audit_required': True,
        'production_data_binding_required': True, 'submission_ready': False,
    }


def fields(*arrays):
    require(bool(arrays), 'No fields provided')
    for array in arrays:
        require(isinstance(array, np.ndarray) and array.dtype == np.dtype('float32'),
                'Fields must be float32 arrays')
        require(array.ndim == 5 and array.shape[0] > 0 and
                array.shape[1:] == (20, 32, 64, 3), 'Expected N,20,32,64,3 field')
        require(np.isfinite(array).all(), 'Nonfinite field')
        require(np.all(array[..., 2] == 0), 'Unmeasured pressure must be zero')
    require(all(a.shape == arrays[0].shape for a in arrays), 'Field shape mismatch')


def aligned_reference(model_input, raw_prediction):
    """Historical NumPy alignment; production GPU parity is a separate check."""
    fields(model_input, raw_prediction)
    helper = frozen_helpers()
    return helper.lag(helper.align(model_input, raw_prediction,
                      np.asarray(fixed_settings()['point_parameters'], dtype=np.float64)),
                      model_input, 2.0, 0.0)


def validate_probe(artifact):
    require(set(artifact) == {'feature_mean', 'feature_scale', 'coefficients',
                             'groups', 'ridge_ratio', 'feature_set'}, 'Unexpected probe fields')
    for key, shape in [('feature_mean', (2, 4, 8)), ('feature_scale', (2, 4, 8)),
                       ('coefficients', (2, 4, 9))]:
        value = artifact[key]
        require(isinstance(value, np.ndarray) and value.dtype == np.dtype('float64') and
                value.shape == shape and np.isfinite(value).all(), 'Invalid probe ' + key)
    require(np.all(artifact['feature_scale'] >= 1e-8), 'Invalid feature scale')
    groups = artifact['groups']
    require(groups.dtype == np.dtype('int64') and
            np.array_equal(groups, np.tile(np.arange(4), (2, 1))), 'Invalid group ordering')
    require(np.asarray(artifact['ridge_ratio']).shape == () and
            float(artifact['ridge_ratio']) == 0.3, 'Ridge ratio is frozen at 0.3')
    require(np.asarray(artifact['feature_set']).shape == () and
            str(artifact['feature_set']) == 'temporal8', 'Feature set is frozen')


def fit_probe(aligned, model_input, target):
    fields(aligned, model_input, target)
    helper = frozen_helpers()
    models = helper.probe.fit_models(aligned, model_input, target, helper.mask(32, 64),
               np.arange(len(target), dtype=np.int64), 'temporal8', 'per_x', 0.3)
    artifact = {key: np.asarray([[g[key] for g in ch] for ch in models], dtype=np.float64)
                for key in ('feature_mean', 'feature_scale', 'coefficients')}
    artifact.update(groups=np.asarray([[g['group'] for g in ch] for ch in models], dtype=np.int64),
                    ridge_ratio=np.asarray(0.3, dtype=np.float64), feature_set=np.asarray('temporal8'))
    validate_probe(artifact)
    return artifact


def probe_offsets(aligned, model_input, artifact):
    """Compute before energy scaling, add after it, matching v18 inference."""
    fields(aligned, model_input)
    validate_probe(artifact)
    helper = frozen_helpers()
    mask = helper.mask(32, 64)
    groups = helper.probe.group_ids(mask, 'per_x')
    offsets = np.empty((len(aligned), int(mask.sum()), 2), dtype=np.float32)
    for channel in range(2):
        features = helper.probe.build_features(aligned, model_input, mask, channel, 'temporal8')
        for group in range(4):
            selected = groups == group
            z = ((features[:, selected] - artifact['feature_mean'][channel, group]) /
                 artifact['feature_scale'][channel, group])
            coefficients = artifact['coefficients'][channel, group]
            offsets[:, selected, channel] = coefficients[0] + np.sum(z * coefficients[1:], axis=-1)
    require(np.isfinite(offsets).all(), 'Nonfinite probe correction')
    return mask, offsets


def add_probe(prediction, mask, offsets):
    fields(prediction)
    require(mask.shape == (32, 64) and mask.dtype == bool, 'Invalid probe mask')
    require(offsets.shape == (len(prediction), int(mask.sum()), 2) and
            offsets.dtype == np.dtype('float32') and np.isfinite(offsets).all(), 'Invalid offsets')
    result = prediction.copy()
    result[:, :, mask, :2] += offsets[:, None]
    return result


def validate_energy(artifact):
    require(set(artifact) == {'lambda_x', 'prior', 'rho', 'lambda_clip', 'gain_clip'},
            'Unexpected energy fields')
    coefficient = artifact['lambda_x']
    require(coefficient.shape == (64,) and coefficient.dtype == np.dtype('float32') and
            np.isfinite(coefficient).all() and np.all(coefficient >= 0) and
            np.all(coefficient <= np.float32(0.8)), 'Invalid energy coefficient')
    for key, value in [('prior', 0.1), ('rho', 0.05),
                       ('lambda_clip', [0, 0.8]), ('gain_clip', [0.5, 2])]:
        require(np.array_equal(artifact[key], np.asarray(value, dtype=np.float32)),
                'Energy setting is frozen: ' + key)


def fit_energy(probe_adjusted, model_input, target):
    """Preserve historical fit order, including its float64 variance reduction."""
    fields(probe_adjusted, model_input, target)
    energy = frozen_helpers().energy
    coefficients = energy.fit_lambda_x(energy.local_energy(model_input),
        energy.local_energy(probe_adjusted), energy.local_energy(target),
        np.arange(len(target), dtype=np.int64), 0.1, 0.05, 0.0, 0.8)
    artifact = {'lambda_x': np.asarray(coefficients, dtype=np.float32),
                'prior': np.asarray(0.1, dtype=np.float32), 'rho': np.asarray(0.05, dtype=np.float32),
                'lambda_clip': np.asarray([0, 0.8], dtype=np.float32),
                'gain_clip': np.asarray([0.5, 2], dtype=np.float32)}
    validate_energy(artifact)
    return artifact


def point_reference(aligned, model_input, probe, energy_artifact):
    """NumPy reference only. Does not certify actual Torch runtime predictions."""
    fields(aligned, model_input)
    validate_energy(energy_artifact)
    mask, offsets = probe_offsets(aligned, model_input, probe)
    energy = frozen_helpers().energy
    result, _ = energy.apply_lambda_x(aligned, energy.local_energy(model_input),
        energy.local_energy(aligned), energy_artifact['lambda_x'], 0.5, 2.0)
    result = add_probe(result, mask, offsets)
    sampled = model_input[:, [0, 10, -1], ..., :2]
    static = np.max(np.abs(sampled), axis=(1, 4)) <= float(np.float32(0.003))
    batch, y, x = np.nonzero(static)
    result[batch, :, y, x, :2] = model_input[batch, -1, y, x, :2][:, None]
    fields(result)
    return result


def interval_constants():
    scales = np.asarray([0.95, 1.025, 1], dtype=np.float32)
    return {name: np.asarray(values, dtype=np.float32) * scales for name, values in (
        ('fused_interval_base', [0.00365, 0.00330, 0]),
        ('fused_forecast_delta_slope', [0.55, 0.23, 0]),
        ('fused_temporal_std_slope', [0.58, 0.37, 0]))}


def uncapped_half_width(model_input, point_prediction):
    fields(model_input, point_prediction)
    constants = interval_constants()
    half = np.abs(model_input[:, -1:] - point_prediction)
    half *= constants['fused_forecast_delta_slope']
    half += constants['fused_interval_base']
    temporal_std = np.std(point_prediction, axis=1, keepdims=True)
    temporal_std *= constants['fused_temporal_std_slope']
    half += temporal_std
    require(np.isfinite(half).all() and np.all(half >= 0), 'Invalid half width')
    return half


def fit_cap(model_input, actual_frozen_point):
    """Fixed q=.9 per-channel cap; no target, score, search, or selection."""
    half = uncapped_half_width(model_input, actual_frozen_point)
    caps = np.asarray([np.quantile(half[..., channel], 0.9, method='linear')
                       for channel in range(2)] + [0], dtype=np.float32)
    require(np.isfinite(caps).all() and np.all(caps[:2] > 0), 'Invalid fitted cap')
    artifact = dict(interval_constants(), enabled=np.asarray(True),
        selected_quantile=np.asarray(0.9, dtype=np.float32), channel_caps=caps,
        point_prediction_unchanged=np.asarray(True),
        channel_scales=np.asarray([0.95, 1.025, 1], dtype=np.float32),
        direct_post_cap_equivalent=np.asarray(True), fused_before_cap=np.asarray(True))
    validate_cap(artifact)
    return artifact


def validate_cap(artifact):
    expected = dict(interval_constants(), enabled=np.asarray(True),
        selected_quantile=np.asarray(0.9, dtype=np.float32),
        point_prediction_unchanged=np.asarray(True),
        channel_scales=np.asarray([0.95, 1.025, 1], dtype=np.float32),
        direct_post_cap_equivalent=np.asarray(True), fused_before_cap=np.asarray(True))
    require(set(artifact) == set(expected) | {'channel_caps'}, 'Unexpected cap fields')
    for key, value in expected.items():
        require(isinstance(artifact[key], np.ndarray) and artifact[key].dtype == value.dtype and
                np.array_equal(artifact[key], value), 'Cap setting is frozen: ' + key)
    caps = artifact['channel_caps']
    require(caps.shape == (3,) and caps.dtype == np.dtype('float32') and
            np.isfinite(caps).all() and np.all(caps[:2] > 0) and caps[2] == 0, 'Invalid cap')


def intervals_reference(model_input, point_prediction, cap):
    validate_cap(cap)
    half = uncapped_half_width(model_input, point_prediction)
    caps = cap['channel_caps']
    require(caps.shape == (3,) and caps.dtype == np.dtype('float32') and
            np.isfinite(caps).all() and np.all(caps[:2] > 0) and caps[2] == 0, 'Invalid cap')
    half = np.minimum(half, caps)
    shift = (model_input[:, -1:] - point_prediction) * np.asarray([0.475, 0.175, 0], dtype=np.float32)
    lower = point_prediction - half
    lower += shift
    upper = lower + half
    upper += half
    return {'prediction': point_prediction.copy(), 'lower': lower, 'upper': upper}
