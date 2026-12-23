import numpy as np
from rram_sim.core import quantize_sym, map_differential

G_MIN, G_MAX = 1e-5, 1e-3


def test_differential_mapping_equals_symmetric_quantization():
    rng = np.random.default_rng(0)
    W = rng.standard_normal((8, 5))
    for L in (64, 128, 256):
        Gp, Gn, Wmax = map_differential(W, L, G_MIN, G_MAX)
        eff = (Gp - Gn) * Wmax / (G_MAX - G_MIN)
        assert np.allclose(eff, quantize_sym(W, L), atol=1e-12)


def test_zero_weight_stays_zero():
    W = np.array([[0.0, 0.5], [-0.5, 1.0]])
    assert quantize_sym(W, 64)[0, 0] == 0.0

# ------------------------------------------------------------------ generalized levels
import pytest
from rram_sim.core import (adaptive_select, assign_tiers, get_levels, get_threshold_grids,
                           tune_thresholds, run_experiment, _decreasing_combos)


def test_mapping_equals_quantization_for_low_levels():
    rng = np.random.default_rng(1)
    W = rng.standard_normal((8, 5))
    for L in (2, 4, 8, 16, 32):
        Gp, Gn, Wmax = map_differential(W, L, G_MIN, G_MAX)
        eff = (Gp - Gn) * Wmax / (G_MAX - G_MIN)
        assert np.allclose(eff, quantize_sym(W, L), atol=1e-12)


def _legacy_select(conf, P, Te, Tm, levels=(64, 128, 256)):
    """The original three-tier rule, copied from the pre-refactor code."""
    tier = np.where(conf >= Te, 0, np.where(conf >= Tm, 1, 2))
    preds = np.stack([P[L].argmax(axis=1) for L in levels])
    return preds[tier, np.arange(len(tier))], np.array(levels)[tier], tier


def test_three_tier_rule_matches_legacy():
    rng = np.random.default_rng(2)
    P = {L: rng.dirichlet(np.ones(10), size=200) for L in (64, 128, 256)}
    conf = P[64].max(axis=1)
    for Te, Tm in [(0.9, 0.5), (0.8, 0.4), (0.99, 0.7)]:
        new = adaptive_select(conf, P, [Te, Tm], [64, 128, 256])
        old = _legacy_select(conf, P, Te, Tm)
        for a, b in zip(new, old):
            assert np.array_equal(a, b)


def test_tiers_with_more_levels():
    conf = np.array([0.99, 0.85, 0.65, 0.45, 0.10])
    assert list(assign_tiers(conf, [0.9, 0.8, 0.6, 0.4])) == [0, 1, 2, 3, 4]


def test_decreasing_combos_prune_non_decreasing():
    combos = list(_decreasing_combos([[0.9, 0.5], [0.9, 0.5]]))
    assert combos == [(0.9, 0.5)]


def test_level_and_grid_validation():
    assert get_levels({}) == [64, 128, 256]
    for bad in ([64], [128, 64], [64, 64, 128], [1, 4]):
        with pytest.raises(ValueError):
            get_levels({"levels": bad})
    with pytest.raises(ValueError):
        get_threshold_grids({"easy_grid": [0.9], "med_grid": [0.5]}, 4)
    assert get_threshold_grids({"threshold_grid": [0.9, 0.5]}, 4) == [[0.9, 0.5]] * 3


def test_default_config_reproduces_pre_refactor_results():
    """Reference values recorded from the code before the refactor (digits_quick, seed 0, sigma 0)."""
    cfg = {"dataset": "digits", "sizes": [64, 128, 64, 10], "seeds": [0], "epochs": 10,
           "lr": 0.1, "batch": 32, "g_min": 1e-5, "g_max": 1e-3, "noise_sigmas": [0.0],
           "easy_grid": [0.80, 0.90], "med_grid": [0.40, 0.60]}
    r = run_experiment(cfg)[0]
    assert (r["T_easy"], r["T_med"]) == (0.8, 0.4)
    assert r["adaptive_acc"] == 0.95
    assert r["fixed64_acc"] == pytest.approx(0.9472222222222222)
    assert r["adaptive_avg_levels"] == pytest.approx(72.71111111111111)


def test_experiment_with_low_levels_runs():
    cfg = {"dataset": "digits", "sizes": [64, 32, 10], "seeds": [0], "epochs": 3,
           "lr": 0.1, "batch": 32, "g_min": 1e-5, "g_max": 1e-3, "noise_sigmas": [0.0],
           "levels": [4, 8, 16, 64], "threshold_grid": [0.5, 0.7, 0.9]}
    r = run_experiment(cfg)[0]
    assert {"fixed4_acc", "fixed8_acc", "fixed16_acc", "fixed64_acc"} <= set(r)
    assert 4 <= r["adaptive_avg_levels"] <= 64
    assert sum(r[f"tier{k}_frac"] for k in range(4)) == pytest.approx(1.0)
