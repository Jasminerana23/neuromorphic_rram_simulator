import numpy as np
import pytest
from rram_sim import energy as en
from rram_sim import slicing as sl
from rram_sim.core import quantize_sym, run_experiment

G_MIN, G_MAX = 1e-5, 1e-3


def test_equivalent_levels():
    assert sl.equivalent_levels([4, 4]) == [4, 19]
    assert sl.equivalent_levels([8, 4]) == [8, 43]
    assert sl.equivalent_levels([4, 4, 4]) == [4, 19, 109]


def test_tier0_is_a_plain_fixed_array_and_each_tier_halves_the_error_bound():
    rng = np.random.default_rng(0)
    W = rng.standard_normal((30, 20))
    layer = sl.build_slices(W, [8, 4, 4], G_MIN, G_MAX)
    eff = sl.effective_weights_tiers([layer], 0.0, rng, G_MIN, G_MAX)
    assert np.allclose(eff[0][0], quantize_sym(W, 8), atol=1e-12)
    Wmax = np.abs(W).max()
    for k, L_eq in enumerate(sl.equivalent_levels([8, 4, 4])):
        half_step = Wmax / (L_eq - 1) / 2
        assert np.abs(W - eff[k][0]).max() <= half_step + 1e-12


def test_cascade_energy_never_rereads_slice_zero():
    e = [10.0, 3.0, 1.0]
    # everyone reads slice 0; tier-1 samples add slice 1; tier-2 samples add slices 1 and 2
    assert en.energy_adaptive_cascade([0.7, 0.2, 0.1], e) == pytest.approx(10 + 0.2 * 3 + 0.1 * (3 + 1))
    assert en.energy_adaptive_cascade([1.0, 0.0, 0.0], e) == pytest.approx(10.0)


def test_sliced_experiment_runs_and_is_consistent():
    cfg = {"dataset": "digits", "sizes": [64, 32, 10], "seeds": [0], "epochs": 3,
           "lr": 0.1, "batch": 32, "g_min": G_MIN, "g_max": G_MAX, "noise_sigmas": [0.0, 0.05],
           "slice_levels": [8, 4], "threshold_grid": [0.5, 0.7, 0.9]}
    for r in run_experiment(cfg):
        assert r["tier0_frac"] + r["tier1_frac"] == pytest.approx(1.0)
        assert r["energy_slice0_J"] <= r["energy_adaptive_J"] <= r["energy_slice_full_J"]
        assert {"slice_tier0_acc", "slice_tier1_acc", "single8_acc", "single43_acc"} <= set(r)
