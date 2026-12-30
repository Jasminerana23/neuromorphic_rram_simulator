import numpy as np
import pytest
from rram_sim import adc as adcm
from rram_sim import energy as en
from rram_sim.core import forward, init_mlp, run_experiment


def test_adc_quantize_clips_is_symmetric_and_has_right_step():
    y = np.array([-10.0, -1.0, 0.0, 0.3, 1.0, 10.0])
    q = adcm.adc_quantize(y, R=1.0, bits=3)  # qmax = 3, step = 1/3
    assert q[0] == pytest.approx(-1.0) and q[-1] == pytest.approx(1.0)  # saturates
    assert q[2] == 0.0
    assert np.allclose(adcm.adc_quantize(-y, 1.0, 3), -q)
    assert np.allclose(q[3], 1 / 3)
    assert len(np.unique(adcm.adc_quantize(np.linspace(-2, 2, 1000), 1.0, 4))) == 2 ** 4 - 1


def test_forward_adc_matches_float_forward_at_very_high_resolution():
    rng = np.random.default_rng(0)
    W, b = init_mlp([64, 16, 10], rng)
    X = rng.random((20, 64))
    ref = forward(X, W, b)[0][-1]
    ranges = adcm.calibrate(X, W, b, 100.0)
    out = adcm.forward_adc(X, [[w] for w in W], b, [[r] for r in ranges], 24)
    assert np.allclose(out, ref, atol=1e-4)


def test_energy_adc_bits_override_decouples_adc_from_levels():
    kw = dict(g_mean=1e-4, n_cells=100, n_cols=10, v_read=0.1, t_read=1e-8, e_adc_unit=1e-12)
    low = en.energy_fixed(8, **kw)
    assert en.energy_fixed(8, **kw, adc_bits=3) == pytest.approx(low)  # default: log2(8) = 3
    assert en.energy_fixed(8, **kw, adc_bits=8) > low
    assert en.energy_fixed(256, **kw, adc_bits=3) == pytest.approx(low)


def test_layered_cascade_energy_rereads_later_layers():
    e = [[10.0, 2.0], [4.0, 1.0], [1.0, 0.5]]  # e[layer][slice]
    assert en.energy_adaptive_layered([1.0, 0.0], e) == pytest.approx(15.0)  # no escalation
    # all escalate: first pass 15 + layer 0 slice 1 (2) + layers 1,2 slices 0 and 1 (5 + 1.5)
    assert en.energy_adaptive_layered([0.0, 1.0], e) == pytest.approx(15 + 2 + 5 + 1.5)
    # always at least the idealized single-layer bound
    f = [0.7, 0.3]
    assert en.energy_adaptive_layered(f, e) >= en.energy_adaptive_cascade(f, [sum(l[j] for l in e) for j in range(2)])


def _cfg(**kw):
    c = {"dataset": "digits", "sizes": [64, 32, 10], "seeds": [0], "epochs": 5, "lr": 0.1, "batch": 32,
         "g_min": 1e-5, "g_max": 1e-3, "noise_sigmas": [0.0], "threshold_grid": [0.5, 0.7, 0.9]}
    c.update(kw)
    return c


def test_adc_resolution_limits_accuracy_in_single_array_experiment():
    ideal = run_experiment(_cfg(levels=[16, 64]))[0]["fixed16_acc"]
    b8 = run_experiment(_cfg(levels=[16, 64], adc={"bits": 8}))[0]["fixed16_acc"]
    b2 = run_experiment(_cfg(levels=[16, 64], adc={"bits": 2}))[0]["fixed16_acc"]
    assert abs(b8 - ideal) < 0.03
    assert b2 < ideal - 0.2


def test_sliced_experiment_with_adc_runs():
    r = run_experiment(_cfg(slice_levels=[8, 4], adc={"bits": 6}))[0]
    assert r["tier0_frac"] + r["tier1_frac"] == pytest.approx(1.0)
    assert r["energy_adaptive_J"] >= r["energy_slice0_J"]


def test_adaptive_adc_tiers_run_and_are_consistent():
    r = run_experiment(_cfg(array_levels=16, adc_tier_bits=[4, 6]))[0]
    assert r["tier0_frac"] + r["tier1_frac"] == pytest.approx(1.0)
    assert 4 <= r["adaptive_avg_bits"] <= 6
    # every sample is processed at 4 bits first, so adaptive can never cost less than fixed-4
    assert r["energy_adaptive_J"] >= r["energy_fixed4bit_J"]
    assert r["energy_adaptive_J"] <= r["energy_fixed4bit_J"] + r["energy_fixed6bit_J"]
    assert {"fixed4bit_acc", "fixed6bit_acc", "adaptive_acc"} <= set(r)


def test_adc_tier_bits_validated():
    with pytest.raises(ValueError):
        run_experiment(_cfg(array_levels=16, adc_tier_bits=[6, 4]))
