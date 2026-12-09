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