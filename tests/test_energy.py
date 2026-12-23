import pytest
from rram_sim import energy as en


def test_counts_match_original_energy_script():
    assert en.network_counts([64, 128, 64, 10]) == (34048, 202)


def test_documented_energy_result_reproduced():
    """Original analysis: mean G 108.27/108.33/108.32 uS with MNIST tier fractions
    (9660/212/128 of 10000) gave adaptive = +3.4% vs fixed-64 at tau = 1 ms."""
    n_cells, n_cols = en.network_counts([64, 128, 64, 10])
    e = [en.energy_fixed(L, g, n_cells, n_cols, 0.1, 1e-3, 1e-14)
         for L, g in zip((64, 128, 256), (108.27e-6, 108.33e-6, 108.32e-6))]
    ea = en.energy_adaptive([0.966, 0.0212, 0.0128], e)
    assert (ea / e[0] - 1) * 100 == pytest.approx(3.4, abs=0.05)


def test_energy_parameters_validated():
    assert en.get_energy_params({})["t_read"] == 1e-3
    assert en.get_energy_params({"energy": {"t_read": 1e-8}})["t_read"] == 1e-8
    with pytest.raises(ValueError):
        en.get_energy_params({"energy": {"typo": 1}})
