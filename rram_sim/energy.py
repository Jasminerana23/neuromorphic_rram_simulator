"""Assumption-based energy model (relative comparison only, not measured).

Per-inference energy of one pass at L levels:
    E(L) = N_cells * G_mean(L) * V^2 * tau  +  N_cols * E_adc_unit * 2^bits(L)
where bits(L) = ceil(log2(L)). The adaptive policy always runs a pass at the
lowest level first, then re-runs escalated samples once at their selected level:
    E_adaptive = E(L_0) + sum_{k>=1} f_k * E(L_k)
"""
import math

DEFAULT_ENERGY = {"v_read": 0.1, "t_read": 1e-3, "e_adc_unit": 1e-14}


def get_energy_params(cfg):
    params = dict(DEFAULT_ENERGY)
    params.update(cfg.get("energy", {}))
    unknown = set(params) - set(DEFAULT_ENERGY)
    if unknown:
        raise ValueError(f"unknown energy parameters: {sorted(unknown)}")
    return params


def network_counts(sizes):
    """Devices read per inference (G+ and G-) and ADC conversions per inference."""
    n_cells = 2 * sum(a * b for a, b in zip(sizes[:-1], sizes[1:]))
    n_cols = sum(sizes[1:])
    return n_cells, n_cols


def energy_fixed(L, g_mean, n_cells, n_cols, v_read, t_read, e_adc_unit):
    bits = math.ceil(math.log2(L))
    return n_cells * g_mean * v_read ** 2 * t_read + n_cols * e_adc_unit * 2 ** bits


def energy_adaptive(tier_fracs, e_by_level):
    """tier_fracs[k] = fraction of samples whose final tier is k (tier 0 = no re-run)."""
    return e_by_level[0] + sum(f * e for f, e in zip(tier_fracs[1:], e_by_level[1:]))


def energy_adaptive_cascade(tier_fracs, e_slices):
    """Bit-sliced policy: every sample reads slice 0; a sample ending in tier k also
    reads slices 1..k once (partial sums are kept, nothing is re-read).
        E = E_0 + sum_{k>=1} f_k * (E_1 + ... + E_k)
    """
    total = e_slices[0]
    for k in range(1, len(e_slices)):
        total += tier_fracs[k] * sum(e_slices[1:k + 1])
    return total
