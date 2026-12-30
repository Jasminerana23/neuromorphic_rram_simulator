"""Residual bit-slicing: precision is raised by reading extra arrays, never by re-reading.

Slice 0 stores the weights quantized to L_0 levels (identical to a fixed L_0 array).
Slice k >= 1 stores the remaining quantization error of the slices before it, quantized
to L_k levels over the range that error can span, and is added digitally with a scale.
A sample that stops at tier k reads slices 0..k once. Tier k is equivalent in
resolution to a single array with L_eq(k) levels:  L_eq(k) - 1 = (L_eq(k-1) - 1) * 2 * (L_k - 1).
"""
import numpy as np

from . import core
from . import energy as en


def get_slice_levels(cfg):
    sl = [int(L) for L in cfg["slice_levels"]]
    if len(sl) < 2 or min(sl) < 2:
        raise ValueError("slice_levels needs at least two integers >= 2")
    return sl


def equivalent_levels(slice_levels):
    eq = [slice_levels[0]]
    for L in slice_levels[1:]:
        eq.append((eq[-1] - 1) * 2 * (L - 1) + 1)
    return eq


def build_slices(W, slice_levels, g_min, g_max):
    """Ideal programming of one weight matrix: list of (G_plus, G_minus, range) per slice."""
    out, resid, R = [], W.copy(), float(np.abs(W).max())
    for L in slice_levels:
        Gp, Gn, _ = core.map_differential(resid, L, g_min, g_max, wmax=R)
        out.append((Gp, Gn, R))
        resid = resid - (Gp - Gn) * R / (g_max - g_min)
        R = R / (2 * (L - 1))  # the residual cannot exceed half a quantization step
    return out


def effective_weights_tiers(slices_per_layer, sigma, rng, g_min, g_max):
    """eff[k][layer] = weights seen when slices 0..k are read (same noisy arrays for all tiers)."""
    n_tiers = len(slices_per_layer[0])
    eff = [[] for _ in range(n_tiers)]
    for layer in slices_per_layer:
        acc = 0.0
        for k, (Gp, Gn, R) in enumerate(layer):
            if sigma > 0:
                Gp = np.clip(Gp * (1 + sigma * rng.standard_normal(Gp.shape)), g_min, g_max)
                Gn = np.clip(Gn * (1 + sigma * rng.standard_normal(Gn.shape)), g_min, g_max)
            acc = acc + (Gp - Gn) * R / (g_max - g_min)
            eff[k].append(acc)
    return eff


def slice_mean_conductance(slices_per_layer, k):
    vals = []
    for layer in slices_per_layer:
        Gp, Gn, _ = layer[k]
        vals += [Gp.ravel(), Gn.ravel()]
    return float(np.concatenate(vals).mean())


def run_experiment_sliced(cfg):
    from sklearn.model_selection import train_test_split
    X, y = core.load_dataset(cfg["dataset"])
    g_min, g_max = cfg["g_min"], cfg["g_max"]
    sl = get_slice_levels(cfg)
    eq = equivalent_levels(sl)
    n_t = len(sl)
    grids = core.get_threshold_grids(cfg, n_t)
    ep = en.get_energy_params(cfg)
    n_cells, n_cols = en.network_counts(cfg["sizes"])
    rows = []
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        X_tv, X_te, y_tv, y_te = core.train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
        X_tr, X_va, y_tr, y_va = core.train_test_split(X_tv, y_tv, test_size=0.2, random_state=seed, stratify=y_tv)
        W, b = core.init_mlp(cfg["sizes"], rng)
        core.train(X_tr, y_tr, W, b, rng, cfg["epochs"], cfg["lr"], cfg["batch"])

        slices = [build_slices(w, sl, g_min, g_max) for w in W]
        e_slice = [en.energy_fixed(sl[k], slice_mean_conductance(slices, k), n_cells, n_cols, **ep)
                   for k in range(n_t)]
        e_single = {L: en.energy_fixed(L, core.mean_conductance(W, L, g_min, g_max),
                                       n_cells, n_cols, **ep) for L in eq}

        for sigma in cfg["noise_sigmas"]:
            eff = effective_weights_tiers(slices, sigma, rng, g_min, g_max)
            P_va = {eq[k]: core.forward(X_va, eff[k], b)[0][-1] for k in range(n_t)}
            P_te = {eq[k]: core.forward(X_te, eff[k], b)[0][-1] for k in range(n_t)}
            single_acc = {}
            for L in eq:  # ordinary single arrays at the same equivalent resolution
                e_w = core.effective_weights(W, L, sigma, rng, g_min, g_max)
                single_acc[L] = float(np.mean(core.forward(X_te, e_w, b)[0][-1].argmax(axis=1) == y_te))

            thr = core.tune_thresholds(P_va[eq[0]].max(axis=1), P_va, y_va, grids, eq)
            pred, lv, tier = core.adaptive_select(P_te[eq[0]].max(axis=1), P_te, thr, eq)
            fracs = [float(np.mean(tier == k)) for k in range(n_t)]
            e_adapt = en.energy_adaptive_cascade(fracs, e_slice)
            e_full = sum(e_slice)

            row = {"seed": seed, "sigma": sigma}
            for i, T in enumerate(thr, 1):
                row[f"T{i}"] = T
            row["adaptive_acc"] = float(np.mean(pred == y_te))
            row["adaptive_avg_levels"] = float(lv.mean())
            for k in range(n_t):
                row[f"tier{k}_frac"] = fracs[k]
            for k in range(n_t):
                row[f"slice_tier{k}_acc"] = float(np.mean(P_te[eq[k]].argmax(axis=1) == y_te))
            for L in eq:
                row[f"single{L}_acc"] = single_acc[L]
            for k in range(n_t):
                row[f"energy_slice{k}_J"] = e_slice[k]
            for L in eq:
                row[f"energy_single{L}_J"] = e_single[L]
            row["energy_slice_full_J"] = e_full
            row["energy_adaptive_J"] = e_adapt
            row["energy_adaptive_vs_tier0_pct"] = 100 * (e_adapt / e_slice[0] - 1)
            row["energy_adaptive_vs_slice_full_pct"] = 100 * (e_adapt / e_full - 1)
            row[f"energy_adaptive_vs_single{eq[-1]}_pct"] = 100 * (e_adapt / e_single[eq[-1]] - 1)
            rows.append(row)
    return rows
