"""Residual bit-slicing: precision is raised by reading extra arrays, never by re-reading.

Slice 0 stores the weights quantized to L_0 levels (identical to a fixed L_0 array).
Slice k >= 1 stores the remaining quantization error of the slices before it, quantized
to L_k levels over the range that error can span, and is added digitally with a scale.
A sample that stops at tier k reads slices 0..k. Because escalation changes the activations
that feed layer 2 onwards, those layers are read again (see energy.energy_adaptive_layered). Tier k is equivalent in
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


def noisy_slice_weights(slices_per_layer, sigma, rng, g_min, g_max):
    """ws[layer][slice] = weight matrix stored in that slice array (read noise applied once)."""
    ws = []
    for layer in slices_per_layer:
        row = []
        for Gp, Gn, R in layer:
            if sigma > 0:
                Gp = np.clip(Gp * (1 + sigma * rng.standard_normal(Gp.shape)), g_min, g_max)
                Gn = np.clip(Gn * (1 + sigma * rng.standard_normal(Gn.shape)), g_min, g_max)
            row.append((Gp - Gn) * R / (g_max - g_min))
        ws.append(row)
    return ws


def effective_weights_tiers(slices_per_layer, sigma, rng, g_min, g_max):
    """eff[k][layer] = weights seen when slices 0..k are read (same noisy arrays for all tiers)."""
    ws = noisy_slice_weights(slices_per_layer, sigma, rng, g_min, g_max)
    n_tiers = len(slices_per_layer[0])
    return [[sum(row[: k + 1]) for row in ws] for k in range(n_tiers)]


def ideal_slice_weights(slices_per_layer, g_min, g_max):
    return [[(Gp - Gn) * R / (g_max - g_min) for Gp, Gn, R in layer] for layer in slices_per_layer]


def layer_slice_mean_g(layer, k):
    Gp, Gn, _ = layer[k]
    return float(np.concatenate([Gp.ravel(), Gn.ravel()]).mean())


def layer_g(layer, k):
    return layer_slice_mean_g(layer, k)


def slice_mean_conductance(slices_per_layer, k):
    vals = []
    for layer in slices_per_layer:
        Gp, Gn, _ = layer[k]
        vals += [Gp.ravel(), Gn.ravel()]
    return float(np.concatenate(vals).mean())


def run_experiment_sliced(cfg):
    from . import adc as adcm
    X, y = core.load_dataset(cfg["dataset"])
    g_min, g_max = cfg["g_min"], cfg["g_max"]
    sl = get_slice_levels(cfg)
    eq = equivalent_levels(sl)
    n_t = len(sl)
    grids = core.get_threshold_grids(cfg, n_t)
    ep = en.get_energy_params(cfg)
    adc = adcm.get_adc(cfg)
    bits_sl = None if adc is None else adc.get("slice_bits", [adc["bits"]] * n_t)
    lc = en.layer_counts(cfg["sizes"])
    n_cells, n_cols = en.network_counts(cfg["sizes"])
    rows = []
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        X_tv, X_te, y_tv, y_te = core.train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
        X_tr, X_va, y_tr, y_va = core.train_test_split(X_tv, y_tv, test_size=0.2, random_state=seed, stratify=y_tv)
        W, b = core.init_mlp(cfg["sizes"], rng)
        core.train(X_tr, y_tr, W, b, rng, cfg["epochs"], cfg["lr"], cfg["batch"])

        slices = [build_slices(w, sl, g_min, g_max) for w in W]
        # e[l][j]: energy of reading slice j of layer l once
        e = [[en.energy_fixed(sl[j], layer_g(slices[l], j), lc[l][0], lc[l][1], **ep,
                              adc_bits=None if adc is None else bits_sl[j])
              for j in range(n_t)] for l in range(len(W))]
        e_slice = [sum(e[l][j] for l in range(len(W))) for j in range(n_t)]
        single_bits = None if adc is None else adc["bits"]
        e_single = {L: en.energy_fixed(L, core.mean_conductance(W, L, g_min, g_max), n_cells, n_cols,
                                       **ep, adc_bits=single_bits) for L in eq}
        if adc is not None:
            pct = adc["clip_percentile"]
            R_single = adcm.calibrate(X_tr, W, b, pct)
            R_slice = adcm.calibrate_slices(X_tr, W, b, ideal_slice_weights(slices, g_min, g_max), pct)

        for sigma in cfg["noise_sigmas"]:
            ws = noisy_slice_weights(slices, sigma, rng, g_min, g_max)
            P_va, P_te = {}, {}
            for k in range(n_t):
                if adc is None:
                    eff = [sum(row[: k + 1]) for row in ws]
                    P_va[eq[k]] = core.forward(X_va, eff, b)[0][-1]
                    P_te[eq[k]] = core.forward(X_te, eff, b)[0][-1]
                else:
                    wk = [row[: k + 1] for row in ws]
                    rk = [r[: k + 1] for r in R_slice]
                    P_va[eq[k]] = adcm.forward_adc(X_va, wk, b, rk, bits_sl[: k + 1])
                    P_te[eq[k]] = adcm.forward_adc(X_te, wk, b, rk, bits_sl[: k + 1])
            single_acc = {}
            for L in eq:  # ordinary single arrays at the same equivalent resolution
                e_w = core.effective_weights(W, L, sigma, rng, g_min, g_max)
                if adc is None:
                    P = core.forward(X_te, e_w, b)[0][-1]
                else:
                    P = adcm.forward_adc(X_te, [[w] for w in e_w], b, [[r] for r in R_single], adc["bits"])
                single_acc[L] = float(np.mean(P.argmax(axis=1) == y_te))

            thr = core.tune_thresholds(P_va[eq[0]].max(axis=1), P_va, y_va, grids, eq)
            pred, lv, tier = core.adaptive_select(P_te[eq[0]].max(axis=1), P_te, thr, eq)
            fracs = [float(np.mean(tier == k)) for k in range(n_t)]
            e_adapt = en.energy_adaptive_layered(fracs, e)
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
