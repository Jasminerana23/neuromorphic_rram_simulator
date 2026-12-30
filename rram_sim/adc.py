"""ADC model: output resolution is independent of the number of weight levels.

Each array's analog column output  y = a @ w  is digitized by an ADC with `bits` bits
over a symmetric range [-R, +R]. R is calibrated per layer (and per slice) as a
percentile of |y| on the training set, so rare large outputs saturate. Bias,
activation and the digital sum of slice outputs happen after conversion.
"""
import numpy as np

from .core import softmax


def get_adc(cfg):
    a = cfg.get("adc")
    if not a:
        return None
    out = {"bits": int(a["bits"]), "clip_percentile": float(a.get("clip_percentile", 99.9))}
    if out["bits"] < 2:
        raise ValueError("adc.bits must be >= 2")
    if "slice_bits" in a:
        out["slice_bits"] = [int(x) for x in a["slice_bits"]]
    return out


def adc_quantize(y, R, bits):
    qmax = 2 ** (bits - 1) - 1
    step = R / qmax
    return np.clip(np.round(y / step), -qmax, qmax) * step


def _float_activations(X, W, b):
    """Inputs to every layer in the float (unquantized) network."""
    acts, a = [], X
    for i in range(len(W)):
        acts.append(a)
        z = a @ W[i] + b[i]
        a = softmax(z) if i == len(W) - 1 else np.maximum(0, z)
    return acts


def calibrate(X, W, b, pct):
    """One range per layer from the float network on (training) data."""
    return [float(np.percentile(np.abs(a @ w), pct)) for a, w in zip(_float_activations(X, W, b), W)]


def calibrate_slices(X, W, b, ideal_slice_weights, pct):
    """ranges[layer][slice] from the ideal slice weights, on float-network inputs."""
    acts = _float_activations(X, W, b)
    return [[float(np.percentile(np.abs(a @ w), pct)) for w in layer]
            for a, layer in zip(acts, ideal_slice_weights)]


def forward_adc(X, ws, b, ranges, bits):
    """ws[layer] = list of slice weight matrices; ranges[layer] = matching list of ranges;
    bits = int or one int per slice. Returns class probabilities."""
    a = X
    for l in range(len(ws)):
        y = 0.0
        for j, (w, R) in enumerate(zip(ws[l], ranges[l])):
            bj = bits[j] if isinstance(bits, (list, tuple)) else bits
            y = y + adc_quantize(a @ w, R, bj)
        z = y + b[l]
        a = softmax(z) if l == len(ws) - 1 else np.maximum(0, z)
    return a


def run_experiment_adc_tiers(cfg):
    """Adaptive ADC resolution on ONE array (`array_levels`): tier k converts at adc_tier_bits[k].

    Every sample is processed at the lowest bits first. Low-confidence samples are processed
    again, through the whole network, at their tier's bits (escalation changes the hidden
    activations, so held analog values from the first pass cannot be refined). Energy:
        E = E(b_0) + sum_{k>=1} f_k * E(b_k)       (full network pass each time)
    """
    from . import core
    from . import energy as en
    X, y = core.load_dataset(cfg["dataset"])
    g_min, g_max = cfg["g_min"], cfg["g_max"]
    L = int(cfg["array_levels"])
    tb = [int(v) for v in cfg["adc_tier_bits"]]
    if len(tb) < 2 or tb != sorted(set(tb)) or tb[0] < 2:
        raise ValueError("adc_tier_bits must be >= 2 distinct ascending integers >= 2")
    grids = core.get_threshold_grids(cfg, len(tb))
    ep = en.get_energy_params(cfg)
    pct = float(cfg.get("adc_clip_percentile", 99.9))
    n_cells, n_cols = en.network_counts(cfg["sizes"])
    rows = []
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        X_tv, X_te, y_tv, y_te = core.train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
        X_tr, X_va, y_tr, y_va = core.train_test_split(X_tv, y_tv, test_size=0.2, random_state=seed, stratify=y_tv)
        W, bias = core.init_mlp(cfg["sizes"], rng)
        core.train(X_tr, y_tr, W, bias, rng, cfg["epochs"], cfg["lr"], cfg["batch"])
        g = core.mean_conductance(W, L, g_min, g_max)
        e_bits = [en.energy_fixed(L, g, n_cells, n_cols, **ep, adc_bits=k) for k in tb]
        R = calibrate(X_tr, W, bias, pct)
        for sigma in cfg["noise_sigmas"]:
            eff = core.effective_weights(W, L, sigma, rng, g_min, g_max)  # same noisy array for all tiers
            ws, rs = [[w] for w in eff], [[r] for r in R]
            P_va = {k: forward_adc(X_va, ws, bias, rs, k) for k in tb}
            P_te = {k: forward_adc(X_te, ws, bias, rs, k) for k in tb}
            thr = core.tune_thresholds(P_va[tb[0]].max(axis=1), P_va, y_va, grids, tb)
            pred, bits_used, tier = core.adaptive_select(P_te[tb[0]].max(axis=1), P_te, thr, tb)
            fracs = [float(np.mean(tier == k)) for k in range(len(tb))]
            e_adapt = en.energy_adaptive(fracs, e_bits)
            row = {"seed": seed, "sigma": sigma}
            for i, T in enumerate(thr, 1):
                row[f"T{i}"] = T
            row["adaptive_acc"] = float(np.mean(pred == y_te))
            row["adaptive_avg_bits"] = float(bits_used.mean())
            for k in range(len(tb)):
                row[f"tier{k}_frac"] = fracs[k]
            for k in tb:
                row[f"fixed{k}bit_acc"] = float(np.mean(P_te[k].argmax(axis=1) == y_te))
            for k, e in zip(tb, e_bits):
                row[f"energy_fixed{k}bit_J"] = e
            row["energy_adaptive_J"] = e_adapt
            for k, e in zip(tb, e_bits):
                row[f"energy_adaptive_vs_fixed{k}bit_pct"] = 100 * (e_adapt / e - 1)
            rows.append(row)
    return rows
