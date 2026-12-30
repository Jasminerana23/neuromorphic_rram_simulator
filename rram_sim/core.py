"""Numpy core: training, quantization, differential mapping, adaptive selection."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from . import energy as en

DEFAULT_LEVELS = (64, 128, 256)
LEVELS = DEFAULT_LEVELS  # kept for backward compatibility


def load_dataset(name):
    if name == "digits":
        X, y = load_digits(return_X_y=True)
        return X / 16.0, y
    raise ValueError(f"unknown dataset: {name}")


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def init_mlp(sizes, rng):
    W = [rng.standard_normal((sizes[i], sizes[i + 1])) * np.sqrt(2.0 / sizes[i])
         for i in range(len(sizes) - 1)]
    b = [np.zeros(sizes[i + 1]) for i in range(len(sizes) - 1)]
    return W, b


def forward(X, W, b):
    acts, zs = [X], []
    a = X
    for i in range(len(W)):
        z = a @ W[i] + b[i]
        zs.append(z)
        a = softmax(z) if i == len(W) - 1 else np.maximum(0, z)
        acts.append(a)
    return acts, zs


def train(X, y, W, b, rng, epochs, lr, batch):
    Y = np.eye(W[-1].shape[1])[y]
    L = len(W)
    for _ in range(epochs):
        idx = rng.permutation(len(X))
        for s in range(0, len(X), batch):
            bi = idx[s:s + batch]
            acts, zs = forward(X[bi], W, b)
            delta = (acts[-1] - Y[bi]) / len(bi)
            for i in reversed(range(L)):
                dW = acts[i].T @ delta
                db = delta.sum(axis=0)
                if i > 0:
                    delta = (delta @ W[i].T) * (zs[i - 1] > 0)
                W[i] -= lr * dW
                b[i] -= lr * db


def quantize_sym(W, L):
    Wmax = np.abs(W).max()
    return Wmax * np.round(W / Wmax * (L - 1)) / (L - 1)


def map_differential(W, L, g_min, g_max, wmax=None):
    Wmax = np.abs(W).max() if wmax is None else wmax
    kp = np.round(np.maximum(W, 0) / Wmax * (L - 1))
    kn = np.round(np.maximum(-W, 0) / Wmax * (L - 1))
    Gp = g_min + (g_max - g_min) * kp / (L - 1)
    Gn = g_min + (g_max - g_min) * kn / (L - 1)
    return Gp, Gn, Wmax


def mean_conductance(W, L, g_min, g_max):
    """Mean mapped conductance over all G+ and G- devices (noise-free mapping)."""
    vals = []
    for w in W:
        Gp, Gn, _ = map_differential(w, L, g_min, g_max)
        vals += [Gp.ravel(), Gn.ravel()]
    return float(np.concatenate(vals).mean())


def effective_weights(W, L, sigma, rng, g_min, g_max):
    """Map to differential conductances, add multiplicative read noise, map back."""
    eff = []
    for w in W:
        Gp, Gn, Wmax = map_differential(w, L, g_min, g_max)
        if sigma > 0:
            Gp = np.clip(Gp * (1 + sigma * rng.standard_normal(Gp.shape)), g_min, g_max)
            Gn = np.clip(Gn * (1 + sigma * rng.standard_normal(Gn.shape)), g_min, g_max)
        eff.append((Gp - Gn) * Wmax / (g_max - g_min))
    return eff


# ---------------------------------------------------------------- config helpers
def get_levels(cfg):
    """Ascending list of conductance levels; the first is the cheap first pass."""
    levels = [int(L) for L in cfg.get("levels", DEFAULT_LEVELS)]
    if len(levels) < 2 or levels != sorted(set(levels)) or levels[0] < 2:
        raise ValueError("levels must be >= 2 distinct integers >= 2 in ascending order")
    return levels


def get_threshold_grids(cfg, n_levels):
    """One candidate list per threshold (n_levels - 1 thresholds, strictly decreasing).

    Accepts "threshold_grids" (list of lists), "threshold_grid" (one list shared by
    all thresholds), or the legacy "easy_grid" + "med_grid" pair for 3 levels.
    """
    n_thr = n_levels - 1
    if "threshold_grids" in cfg:
        grids = cfg["threshold_grids"]
    elif "threshold_grid" in cfg:
        grids = [cfg["threshold_grid"]] * n_thr
    elif n_levels == 3 and "easy_grid" in cfg and "med_grid" in cfg:
        grids = [cfg["easy_grid"], cfg["med_grid"]]
    else:
        raise ValueError("config needs threshold_grids, threshold_grid, or easy_grid+med_grid")
    if len(grids) != n_thr:
        raise ValueError(f"{n_levels} levels need {n_thr} threshold grids, got {len(grids)}")
    return [list(g) for g in grids]


# ------------------------------------------------------------- adaptive selection
def assign_tiers(conf, thresholds):
    """Tier = number of thresholds the confidence falls below (thresholds decreasing)."""
    tier = np.zeros(len(conf), dtype=int)
    for T in thresholds:
        tier += (conf < T)
    return tier


def adaptive_select(conf, P, thresholds, levels, preds=None):
    if preds is None:
        preds = np.stack([P[L].argmax(axis=1) for L in levels])
    tier = assign_tiers(conf, thresholds)
    pred = preds[tier, np.arange(len(tier))]
    return pred, np.array(levels)[tier], tier


def _decreasing_combos(grids, prefix=()):
    if len(prefix) == len(grids):
        yield prefix
        return
    for t in grids[len(prefix)]:
        if prefix and t >= prefix[-1]:
            continue
        yield from _decreasing_combos(grids, prefix + (t,))


def tune_thresholds(conf_va, P_va, y_va, grids, levels):
    """Grid search on validation data: best accuracy, ties -> fewer average levels."""
    preds = np.stack([P_va[L].argmax(axis=1) for L in levels])
    best = None
    for thr in _decreasing_combos(grids):
        pred, lv, _ = adaptive_select(conf_va, P_va, thr, levels, preds)
        key = (np.mean(pred == y_va), -lv.mean())
        if best is None or key > best[0]:
            best = (key, thr)
    if best is None:
        raise ValueError("no strictly decreasing threshold combination in the grids")
    return list(best[1])


def run_experiment(cfg):
    if "adc_tier_bits" in cfg:  # adaptive ADC resolution on one array (see adc.py)
        from .adc import run_experiment_adc_tiers
        return run_experiment_adc_tiers(cfg)
    if "slice_levels" in cfg:  # bit-sliced precision switching (see slicing.py)
        from .slicing import run_experiment_sliced
        return run_experiment_sliced(cfg)
    X, y = load_dataset(cfg["dataset"])
    g_min, g_max = cfg["g_min"], cfg["g_max"]
    levels = get_levels(cfg)
    grids = get_threshold_grids(cfg, len(levels))
    eparams = en.get_energy_params(cfg)
    from . import adc as adcm
    adc = adcm.get_adc(cfg)  # None = ideal ADC, bits follow log2(levels) in the energy model
    n_cells, n_cols = en.network_counts(cfg["sizes"])
    rows = []
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        X_tv, X_te, y_tv, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
        X_tr, X_va, y_tr, y_va = train_test_split(X_tv, y_tv, test_size=0.2, random_state=seed, stratify=y_tv)

        W, b = init_mlp(cfg["sizes"], rng)
        train(X_tr, y_tr, W, b, rng, cfg["epochs"], cfg["lr"], cfg["batch"])

        e_by_level = [en.energy_fixed(L, mean_conductance(W, L, g_min, g_max), n_cells, n_cols, **eparams,
                                      adc_bits=None if adc is None else adc["bits"]) for L in levels]
        if adc is not None:
            R_adc = adcm.calibrate(X_tr, W, b, adc["clip_percentile"])

        for sigma in cfg["noise_sigmas"]:
            P_va, P_te = {}, {}
            for L in levels:
                eff = effective_weights(W, L, sigma, rng, g_min, g_max)
                if adc is None:
                    P_va[L] = forward(X_va, eff, b)[0][-1]
                    P_te[L] = forward(X_te, eff, b)[0][-1]
                else:
                    ws, rs = [[w] for w in eff], [[r] for r in R_adc]
                    P_va[L] = adcm.forward_adc(X_va, ws, b, rs, adc["bits"])
                    P_te[L] = adcm.forward_adc(X_te, ws, b, rs, adc["bits"])

            thr = tune_thresholds(P_va[levels[0]].max(axis=1), P_va, y_va, grids, levels)
            pred, lv, tier = adaptive_select(P_te[levels[0]].max(axis=1), P_te, thr, levels)
            fracs = [float(np.mean(tier == k)) for k in range(len(levels))]
            e_adapt = en.energy_adaptive(fracs, e_by_level)

            row = {"seed": seed, "sigma": sigma}
            for i, T in enumerate(thr, 1):
                row[f"T{i}"] = T
            if len(levels) == 3:  # legacy column names
                row["T_easy"], row["T_med"] = thr
            row["adaptive_acc"] = float(np.mean(pred == y_te))
            row["adaptive_avg_levels"] = float(lv.mean())
            for k, L in enumerate(levels):
                row[f"tier{k}_frac"] = fracs[k]
            for L in levels:
                row[f"fixed{L}_acc"] = float(np.mean(P_te[L].argmax(axis=1) == y_te))
            for L, e in zip(levels, e_by_level):
                row[f"energy_fixed{L}_J"] = e
            row["energy_adaptive_J"] = e_adapt
            row[f"energy_adaptive_vs_fixed{levels[0]}_pct"] = 100 * (e_adapt / e_by_level[0] - 1)
            rows.append(row)
    return rows
