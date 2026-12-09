"""Numpy core: training, quantization, differential mapping, adaptive selection."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

LEVELS = (64, 128, 256)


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


def map_differential(W, L, g_min, g_max):
    Wmax = np.abs(W).max()
    kp = np.round(np.maximum(W, 0) / Wmax * (L - 1))
    kn = np.round(np.maximum(-W, 0) / Wmax * (L - 1))
    Gp = g_min + (g_max - g_min) * kp / (L - 1)
    Gn = g_min + (g_max - g_min) * kn / (L - 1)
    return Gp, Gn, Wmax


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


def adaptive_select(conf, P, Te, Tm):
    tier = np.where(conf >= Te, 0, np.where(conf >= Tm, 1, 2))
    preds = np.stack([P[L].argmax(axis=1) for L in LEVELS])
    pred = preds[tier, np.arange(len(tier))]
    levels = np.array(LEVELS)[tier]
    return pred, levels, tier


def tune_thresholds(conf_va, P_va, y_va, easy_grid, med_grid):
    best = None
    for Te in easy_grid:
        for Tm in med_grid:
            if Tm >= Te:
                continue
            pred, lv, _ = adaptive_select(conf_va, P_va, Te, Tm)
            key = (np.mean(pred == y_va), -lv.mean())
            if best is None or key > best[0]:
                best = (key, Te, Tm)
    return best[1], best[2]


def run_experiment(cfg):
    X, y = load_dataset(cfg["dataset"])
    g_min, g_max = cfg["g_min"], cfg["g_max"]
    rows = []
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        X_tv, X_te, y_tv, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
        X_tr, X_va, y_tr, y_va = train_test_split(X_tv, y_tv, test_size=0.2, random_state=seed, stratify=y_tv)

        W, b = init_mlp(cfg["sizes"], rng)
        train(X_tr, y_tr, W, b, rng, cfg["epochs"], cfg["lr"], cfg["batch"])

        for sigma in cfg["noise_sigmas"]:
            P_va, P_te = {}, {}
            for L in LEVELS:
                eff = effective_weights(W, L, sigma, rng, g_min, g_max)
                P_va[L] = forward(X_va, eff, b)[0][-1]
                P_te[L] = forward(X_te, eff, b)[0][-1]

            Te, Tm = tune_thresholds(P_va[64].max(axis=1), P_va, y_va,
                                     cfg["easy_grid"], cfg["med_grid"])
            pred, lv, _ = adaptive_select(P_te[64].max(axis=1), P_te, Te, Tm)

            row = {"seed": seed, "sigma": sigma, "T_easy": Te, "T_med": Tm,
                   "adaptive_acc": float(np.mean(pred == y_te)),
                   "adaptive_avg_levels": float(lv.mean())}
            for L in LEVELS:
                row[f"fixed{L}_acc"] = float(np.mean(P_te[L].argmax(axis=1) == y_te))
            rows.append(row)
    return rows