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
