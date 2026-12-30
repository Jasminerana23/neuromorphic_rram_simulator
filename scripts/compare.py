"""Paired comparison: adaptive ADC bits vs fixed-bit ADC arrays, in three energy regimes.

Run from the repository root:
    python scripts/compare.py                 # 10 seeds, tiers 4 -> 6 bits
    python scripts/compare.py --seeds 3       # quick check
    python scripts/compare.py --tiers 4,8     # other tier bits

For every seed the adaptive design and each fixed design share the same trained network,
so the accuracy difference is paired (mean +/- standard error over seeds). Energy
difference is the mean per-seed relative difference. Energy values come from an assumed
model (ADC energy ~ 2^bits), not measurements.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rram_sim.core import run_experiment  # noqa: E402

REGIMES = {
    "A cell reads dominate (tau 1 ms, ADC unit 1e-14 J)": (1e-3, 1e-14),
    "B cell reads dominate (tau 10 ns, ADC unit 1e-14 J)": (1e-8, 1e-14),
    "C ADC dominates (tau 10 ns, ADC unit 1e-12 J)": (1e-8, 1e-12),
}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(here, "..", "configs", "digits_adc_tiers.json"))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--tiers", default="4,6", help="adaptive ADC tier bits, comma separated")
    ap.add_argument("--out", default="compare_results.csv")
    args = ap.parse_args()

    tiers = [int(x) for x in args.tiers.split(",")]
    base = json.load(open(args.config))
    base["seeds"] = list(range(args.seeds))
    base["noise_sigmas"] = [0.0, 0.10]
    L = int(base["array_levels"])
    base.pop("adc_tier_bits", None)
    fixed_bits = list(range(tiers[0] + 1, tiers[-1] + 1))
    out_rows = []

    print(f"Adaptive ADC bits {tiers} on a {L}-level array vs fixed ADC at {fixed_bits} bits "
          f"({args.seeds} seeds, paired)\n")
    for regime, (tau, adc_unit) in REGIMES.items():
        en = {"v_read": 0.1, "t_read": tau, "e_adc_unit": adc_unit}
        A = run_experiment(dict(base, adc_tier_bits=tiers, energy=en))
        print(regime)
        print(f"  {'noise':>5}  {'vs fixed':>8}  {'adaptive acc':>12}  {'fixed acc':>9}  "
              f"{'acc diff (pts)':>16}  {'energy diff':>11}  {'escalated':>9}")
        for bits in fixed_bits:
            F = run_experiment(dict(base, levels=[L, 4 * L], adc={"bits": bits, "clip_percentile": 99.9},
                                    energy=en))
            for sigma in base["noise_sigmas"]:
                a = [r for r in A if r["sigma"] == sigma]
                f = [r for r in F if r["sigma"] == sigma]
                acc_a = np.array([r["adaptive_acc"] for r in a])
                acc_f = np.array([r[f"fixed{L}_acc"] for r in f])
                e_a = np.array([r["energy_adaptive_J"] for r in a])
                e_f = np.array([r[f"energy_fixed{L}_J"] for r in f])
                d = 100 * (acc_a - acc_f)
                sem = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
                e_diff = 100 * (e_a / e_f - 1)
                esc = 1 - np.mean([r["tier0_frac"] for r in a])
                print(f"  {sigma * 100:4.0f}%  {bits:>6}-b  {100 * acc_a.mean():11.2f}%  {100 * acc_f.mean():8.2f}%  "
                      f"{d.mean():+8.2f} ± {sem:4.2f}  {e_diff.mean():+10.0f}%  {100 * esc:8.0f}%")
                out_rows.append({"regime": regime, "noise_sigma": sigma, "fixed_adc_bits": bits,
                                 "adaptive_acc": acc_a.mean(), "fixed_acc": acc_f.mean(),
                                 "acc_diff_pts": d.mean(), "acc_diff_sem": sem,
                                 "energy_diff_pct": e_diff.mean(), "escalated_frac": esc})
        print()
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
