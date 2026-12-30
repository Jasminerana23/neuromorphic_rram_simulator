import argparse
import csv
import json

import numpy as np

from .core import run_experiment

def sliced_summary_keys(rows):
    keys = [(k, f"Sliced tier {k[len('slice_tier'):-4]}") for k in rows[0]
            if k.startswith("slice_tier") and k.endswith("_acc")]
    keys += [(k, f"Single {k[6:-4]}") for k in rows[0] if k.startswith("single") and k.endswith("_acc")]
    keys += [("adaptive_acc", "Adaptive (sliced)"), ("adaptive_avg_levels", "Avg equiv. levels")]
    keys += [(k, "Energy " + k[len("energy_adaptive_vs_"):-4] + " (%)")
             for k in rows[0] if k.startswith("energy_adaptive_vs_")]
    return keys


def adc_tier_summary_keys(rows):
    fixed = sorted((k for k in rows[0] if k.startswith("fixed") and k.endswith("bit_acc")),
                   key=lambda k: int(k[5:-7]))
    keys = [(k, f"Fixed {k[5:-7]}-bit ADC") for k in fixed]
    keys += [("adaptive_acc", "Adaptive ADC bits"), ("adaptive_avg_bits", "Avg ADC bits")]
    keys += [(k, "Energy vs fixed-" + k[len("energy_adaptive_vs_fixed"):-4] + " (%)")
             for k in rows[0] if k.startswith("energy_adaptive_vs_fixed")]
    return keys


def summary_keys(rows):
    """Fixed-level accuracy columns (ascending), then adaptive, avg levels, energy."""
    if "adaptive_avg_bits" in rows[0]:
        return adc_tier_summary_keys(rows)
    if "slice_tier0_acc" in rows[0]:
        return sliced_summary_keys(rows)
    fixed = sorted((k for k in rows[0] if k.startswith("fixed") and k.endswith("_acc")),
                   key=lambda k: int(k[5:-4]))
    keys = [(k, f"Fixed {k[5:-4]}") for k in fixed]
    keys += [("adaptive_acc", "Adaptive"), ("adaptive_avg_levels", "Avg levels")]
    keys += [(k, "Energy vs fixed-" + k.split("fixed")[1].split("_")[0] + " (%)")
             for k in rows[0] if k.startswith("energy_adaptive_vs_fixed")]
    return keys


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def summarize(rows):
    print("=" * 70)
    for sigma in sorted({r["sigma"] for r in rows}):
        sub = [r for r in rows if r["sigma"] == sigma]
        print(f"sigma = {sigma * 100:.1f}%   ({len(sub)} seeds)")
        for key, name in summary_keys(rows):
            v = np.array([r[key] for r in sub], dtype=float)
            if key.endswith("_acc"):
                txt = f"{100 * v.mean():.2f} ± {100 * v.std():.2f} %"
            else:
                txt = f"{v.mean():.1f} ± {v.std():.1f}"
            print(f"  {name:30s}: {txt}")
    print("=" * 70)


def main(argv=None):
    p = argparse.ArgumentParser(prog="rram-sim",
                                description="RRAM crossbar + adaptive precision simulator")
    sub = p.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="run an experiment from a JSON config")
    run.add_argument("config")
    run.add_argument("--out", default="results.csv")
    args = p.parse_args(argv)

    with open(args.config) as f:
        cfg = json.load(f)
    rows = run_experiment(cfg)
    write_csv(rows, args.out)
    summarize(rows)
    print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()