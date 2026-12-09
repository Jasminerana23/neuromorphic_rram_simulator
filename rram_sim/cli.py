import argparse
import csv
import json

import numpy as np

from .core import run_experiment

KEYS = [("fixed64_acc", "Fixed 64"), ("fixed128_acc", "Fixed 128"),
        ("fixed256_acc", "Fixed 256"), ("adaptive_acc", "Adaptive"),
        ("adaptive_avg_levels", "Avg levels")]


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
        for key, name in KEYS:
            v = np.array([r[key] for r in sub], dtype=float)
            if key.endswith("_acc"):
                txt = f"{100 * v.mean():.2f} ± {100 * v.std():.2f} %"
            else:
                txt = f"{v.mean():.1f} ± {v.std():.1f}"
            print(f"  {name:12s}: {txt}")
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