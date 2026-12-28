"""
Turn the results JSON files into a table and plots.

    python3 analyze.py --results ../results --out analysis

Writes:
    analysis/summary.csv          success rate per prompt mode / perturbation / severity / level
    analysis/robustness.png       success rate vs severity, one panel per perturbation
    analysis/relative_drop.png    drop from the clean baseline at the strongest severity

Error bars are 95% Wilson confidence intervals. With only ~5 episodes per
task, they will be wide: that is honest, and a reason to add episodes to the
conditions that look interesting.
"""

import argparse
import glob
import json
import math
import os
from collections import defaultdict

from perturb import CONTROLS

LEVEL_SHORT = {
    "placement_generalization": "L1",
    "combinatorial_generalization": "L2",
    "novel_object_generalization": "L3",
    "novel_task_generalization": "L4",
}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def load(results_dir):
    """Return {(mode, perturb, severity, level): [success bools]}."""
    data = defaultdict(list)
    for f in glob.glob(os.path.join(results_dir, "*robust-*.json")):
        js = json.load(open(f))
        g = js.get("global", {})
        mode = g.get("prompt_mode", "?")
        if g.get("quant", "none") != "none":
            mode += f"-{g['quant']}"  # e.g. hso-8bit, so fp16 and 8-bit runs stay separate
        perturb = g.get("perturb", "none")
        sev = int(g.get("severity", 0))
        for k, v in js.items():
            if k == "global" or not isinstance(v, dict):
                continue
            level = LEVEL_SHORT.get(v.get("level"), v.get("level"))
            data[(mode, perturb, sev, level)].append(bool(v.get("success")))
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results")
    ap.add_argument("--out", default="analysis")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = load(args.results)
    if not data:
        print("No robust-*.json result files found in", args.results)
        return

    rows = []
    for (mode, perturb, sev, level), vals in sorted(data.items()):
        k, n = sum(vals), len(vals)
        p, lo, hi = wilson(k, n)
        rows.append(dict(mode=mode, perturb=perturb, severity=sev, level=level,
                         successes=k, episodes=n, rate=p, ci_low=lo, ci_high=hi))

    with open(os.path.join(args.out, "summary.csv"), "w") as f:
        cols = list(rows[0])
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")

    print(f"{'mode':5} {'perturb':12} {'sev':>3} {'lvl':>3} {'success':>12}")
    for r in rows:
        print(f"{r['mode']:5} {r['perturb']:12} {r['severity']:>3} {r['level']:>3} "
              f"{r['successes']:>3}/{r['episodes']:<3} {100 * r['rate']:5.1f}%")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots.")
        return

    # Pool levels together for the plots.
    pooled = defaultdict(list)
    for (mode, perturb, sev, level), vals in data.items():
        pooled[(mode, perturb, sev)].extend(vals)
    modes = sorted({k[0] for k in pooled}, reverse=True)  # hso first
    color = {m: f"C{i}" for i, m in enumerate(modes)}  # one fixed color per mode in every panel
    perturbs = sorted({k[1] for k in pooled if k[1] != "none" and k[1] not in CONTROLS})  # controls: table only
    if not perturbs:
        print("Only the clean baseline so far; plots need perturbation results.")
        return

    ncol = min(4, len(perturbs))
    nrow = math.ceil(len(perturbs) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.0 * nrow), squeeze=False, sharey=True)
    for ax, pert in zip(axes.flat, perturbs):
        for mode in modes:
            xs, ys, lo, hi = [], [], [], []
            for sev in range(4):
                key = (mode, "none", 0) if sev == 0 else (mode, pert, sev)
                if key not in pooled:
                    continue
                p, l, h = wilson(sum(pooled[key]), len(pooled[key]))
                xs.append(sev); ys.append(100 * p); lo.append(100 * (p - l)); hi.append(100 * (h - p))
            if len(xs) > 1:  # skip modes with only the clean run for this perturbation
                ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3, label=mode, color=color[mode])
        ax.set_title(pert)
        ax.set_xticks(range(4))
        ax.set_xlabel("severity (0 = clean)")
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("success rate (%)")
    for ax in list(axes.flat)[len(perturbs):]:
        ax.axis("off")
    fig.suptitle("LLaRA success rate under visual perturbations")
    fig.tight_layout()
    seen = {}
    for ax in axes.flat:
        for h, m in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(m, h)
    fig.legend(seen.values(), seen.keys(), title="prompt mode", loc="lower right", bbox_to_anchor=(0.97, 0.12))
    fig.savefig(os.path.join(args.out, "robustness.png"), dpi=150)

    # Relative drop at the strongest severity available.
    fig, ax = plt.subplots(figsize=(7, 3.5))
    width = 0.8 / max(1, len(modes))
    for i, mode in enumerate(modes):
        base = pooled.get((mode, "none", 0))
        if not base:
            continue
        b = sum(base) / len(base)
        drops = []
        for pert in perturbs:
            sevs = [s for s in (3, 2, 1) if (mode, pert, s) in pooled]
            if not sevs:
                drops.append(float("nan")); continue  # not run: draw nothing
            v = pooled[(mode, pert, sevs[0])]
            drops.append(100 * (b - sum(v) / len(v)))
        ax.bar([j + i * width for j in range(len(perturbs))], drops, width, label=mode, color=color[mode])
    ax.set_xticks([j + width * (len(modes) - 1) / 2 for j in range(len(perturbs))])
    ax.set_xticklabels(perturbs, rotation=20)
    ax.set_ylabel("drop vs clean (percentage points)")
    ax.set_title("Success-rate drop at strongest severity")
    ax.axhline(0, color="k", lw=0.8)
    ax.legend(title="prompt mode", fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "relative_drop.png"), dpi=150)
    print("Plots written to", args.out)


if __name__ == "__main__":
    main()
