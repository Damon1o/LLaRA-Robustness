"""
Compare every condition with the clean baseline, scene by scene.

    python compare_to_clean.py --results results --mode hso --out results/analysis/paired.csv

All conditions use the same seeds, so each scene is its own control:
  lost / gained   scenes only clean solved / only the perturbed run solved
  p_exact         two-sided exact McNemar test on lost vs gained
For shift and rotate it also checks whether the model's first pick follows the picture:
  px_from_moved   median distance from where the clean run's pick point moved to in the picture
  px_from_old     median distance from where that point was before the picture moved
"""

import argparse
import csv
import json
import os
import re
import statistics
from math import comb, hypot

from perturb import ALL_PERTURBATIONS, CONTROLS, GEOMETRIC, IMG_H, IMG_W, Perturber

POINT = re.compile(r"\(\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*\)")


def first_pick(episode):
    pts = POINT.findall(episode["lm_answer_hist"][0])
    return (float(pts[0][0]) * IMG_W, float(pts[0][1]) * IMG_H) if len(pts) >= 2 else None


def mcnemar(lost, gained):
    n = lost + gained
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(lost, gained) + 1)) / 2 ** n) if n else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--mode", default="hso")
    ap.add_argument("--out", default="paired.csv")
    args = ap.parse_args()

    def load(cond):
        path = os.path.join(args.results, f"(placement_generalization)[{args.mode}]robust-{cond}-q4bit.json")
        if not os.path.exists(path):
            return None
        return {k: v for k, v in json.load(open(path)).items() if k != "global"}

    clean, rows = load("clean"), []
    for name in ALL_PERTURBATIONS + CONTROLS:
        for sev in (1, 2, 3):
            run = load(f"{name}-s{sev}")
            if run is None:
                continue
            keys = [k for k in clean if k in run]
            lost = sum(clean[k]["success"] and not run[k]["success"] for k in keys)
            gained = sum(run[k]["success"] and not clean[k]["success"] for k in keys)
            row = dict(perturb=name, severity=sev, successes=sum(run[k]["success"] for k in keys),
                       episodes=len(keys), lost=lost, gained=gained, p_exact=f"{mcnemar(lost, gained):.2g}",
                       px_from_moved="", px_from_old="")
            if name in GEOMETRIC:
                tf = Perturber(name, sev).transform_for(IMG_W, IMG_H)
                pairs = [(a, b) for a, b in ((first_pick(clean[k]), first_pick(run[k])) for k in keys) if a and b]
                moved = [(tf.forward(*a), b) for a, b in pairs]
                row["px_from_moved"] = f"{statistics.median(hypot(b[0]-a[0], b[1]-a[1]) for a, b in moved):.1f}"
                row["px_from_old"] = f"{statistics.median(hypot(b[0]-a[0], b[1]-a[1]) for a, b in pairs):.1f}"
            rows.append(row)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(*r.values(), sep="\t")


if __name__ == "__main__":
    main()
