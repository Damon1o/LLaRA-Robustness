"""
Label failures automatically from object positions in the replays (see replay_failures.py).

    python auto_label.py --replays ~/llara-work/replay/replays.pkl --out failure_types.csv

For the first step that went wrong:
  Bad answer format  the answer couldn't be parsed
  Missed the pick    no object moved or turned
  Wrong object       an object moved, but not one with the name the model gave (or no such object exists)
  Wrong place        the named object moved, but ended > 4 cm from where the clean run left it
  Other              every step matched the clean run's positions (rotation, order, or extra steps)
Steps are compared with the clean run's step of the same number, so "Wrong place" is approximate.
The clean runs are labeled too, as a control: they succeeded, so they should come out as "Other".
first_pick_right_cm is how far right of the clean run's first pick this run's first pick landed.
--hand optionally adds a column of hand labels (episode,label) and prints the agreement.
"""

import argparse
import csv
import os
import pickle
import re
from collections import Counter
from math import hypot

import numpy as np

MOVED, FAR = 0.02, 0.04  # metres
TURNED = 60  # changed top-view pixels that count as "an object was turned"


def norm(s):
    return re.sub(r"[^a-z]+", " ", s.lower().replace(" and ", " ")).strip()


def step_info(r, s):
    m = re.search(r"<p>(.*?)</p>", s["answer"])
    named = norm(m.group(1)) if m else ""
    ids = [i for i, n in r["names"].items() if norm(str(n)) == named]
    d = {i: hypot(s["after"][i][0] - b[0], s["after"][i][1] - b[1]) for i, b in s["before"].items()}
    moved = [i for i in d if d[i] > MOVED]
    changed = np.abs(s["top"].astype(int) - s["top_after"].astype(int)).sum(0) > 60
    if not moved and changed.sum() > TURNED:  # turned in place: position barely changes, the picture does
        hit = {i: int((changed & (s["segm"] == i)).sum()) for i in d}
        moved = [max(hit, key=hit.get)]
    # distance (cm) from the pick point to the closest visible point of the named object
    u, v = 250.66 * s["pick"][1] + 129.06, 252.99 * s["pick"][0] - 65.06
    ys, xs = np.where(np.isin(s["segm"], ids)) if ids else ([], [])
    gap = float(np.min(np.hypot(xs - u, ys - v))) / 2.52 if len(xs) else None
    return dict(ids=ids, moved=moved, main=max(moved, key=d.get) if moved else None, gap=gap)


def label(r, clean):
    for n, s in enumerate(r["steps"]):
        k = step_info(r, s)
        if s["random_action"]:
            return "Bad answer format", n, k
        if not k["moved"]:
            return "Missed the pick", n, k
        if not set(k["ids"]) & set(k["moved"]):
            return "Wrong object", n, k
        if n < len(clean["steps"]):
            c = clean["steps"][n]
            i = next((x for x in k["ids"] if x in k["moved"]), k["main"])
            if hypot(s["after"][i][0] - c["after"][i][0], s["after"][i][1] - c["after"][i][1]) > FAR:
                return "Wrong place", n, k
    return "Other", len(r["steps"]) - 1, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replays", required=True)
    ap.add_argument("--hand", default="")
    ap.add_argument("--out", default="auto_labels.csv")
    args = ap.parse_args()
    R = pickle.load(open(os.path.expanduser(args.replays), "rb"))
    clean = {r["key"]: r for r in R if r["cond"] == "clean"}
    hand = {x["episode"]: x["label"] for x in csv.DictReader(open(args.hand, encoding="utf-8-sig"))} if args.hand else {}
    rows = []
    for r in R:
        lab, n, k = label(r, clean[r["key"]])
        if r["cond"] == "clean":
            rows.append(dict(episode=f"clean/{r['task']}/{r['seed']}", auto=lab, step=n + 1, gap_cm="", first_pick_right_cm="", hand="", named_found=bool(k["ids"])))
            continue
        ep = f"{r['cond']}/{r['task']}/{r['seed']}"
        rows.append(dict(episode=ep, auto=lab, step=n + 1, gap_cm="" if k["gap"] is None else f"{k['gap']:.1f}",
                         first_pick_right_cm=f"{100 * (r['steps'][0]['pick'][1] - clean[r['key']]['steps'][0]['pick'][1]):.1f}",
                         hand=hand.get(ep, ""), named_found=bool(k["ids"])))
    rows.sort(key=lambda x: x["episode"])
    both = [x for x in rows if x["hand"]]
    if not hand:
        for x in rows:
            del x["hand"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    for c in ("shift", "rotate", "clean"):
        sub = [x for x in rows if x["episode"].startswith(c)]
        print(c, len(sub), dict(Counter(x["auto"] for x in sub)), "| name matched an object:", sum(x["named_found"] for x in sub))
    if both:
        print("hand-labeled", len(both), "agree", sum(x["hand"] == x["auto"] for x in both))
        for x in both:
            if x["hand"] != x["auto"]:
                print("  differs:", x["episode"], "auto:", x["auto"], "step", x["step"], "gap", x["gap_cm"])


if __name__ == "__main__":
    main()
