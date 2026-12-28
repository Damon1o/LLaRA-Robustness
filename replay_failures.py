"""
Replay saved episodes in the simulator with the model's recorded answers (CPU only, no model).

The results files hold only text. This runs LLaRA's real query and parsing code with the model call
replaced by the saved answers, so each step's pictures and object positions can be recovered.
An episode counts as verified only if every rebuilt prompt, the step count and the outcome match the
saved run.

    cd LLaRA/eval && python /path/to/replay_failures.py --out ~/llara-work/replay --workers 5
"""

import argparse
import json
import os
import pickle
import random
import sys
import tempfile
from multiprocessing import get_context

import numpy as np

LEVEL = "placement_generalization"


def load(results, cond, mode="hso"):
    d = json.load(open(os.path.join(results, f"({LEVEL})[{mode}]robust-{cond}-q4bit.json")))
    return d.pop("global"), d


def positions(env, ids):
    import pybullet as p
    return {i: [float(x) for x in p.getBasePositionAndOrientation(i, physicsClientId=env.client_id)[0]] for i in ids}


def private_tmp():
    # VIMA names its temporary object files from the scene seed, so workers must not share a folder
    tempfile.tempdir = tempfile.mkdtemp(prefix="replay_")


def replay(job):
    results, cond, key = job
    sys.path.insert(0, os.getcwd())
    from eval_robust import load_llara_eval
    from perturb import Perturber, _perturb_view_dict, wrap_query
    from vima_bench import PARTITION_TO_SPECS, make

    run, episodes = load(results, cond)
    ep = episodes[key]
    llara = load_llara_eval()
    answers = iter(ep["lm_answer_hist"])
    llara.model_generation = lambda *a, **k: (next(answers), None)
    perturber = Perturber(run["perturb"], run["severity"], run["perturb_seed"])
    query = wrap_query(llara.query_bc, perturber)

    # From here on this mirrors LLaRA's eval_episode
    random.seed(ep["seed"])
    np.random.seed(ep["seed"])
    env = make(ep["task"], task_kwargs=PARTITION_TO_SPECS["test"][LEVEL][ep["task"]], seed=ep["seed"])
    obs = env.reset()
    prompt, assets = env.prompt, env.prompt_assets
    info_map = env.meta_info["obj_id_to_info"]
    names = {i: f"{v.get('texture_name', '')} {v.get('obj_name', '')}".strip() for i, v in info_map.items()}
    hist, prompts, steps, info = [], [], [], {}
    for _ in range(run["max_length"]):
        parsed, text, answer = query(None, None, None, prompt, run["prompt_mode"], assets, hist, obs, None, run["prompt_id"])
        prompts.append(text)
        random_action = False
        try:
            action = llara.parse_bc(parsed[0])
        except Exception:
            action, random_action = env.action_space.sample(), True
            del action["pose1_rotation"]
        action["pose0_rotation"] = np.array([0, 0, 0, 1], dtype=np.float32)
        action.setdefault("pose1_rotation", np.array([0, 0, 0, 1], dtype=np.float32))
        hist.append(action)
        seen = _perturb_view_dict(obs, perturber, prompt.encode("utf-8") + b"obs", True)["rgb"]["front"]
        before, top, segm = positions(env, names), obs["rgb"]["top"].copy(), np.asarray(obs["segm"]["top"]).copy()
        obs, _, _, info = env.step(action)
        steps.append(dict(answer=answer, random_action=random_action, seen=np.asarray(seen).copy(), top=top, segm=segm,
                          top_after=obs["rgb"]["top"].copy(), before=before, after=positions(env, names),
                          pick=action["pose0_position"].tolist(), place=action["pose1_position"].tolist()))
        if info["success"] or info["failure"]:
            break
    env.close()
    verified = (prompts == ep["lm_prompt_hist"] and len(steps) == ep["step"] and bool(info["success"]) == bool(ep["success"]))
    return dict(cond=cond, key=key, task=ep["task"], seed=ep["seed"], instruction=ep["prompt"], prompt=ep["lm_prompt_hist"][0],
                names=names, steps=steps, success=bool(ep["success"]), verified=verified, prompts_match=prompts == ep["lm_prompt_hist"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    _, clean = load(args.results, "clean")
    jobs = []
    for cond in [f"{p}-s{s}" for p in ("shift", "rotate") for s in (1, 2, 3)]:
        _, run = load(args.results, cond)
        jobs += [(args.results, cond, k) for k in run if clean[k]["success"] and not run[k]["success"]]
    jobs += [(args.results, "clean", k) for k in sorted({j[2] for j in jobs})]
    if args.limit:
        jobs = jobs[:: max(1, len(jobs) // args.limit)]
    os.makedirs(args.out, exist_ok=True)
    good, bad = [], []
    with get_context("spawn").Pool(args.workers, initializer=private_tmp, maxtasksperchild=20) as pool:
        for r in pool.imap_unordered(replay, jobs):
            (good if r["verified"] else bad).append(r)
    pickle.dump(good, open(os.path.join(args.out, "replays.pkl"), "wb"))
    print(f"REPLAY verified {len(good)} of {len(jobs)}")
    for r in bad:
        print("REPLAY mismatch", r["cond"], r["key"], "prompts match:", r["prompts_match"], "steps", len(r["steps"]))


if __name__ == "__main__":
    main()
