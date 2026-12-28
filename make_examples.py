"""
Rebuild the exact images behind saved episodes and save them as small, readable examples.

Results files store the text the model read and wrote, but not the images. VIMA-Bench
scenes are fixed by their seed, so this replays env.reset() and applies the same
perturbation to get back the picture the model saw at step 1. CPU only, no model needed.

    python make_examples.py --results results --out examples \
        --episodes clean:visual_manipulation:200000 blur-s3:rotate:200001

Each example folder gets camera.png (what the model saw), reference_*.png (pictures that
belong to the instruction), annotated.png (the model's answer drawn on the camera image)
and example.json (instruction, full prompt, full answer, outcome).
"""

import argparse
import glob
import json
import os
import re

import numpy as np
from PIL import Image, ImageDraw
from vima_bench import PARTITION_TO_SPECS, make

from perturb import IMG_H, IMG_W, Perturber, _perturb_view_dict

LEVEL = "placement_generalization"
POINT = re.compile(r"\(\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*\)")


def to_image(chw):
    return Image.fromarray(np.moveaxis(np.asarray(chw), 0, -1).astype(np.uint8))


def annotate(img, answer, scale=3):
    """Draw step 1 of the answer: circle = pick (or sweep start), cross = place (or stop)."""
    big = img.resize((IMG_W * scale, IMG_H * scale), Image.NEAREST)
    pts = [(float(x) * IMG_W * scale, float(y) * IMG_H * scale) for x, y in POINT.findall(answer)[:2]]
    if len(pts) == 2:
        d = ImageDraw.Draw(big)
        (ax, ay), (bx, by) = pts
        d.line([ax, ay, bx, by], fill="yellow", width=2)
        d.ellipse([ax - 8, ay - 8, ax + 8, ay + 8], outline="red", width=3)
        d.line([bx - 8, by - 8, bx + 8, by + 8], fill="cyan", width=3)
        d.line([bx - 8, by + 8, bx + 8, by - 8], fill="cyan", width=3)
    return big


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="examples")
    ap.add_argument("--mode", default="hso")
    ap.add_argument("--episodes", nargs="+", required=True, help="condition:task:seed")
    args = ap.parse_args()

    for spec in args.episodes:
        cond, task, seed = spec.split(":")
        path = glob.glob(os.path.join(glob.escape(args.results), f"*[[]{args.mode}[]]robust-{cond}-q4bit.json"))[0]
        data = json.load(open(path))
        run, ep = data["global"], data[f"{LEVEL}/{task}/{seed}"]
        perturber = Perturber(run["perturb"], run["severity"], run["perturb_seed"])

        env = make(task, task_kwargs=PARTITION_TO_SPECS["test"][LEVEL][task], seed=int(seed))
        obs = env.reset()
        assert env.prompt == ep["prompt"], "replayed scene does not match the saved episode"
        key = env.prompt.encode("utf-8")  # same key as wrap_query, so same noise and distractors
        views = {"camera": _perturb_view_dict(obs, perturber, key + b"obs", True)}
        for name, asset in env.prompt_assets.items():
            views[f"reference_{name}"] = _perturb_view_dict(asset, perturber, key + name.encode(), False)
        env.close()

        out = os.path.join(args.out, f"{cond}__{task}__{seed}")
        os.makedirs(out, exist_ok=True)
        for name, view in views.items():
            to_image(view["rgb"]["front"]).save(os.path.join(out, name + ".png"))
        annotate(to_image(views["camera"]["rgb"]["front"]), ep["lm_answer_hist"][0]).save(
            os.path.join(out, "annotated.png"))
        with open(os.path.join(out, "example.json"), "w") as f:
            json.dump({"condition": cond, "prompt_mode": args.mode, "perturbation": run["perturb"],
                       "severity": run["severity"], "task": task, "seed": int(seed),
                       "instruction_template": ep["prompt"], "model_input": ep["lm_prompt_hist"],
                       "model_output": ep["lm_answer_hist"], "steps_used": ep["step"],
                       "success": ep["success"]}, f, indent=2)
        print("wrote", out, "success" if ep["success"] else "failure")


if __name__ == "__main__":
    main()
