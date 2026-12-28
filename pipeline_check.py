"""
Pipeline check: run LLaRA's real evaluation loop in the real VIMA-Bench
simulator, with a stand-in "perfect model" in place of the 7B network.
No GPU and no model download needed.

The stand-in reads the correct answer from VIMA's built-in oracle and writes it
in LLaRA's exact text format, as a perfect model looking at the (possibly
perturbed) image would. Everything else is the real code path: prompt
building, answer parsing, pixel-to-world conversion, the perturbation
wrapper, and the physics.

What it proves:
  * every perturbation runs on real VIMA observations without crashing
  * shift/rotate coordinate mapping is correct: if the perfect model's success
    rate stays the same under shift/rotate, the mapping back to the true
    camera frame works (a bug would make it drop)
  * the warped segmentation lines up with the warped image (pick points land
    on an object in the warped segmentation)

What it does NOT measure: how the real model copes. That needs the GPU run.

Run from anywhere, pointing at LLaRA's eval folder:
    python pipeline_check.py --llara-eval /path/to/LLaRA/eval --episodes 2
"""

import argparse
import json
import os
import sys
import time
import types
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from perturb import ALL_PERTURBATIONS, IMG_H, IMG_W, LEVELS, Perturber, wrap_query  # noqa: E402


def stub_llava():
    """LLaRA's eval code imports llava at the top; give it empty stand-ins."""
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m
    mod("llava")
    mod("llava.constants", IMAGE_TOKEN_INDEX=-200)
    mod("llava.conversation", conv_templates={})
    mod("llava.mm_utils", process_images=None, tokenizer_image_token=None,
        get_model_name_from_path=lambda p: os.path.basename(str(p)))
    mod("llava.model")
    mod("llava.model.builder", load_pretrained_model=lambda *a, **k: (None, None, None, None))
    mod("llava.utils", disable_torch_init=lambda: None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llara-eval", required=True, help="Path to LLaRA/eval")
    ap.add_argument("--episodes", type=int, default=2, help="Episodes per task")
    ap.add_argument("--severity", type=int, default=3)
    ap.add_argument("--partition", default="placement_generalization")
    ap.add_argument("--out", default=os.path.join(HERE, "pipeline_check"))
    args = ap.parse_args()

    stub_llava()
    sys.path.insert(0, os.path.abspath(args.llara_eval))
    os.chdir(args.llara_eval)  # LLaRA reads classes.json relative to here
    import importlib.util
    spec = importlib.util.spec_from_file_location("eval_llara", "eval-llara.py")
    llara = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(llara)
    import vima_utils
    from scipy.spatial.transform import Rotation as R

    # Remember the live environment so the stand-in can ask its oracle.
    live = {}
    real_make = vima_utils.make

    def make_and_remember(*a, **k):
        env = real_make(*a, **k)
        live["env"], live["oracle"] = env, env.task.oracle(env)
        return env
    vima_utils.make = make_and_remember

    stats = defaultdict(lambda: {"pick_on_object": 0, "picks": 0})
    current = {}

    def perfect_model(tokenizer, model, image_processor, prompt, prompt_mode,
                      prompt_assets, action_hist, obs, detector, prompt_id):
        """Answer exactly like a perfect LLaRA would, in the image it was shown."""
        act = live["oracle"].act(obs)
        if act is None:
            return [], "", ""
        env = live["env"]
        act = {k: np.clip(v, env.action_space[k].low, env.action_space[k].high) for k, v in act.items()}
        p0 = vima_utils.pos2pix_front(*act["pose0_position"][:2])
        p1 = vima_utils.pos2pix_front(*act["pose1_position"][:2])
        tf = current["perturber"].transform_for(IMG_W, IMG_H)
        if tf is not None:  # a perfect model sees the objects where the moved image shows them
            p0, p1 = tf.forward(*p0), tf.forward(*p1)
        # Alignment check: is the pick point on an object in the segmentation the model saw?
        segm = np.asarray(obs["segm"]["front"])
        x, y = int(round(p0[0])), int(round(p0[1]))
        st = stats[current["name"]]
        st["picks"] += 1
        if 0 <= x < IMG_W and 0 <= y < IMG_H:
            vals, counts = np.unique(segm, return_counts=True)
            bg = set(vals[np.argsort(counts)[-2:]])  # table + floor
            st["pick_on_object"] += int(segm[y, x] not in bg)
        z = R.from_quat(act["pose1_rotation"]).as_euler("xyz", degrees=True)[-1]
        pts = [f"({p0[0] / IMG_W:.3f}, {p0[1] / IMG_H:.3f})",
               f"({p1[0] / IMG_W:.3f}, {p1[1] / IMG_H:.3f})", str(int(round(-z)))]  # LLaRA strips the [ ] before parse_bc
        return [pts], "stand-in prompt", " ".join(pts)

    os.makedirs(args.out, exist_ok=True)
    conditions = [("none", 0)] + [(n, args.severity) for n in ALL_PERTURBATIONS]
    summary = {}
    for name, sev in conditions:
        current["name"], current["perturber"] = name, Perturber(name, sev)
        a = argparse.Namespace(
            filename=f"check-{name}-s{sev}", model_path="stand-in", output_path=args.out,
            prompt_mode="hso", prompt_id=-1, seed=200000, num_env=args.episodes, max_length=8,
            partition=args.partition, detector="", detector_thre=0.6,
            perturb=name, severity=sev)
        t = time.time()
        vima_utils.eval_episode(a, wrap_query(perfect_model, current["perturber"]), llara.parse_bc)
        fn = os.path.join(args.out, f"({args.partition})[hso]check-{name}-s{sev}.json")
        res = [v for k, v in json.load(open(fn)).items() if k != "global"]
        ok = sum(r["success"] for r in res)
        st = stats[name]
        summary[name] = dict(severity=sev, success=ok, episodes=len(res),
                             pick_on_object=f"{st['pick_on_object']}/{st['picks']}",
                             seconds=round(time.time() - t, 1))
        print(f"{name:12} s{sev}  success {ok}/{len(res)}  picks on object "
              f"{st['pick_on_object']}/{st['picks']}  ({summary[name]['seconds']}s)", flush=True)

    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
