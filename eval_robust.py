"""
Run LLaRA's VIMA-Bench evaluation with a visual perturbation applied.

Copy this file and perturb.py into LLaRA/eval/ (next to eval-llara.py),
then run from that folder, for example:

    python3 eval_robust.py --model-path ../checkpoints/llava-1.5-7b-llara-D-inBC-Aux-B-VIMA-80k \
        --prompt-mode hso --perturb brightness --severity 2 --partition L1 --num-env 5

By default the model loads in 4-bit (fits an 8 GB GPU) without flash-attention.
Use --quant none --flash-attn to match the paper's fp16 setup on a 24 GB GPU.

Results go to ../results/ like the original script, with the perturbation in
the file name, e.g.  (placement_generalization)[hso]robust-brightness-s2.json
The 'global' entry of each results file also records the perturbation.
"""

import argparse
import importlib.util
import os
import sys

from perturb import ALL_PERTURBATIONS, CONTROLS, LEVELS, Perturber, wrap_query

LEVEL_NAMES = {
    "L1": "placement_generalization",
    "L2": "combinatorial_generalization",
    "L3": "novel_object_generalization",
    "L4": "novel_task_generalization",
}


def load_llara_eval():
    """Import eval-llara.py (the hyphen in its name blocks a normal import)."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "eval-llara.py")
    if not os.path.exists(path):
        sys.exit("Could not find eval-llara.py. Put this script in LLaRA/eval/ and run it from there.")
    spec = importlib.util.spec_from_file_location("eval_llara", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_parser():
    p = argparse.ArgumentParser(description="LLaRA robustness evaluation on VIMA-Bench.")
    # Same options as eval-llara.py
    p.add_argument("--name", default="", help="Output name (default: robust-<perturb>-s<severity>).")
    p.add_argument("--model-path", required=True)
    p.add_argument("--output-path", default="../results/")
    p.add_argument("--prompt-mode", default="hso",
                   help="h=history, s=single step, o=oracle boxes, d=VLM detects objects, e=MaskRCNN")
    p.add_argument("--prompt-id", type=int, default=-1)
    p.add_argument("--seed", type=int, default=200000)
    p.add_argument("--num-env", type=int, default=20, help="Episodes per task.")
    p.add_argument("--max-length", type=int, default=8)
    p.add_argument("--partition", default="", help="L1-L4 or the full VIMA name. Empty = all.")
    p.add_argument("--detector", default="")
    p.add_argument("--detector-thre", type=float, default=0.6)
    # New options
    p.add_argument("--perturb", default="none", choices=["none"] + ALL_PERTURBATIONS + CONTROLS)
    p.add_argument("--severity", type=int, default=0, choices=[0, 1, 2, 3])
    p.add_argument("--perturb-seed", type=int, default=0)
    # Memory / hardware options (LLaRA's own script always uses fp16 + flash-attention)
    p.add_argument("--quant", default="4bit", choices=["none", "8bit", "4bit"],
                   help="4bit (~5 GB, fits 8 GB GPUs), 8bit (~9 GB, needs 12+ GB), 'none' = fp16 (needs ~24 GB).")
    p.add_argument("--flash-attn", action="store_true",
                   help="Use flash-attention 2 (only if it is installed and supports your GPU).")
    return p


def patch_model_loading(args):
    """
    LLaRA's eval_episode always calls load_pretrained_model(..., use_flash_attn=True)
    in fp16. Swap in a version that respects --quant and --flash-attn.
    """
    import vima_utils
    real = vima_utils.load_pretrained_model

    def load(model_path, model_base, model_name, **kwargs):
        kwargs["use_flash_attn"] = args.flash_attn
        kwargs["load_8bit"] = args.quant == "8bit"
        kwargs["load_4bit"] = args.quant == "4bit"
        print(f"Loading model: quant={args.quant} flash_attn={args.flash_attn}")
        return real(model_path, model_base, model_name, **kwargs)

    vima_utils.load_pretrained_model = load


def main():
    args = build_parser().parse_args()
    args.partition = LEVEL_NAMES.get(args.partition, args.partition)
    if args.perturb == "none":
        args.severity = 0
    if not args.name:
        args.name = "robust-clean" if args.severity == 0 else f"robust-{args.perturb}-s{args.severity}"
        if args.quant != "none":
            args.name += f"-q{args.quant}"  # keep fp16 and quantized results apart
    # eval_episode expects the output name in args.filename
    args.filename = args.name
    args.perturb_value = 0 if args.perturb == "none" else LEVELS[args.perturb][args.severity]
    os.makedirs(args.output_path, exist_ok=True)

    llara = load_llara_eval()
    patch_model_loading(args)
    perturber = Perturber(args.perturb, args.severity, base_seed=args.perturb_seed)
    print(f"Perturbation: {args.perturb}  severity: {args.severity}  value: {args.perturb_value}")

    llara.eval_episode(args, wrap_query(llara.query_bc, perturber), llara.parse_bc)


if __name__ == "__main__":
    main()
