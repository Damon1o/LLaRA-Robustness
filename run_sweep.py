"""
Run the full experiment: a clean baseline plus every perturbation at
severities 1-3. Each condition is one call to eval_robust.py.

Run from LLaRA/eval/:

    python3 run_sweep.py --model-path ../checkpoints/llava-1.5-7b-llara-D-inBC-Aux-B-VIMA-80k

Interrupted? Just run it again. LLaRA's evaluator skips episodes that are
already saved in the results file, so it picks up where it stopped.

Time it first: run only the baseline (--only clean) and see how long it takes,
then multiply by the number of conditions (default 1 + 7 x 3 = 22).
"""

import argparse
import subprocess
import sys

from perturb import ALL_PERTURBATIONS

p = argparse.ArgumentParser()
p.add_argument("--model-path", required=True)
p.add_argument("--prompt-modes", default="hso",
               help="Comma-separated, e.g. 'hso,hsd' to compare oracle boxes vs the VLM finding objects itself.")
p.add_argument("--partition", default="L1")
p.add_argument("--num-env", type=int, default=5, help="Episodes per task (paper used 20).")
p.add_argument("--perturbs", default=",".join(ALL_PERTURBATIONS))
p.add_argument("--severities", default="1,2,3")
p.add_argument("--only", default="", help="'clean' to run just the baseline.")
p.add_argument("--quant", default="4bit", choices=["none", "8bit", "4bit"])
p.add_argument("--dry-run", action="store_true", help="Print the commands without running them.")
args = p.parse_args()

conditions = [("none", 0)]
if args.only != "clean":
    for name in args.perturbs.split(","):
        for s in args.severities.split(","):
            conditions.append((name.strip(), int(s)))

for mode in args.prompt_modes.split(","):
    for name, sev in conditions:
        cmd = [sys.executable, "eval_robust.py",
               "--model-path", args.model_path,
               "--prompt-mode", mode,
               "--partition", args.partition,
               "--num-env", str(args.num_env),
               "--perturb", name, "--severity", str(sev),
               "--quant", args.quant]
        print(">>", " ".join(cmd), flush=True)
        if not args.dry_run:
            r = subprocess.run(cmd)
            if r.returncode != 0:
                print(f"!! condition {name} s{sev} ({mode}) failed with code {r.returncode}; continuing")
