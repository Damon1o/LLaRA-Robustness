"""
Run eval_robust.py and also save every raw model answer (before LLaRA cleans it up).

Used to check the hsd scene descriptions. Same options as eval_robust.py, plus the log path in the
RAW_LOG environment variable. Must sit in LLaRA/eval/ next to eval_robust.py.
"""

import json
import os

import vima_utils

real = vima_utils.model_generation


def logged(tokenizer, model, image_processor, image_list, prompt):
    out = real(tokenizer, model, image_processor, image_list, prompt)
    with open(os.environ["RAW_LOG"], "a", encoding="utf-8") as f:
        f.write(json.dumps({"prompt": prompt, "raw": out[0]}) + "\n")
    return out


vima_utils.model_generation = logged

if __name__ == "__main__":
    import eval_robust
    eval_robust.main()
