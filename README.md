# How robust is LLaRA to a worse camera image?

[LLaRA](https://github.com/LostXine/LLaRA) (Li et al., ICLR 2025) turns a 7B vision-language model into a
robot policy: it looks at a picture and answers in text, "pick up the object at (0.72, 0.59) and drop it at
(0.50, 0.51)". Those numbers are positions **in the image**, so what happens when the image gets dark, blurry,
noisy, cluttered, or the camera is bumped?

This is an independent student project. It runs the authors' released model, without any training, in the
VIMA-Bench **simulator** (no real robot), on one 8 GB gaming GPU.

**Short answer: moving the camera hurts it far more than making the picture look worse.** Shifting the image by
8 pixels right and 4 down (of 256 x 128) cut success from 89% to 48%. Dimming it to 30% brightness made no
measurable difference.

<img src="results/analysis/overview.png" width="560" alt="Success at the strongest setting: shifted 45%, rotated 55%, blur 80%, noise 80%, dim light 89%, extra objects 91%, low contrast 92%, against 89% with a normal camera">

## Results

65 episodes per condition (13 tasks x 5 scenes), VIMA-Bench level L1, prompt mode `hso`, model in 4-bit.
Bold = clearly below clean (exact McNemar test on matched scenes, p < 0.001).

| Perturbation | Mild | Medium | Strong |
|---|---|---|---|
| none (clean) | 58/65 (89%) | | |
| shift | **42/65 (65%)** | **31/65 (48%)** | **29/65 (45%)** |
| rotate | 51/65 (78%) | **38/65 (58%)** | **36/65 (55%)** |
| blur | 59/65 (91%) | 59/65 (91%) | 52/65 (80%) |
| noise | 60/65 (92%) | 56/65 (86%) | 52/65 (80%) |
| brightness | 58/65 (89%) | 57/65 (88%) | 58/65 (89%) |
| contrast | 56/65 (86%) | 58/65 (89%) | 60/65 (92%) |
| distractors | 58/65 (89%) | 59/65 (91%) | 59/65 (91%) |

![success rate vs severity](results/analysis/robustness.png)

The plot also shows `hsd`, a second prompt mode, for shift and rotate only. It's explained below.

- **Baseline check:** the authors' released results solve 59/65 of these same episodes, so 4-bit loading shows
  no clear loss here.
- **Shift and rotate:** strong shift lost 29 scenes that clean solved and gained none. Mild rotation (lost 10,
  gained 3) isn't conclusive.
- **Strong blur and strong noise** both fell to 52/65 (lost 8, gained 2 each). That's suggestive, not conclusive.
- **Brightness, contrast and distractors** show no clear effect at these strengths.
- With 65 episodes, the 95% interval around 89% is about 79% to 95%, so gaps of a few episodes are noise.

Scene-by-scene numbers are in [`results/analysis/paired.csv`](results/analysis/paired.csv).

### Is it the black border?

Shifting the picture leaves black strips on two sides, so the strips could be the problem instead of the movement.
Two controls separate them (successes out of 65, clean = 58):

| Test | Mild | Medium | Strong |
|---|---|---|---|
| Shift, black strips | 42 | 31 | 29 |
| Same shift, strips filled with the image's edge pixels | 48 | 34 | 29 |
| Black strips only, picture not moved | not run | not run | 57 |

The strips aren't the main cause: alone they changed almost nothing, and filling them in didn't bring success back.
Mild shift did slightly better without them (48 against 42), but that gap could be chance (p = 0.11). Only shift was
tested this way, not rotate.

### How does it fail?

I replayed every shift and rotate failure on a scene that clean solved, and labeled the first step that went wrong
from the object positions in the simulator. The labels are automatic, not made by hand.

| First thing that went wrong | Shift (75) | Rotate (57) |
|---|---|---|
| Missed the pick | 52 | 24 |
| Right object, wrong place | 23 | 29 |
| Wrong object | 0 | 3 |
| Other | 0 | 1 |

It nearly always goes for the right object and gets the **position** wrong. The picture moves right, and in 74 of the
75 shift failures the first pick landed to the left of the clean run's pick. That's what you'd see if the answers
don't fully follow the picture. The model may have partly learned where things usually are in the training camera's
view, but that is still a hypothesis.

"Wrong place" is approximate, because each step is compared with the same step of the clean run. As a control, the
same rules found no fault in 40 of 41 successful clean runs. Labels are in
[`results/analysis/failure_types.csv`](results/analysis/failure_types.csv).

### Does it matter who reads the reference pictures?

Instructions contain reference pictures. In `hso` the simulator describes them in text; in `hsd` the model reads them
itself. Successes out of 65:

| Mode | Clean | Shift 1 / 2 / 3 | Rotate 1 / 2 / 3 |
|---|---|---|---|
| `hso` | 58 | 42 / 31 / 29 | 51 / 38 / 36 |
| `hsd` (with the fix below) | 57 | 44 / 28 / 28 | 50 / 38 / 39 |

No condition differs clearly between the modes (all p > 0.4), although 65 scenes could miss a small gap. I expected
`hsd` to drop more (H2 in the research plan), and these results don't support that.

**A bug that affects `hsd`.** One line in LLaRA's `eval/vima_utils.py` is meant to strip `<scene>` tags, but it also
deletes the last object from every scene description. It affects 25 of these 65 scenes. Without the fix, clean `hsd`
scores 43/65 instead of 57/65. The one-line fix is in [`llara_scene_fix.patch`](llara_scene_fix.patch), and
`setup_wsl.sh` applies it. `hso` isn't affected. In the `hsd` files here, those 25 scenes were run with the fix. The
other 40 come from an earlier run, because they never reach that line.

**Still to do:** the other five perturbations in `hsd`, and more episodes for blur and noise.

## What the data looks like

There is no training data here. Each data point is one simulated episode:

1. **Scene:** the simulator builds a tabletop scene from a seed and gives a 256 x 128 camera image.
2. **Perturbation:** the image is changed on its way into the model. The simulator itself is untouched.
3. **Model input:** the image plus an instruction in text.
4. **Model output:** text with pick and place coordinates and a rotation, which becomes the robot's action.
5. **Outcome:** VIMA-Bench checks whether the task succeeded, within 8 steps.

See [`examples/`](examples/) for complete examples with images, and [`results/`](results/) for the text the
model read and wrote in every finished episode. The model comes from
[Hugging Face](https://huggingface.co/variante/llava-1.5-7b-llara-D-inBC-Aux-B-VIMA-80k) and isn't copied here.

![all perturbations](perturbation_preview_vima.png)

## How it works

- Seven perturbations at three strengths: brightness, contrast, blur, noise, distractors, shift, rotate
  (exact values are in [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md)).
- The same seeds are used everywhere, so every condition sees the same 65 scenes.
- **Shift and rotate** move the picture. The model's answer is mapped back to the true camera frame before the
  robot moves, so failures aren't caused by the coordinate conversion.
- **`hso` and `hsd`:** instructions contain reference pictures ("put *this* into *that*"). In `hso` the
  simulator describes those pictures in text; in `hsd` the model reads them itself. In both, the model has to
  find the objects in the camera image on its own.
- **Pipeline check:** a stand-in "perfect model" gets 63 to 64 of 65 under every strongest perturbation, which
  shows the perturbation code itself doesn't break episodes.

## Limitations

- Simulation only, one model, one benchmark level so far, five scenes per task.
- 4-bit weights, while the paper used fp16.
- Shift and rotate leave black borders. The controls above cover shift but not rotate. Strong ones can also push
  an object partly out of view.
- Distractors are flat colored shapes, not realistic objects.

## Run it

Needs Linux or WSL2, an NVIDIA GPU with 8 GB or more, Miniconda and about 40 GB of disk. The setup script
targets RTX 50-series cards.

```bash
git clone https://github.com/Damon1o/LLaRA-Robustness ~/LLaRA-Robustness
bash ~/LLaRA-Robustness/setup_wsl.sh
conda activate llara && cd ~/llara-work/LLaRA/eval
M=../checkpoints/llava-1.5-7b-llara-D-inBC-Aux-B-VIMA-80k
python run_sweep.py --model-path $M --only clean        # baseline, about 12 min on an RTX 5060
python run_sweep.py --model-path $M                     # all 22 conditions, restartable
python ~/LLaRA-Robustness/analyze.py --results ../results --out analysis
python ~/LLaRA-Robustness/compare_to_clean.py --results ../results --out analysis/paired.csv

# the hsd comparison and the black-border controls
python run_sweep.py --model-path $M --prompt-modes hsd --perturbs shift,rotate
python run_sweep.py --model-path $M --perturbs shiftedge,border
```

The model peaks at about 7.9 GB of GPU memory in total, so close other GPU apps. Tests that need no GPU:
`python -m pytest tests -q`.

| File | Purpose |
|---|---|
| `perturb.py` | The perturbations and the wrapper around LLaRA's query function |
| `eval_robust.py`, `run_sweep.py` | Run one condition, or all of them |
| `analyze.py` | Table and plots with 95% Wilson intervals |
| `compare_to_clean.py` | Scene-by-scene comparison with the clean run, with exact tests |
| `make_examples.py` | Rebuilds the images behind saved episodes |
| `replay_failures.py`, `auto_label.py` | Replay failed episodes without the model, then label what went wrong |
| `run_logged.py` | `eval_robust.py`, but also saves the model's raw answers |
| `llara_scene_fix.patch` | One-line fix for LLaRA's `hsd` mode |
| `pipeline_check.py` | The "perfect model" check |

## Credits

- **LLaRA** (model and evaluation code): Li et al., *LLaRA: Supercharging Robot Learning Data for
  Vision-Language Policy*, ICLR 2025, Apache 2.0.
- **VIMA-Bench** (simulator, tasks and the scenes shown here): Jiang et al., MIT License.
- Not affiliated with or endorsed by either team. Code was written with help from an AI assistant (Claude).

Licensed under Apache 2.0.
