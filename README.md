# How robust is LLaRA to a worse camera image?

[LLaRA](https://github.com/LostXine/LLaRA) (Li et al., ICLR 2025) turns a 7B vision-language model into a
robot policy: it looks at a picture and answers in text, "pick up the object at (0.72, 0.59) and drop it at
(0.50, 0.51)". Those numbers are positions **in the image**, so what happens when the image gets dark, blurry,
noisy, cluttered, or the camera is bumped?

This is an independent student project. It runs the authors' released model, without any training, in the
VIMA-Bench **simulator** (no real robot), on one 8 GB gaming GPU.

**Short answer: moving the camera hurts it far more than making the picture look worse.** Shifting the image by
just 4 pixels right and 2 down (of 256 x 128) cut success from 89% to 65%. Dimming it to 30% brightness made no measurable difference.

| Normal camera: success | Picture shifted 8 px right, 4 px down, same scene: failure |
|---|---|
| ![clean](examples/clean__pick_in_order_then_restore__200000/annotated.png) | ![shift](examples/shift-s2__pick_in_order_then_restore__200000/annotated.png) |

Red circle = where the model says to pick; cyan cross = where it says to place. The picture moved right, but the
model gave exactly the same left-right positions for its first move (0.734 and 0.488) both times.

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

- **Baseline check:** the authors' released results solve 59/65 of these same episodes, so 4-bit loading shows
  no clear loss here.
- **Shift and rotate:** strong shift lost 29 scenes that clean solved and gained none. Mild rotation (lost 10,
  gained 3) isn't conclusive.
- **Strong blur and strong noise** both fell to 52/65 (lost 8, gained 2 each). That's suggestive, not conclusive.
- **Brightness, contrast and distractors** show no clear effect at these strengths.
- With 65 episodes, the 95% interval around 89% is about 79% to 95%, so gaps of a few episodes are noise.

**A possible reason.** The model's answers don't fully follow the picture when it moves. Under medium shift, its
first pick was typically 6.5 px from where the clean run picked, but 10.5 px from where that spot had moved to. It
may have partly learned where things usually are in the training camera's view. This is a hypothesis: the failures
haven't been labeled by hand yet. Per-condition numbers are in
[`results/analysis/paired.csv`](results/analysis/paired.csv).

**Still to do:** the same sweep in `hsd` mode, failure labeling, and more episodes for blur and noise.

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
- Shift and rotate leave black borders, so the picture differs from training in more than position. Strong ones
  can also push an object partly out of view.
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
| `pipeline_check.py` | The "perfect model" check |

## Credits

- **LLaRA** (model and evaluation code): Li et al., *LLaRA: Supercharging Robot Learning Data for
  Vision-Language Policy*, ICLR 2025, Apache 2.0.
- **VIMA-Bench** (simulator, tasks and the scenes shown here): Jiang et al., MIT License.
- Not affiliated with or endorsed by either team. Code was written with help from an AI assistant (Claude).

Licensed under Apache 2.0.
