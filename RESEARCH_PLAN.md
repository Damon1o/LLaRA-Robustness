# Research plan: How robust is LLaRA to visual changes?

## Background

LLaRA (Li et al., ICLR 2025; Michael Ryoo's group at Stony Brook) turns a
vision-language model (LLaVA-1.5-7B) into a robot policy. Robot demonstrations
are rewritten as chat-style instructions, and the model answers with **image
coordinates**: "pick up the object at (0.41, 0.62) and drop it at (0.70, 0.55)".

Answering in pixel coordinates makes the method simple and data-efficient. It
may also make it fragile: if the picture looks different from training (a bumped
camera, dim lighting, clutter), the model might point at the wrong place.

## Purpose

Measure how much LLaRA's success rate drops under realistic visual changes,
find out which kinds of change hurt most, and explain the failures.

## Use case

A home, warehouse or lab robot rarely sees exactly the training view. Lighting
changes through the day, tables get cluttered and cameras get knocked. Before
anyone builds on a coordinate-based policy like LLaRA, they need to know which
changes it tolerates and which break it, so they know where to spend effort on
extra data, augmentation or recalibration.

## Research questions

1. **RQ1:** How does success rate change as each perturbation gets stronger?
2. **RQ2:** Does it matter who reads the instruction's reference pictures? VIMA instructions
   contain pictures ("put *this* into *that*"), which LLaRA turns into text with object boxes.
   Compare `hso` (the simulator supplies those boxes) with `hsd` (the model reads the reference
   pictures itself, and those are perturbed too). In **both** modes the model must find the
   objects in the live camera image by itself.
3. **RQ3:** When it fails, how does it fail? (wrong object picked, right object
   but offset point, unparseable answer)

## Hypotheses

- **H1:** Geometric changes (shift, rotate) hurt more than photometric ones
  (brightness, contrast), because the output is a location in the image.
- **H2:** `hsd` degrades more than `hso`, because it has two chances to misread a perturbed
  picture (reference and camera) instead of one. The gap should be largest on tasks whose
  reference picture shows a goal layout, such as `rearrange`.
  *(Reworded 2026-12-27, before any `hsd` run: the first version wrongly said `hso` gives the
  model object positions in the camera image.)*
- **H3:** Distractors mainly cause "picked the wrong object" failures, not offset errors.

## Method

- **Model:** the released checkpoint `llava-1.5-7b-llara-D-inBC-Aux-B-VIMA-80k`, loaded in 4-bit
  to fit an 8 GB RTX 5060. No training. The clean baseline is compared with the paper's
  fp16 number to measure any effect of 4-bit loading.
- **Benchmark:** VIMA-Bench simulation, level L1 (placement generalization) first.
- **Perturbations** (severity 0 = clean, then 1-3):

| Perturbation | Severity 1 | Severity 2 | Severity 3 | What it simulates |
|---|---|---|---|---|
| brightness | ×0.7 | ×0.5 | ×0.3 | dim room, evening |
| contrast | ×0.7 | ×0.5 | ×0.3 | glare, washed-out camera |
| blur | r=1 px | 2 px | 3 px | out of focus, motion |
| noise | σ=10 | 20 | 40 | cheap sensor, low light |
| distractors | 1 | 2 | 4 | clutter on the table |
| shift | 4 px | 8 px | 16 px | camera nudged |
| rotate | 5° | 10° | 20° | camera mount twisted |

- **Geometric perturbations are calibration-corrected:** the model sees the
  moved image, and its answer is mapped back to the true camera frame before
  the robot moves. So a failure is not caused by the coordinate conversion. It can still have
  two causes: the model was confused, or a strong shift/rotate moved an object partly out of view.
- **Episodes:** start with 5 per task (paper used 20). Add more to conditions
  that look interesting.

## Measurements

- Task success rate per condition, with 95% Wilson confidence intervals
- Drop from clean baseline (percentage points)
- For failures: hand-label ~20 per condition from the saved model answers
  (`lm_answer_hist` in the results JSON) as wrong object / offset / bad format

## Extension (if time allows)

Fine-tune with LoRA (one 24 GB GPU, per the LLaRA README) on training data
with random brightness/shift augmentation, or add a 7th auxiliary task such as
"find the object after the camera moved", and test whether robustness recovers.

## Risks

- **Compute.** fp16 inference needs about 24 GB. Plan: run in 4-bit on the 8 GB RTX 5060.
  If 4-bit noticeably lowers the clean baseline, either rent a 24 GB cloud GPU for a few
  hours to rerun in fp16, or treat the 4-bit vs fp16 gap as a small extra finding.
- **Setup on Windows.** VIMA-Bench and flash-attention are Linux-first. Use WSL2
  (Ubuntu) or a cloud Linux machine.
- **Small samples.** Confidence intervals will be wide. Report them honestly.
- **Distractors look fake.** They are flat colored shapes, unlike VIMA's textured 3D
  objects (see `perturbation_preview_vima.png`), so the model may ignore them easily.
  If they barely matter, an upgrade is to paste real object crops from other VIMA
  scenes, or to spawn extra objects in the simulator itself.

## Timeline (about 7 weeks)

| Week | Goal |
|---|---|
| 1 | Read the paper; run setup_wsl.sh; get one clean episode running in 4-bit |
| 2 | Reproduce the clean L1 baseline; compare it to the paper's number |
| 3-4 | Run the sweep for `hso`, then `hsd` |
| 5 | Analyze; label failure types; make figures |
| 6 | Extension or extra episodes on interesting conditions |
| 7 | Write-up (4-6 pages) |
