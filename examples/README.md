# Data examples

Real episodes from this study. The images were rebuilt from each scene's seed with `make_examples.py`.

| Folder | What it shows |
|---|---|
| `clean__visual_manipulation__200001` | Sharp image, one step, success |
| `blur-s3__visual_manipulation__200001` | Same scene with strong blur: the model picks the wrong letter |
| `clean__pick_in_order_then_restore__200000` | Normal camera, three steps, success |
| `shift-s2__pick_in_order_then_restore__200000` | Same scene, picture shifted 8 px right and 4 px down: failure. The answer's x values don't move with the picture |
| `clean__rearrange__200000` | A three-step task whose reference picture shows the goal layout |

In each folder:
- `camera.png`: the image the model saw at step 1, after any perturbation
- `reference_*.png`: pictures that belong to the instruction. In `hso` mode the model doesn't see these; it gets
  a text description of them instead
- `annotated.png`: step 1 of the answer drawn on the camera image (red circle = pick, cyan cross = place)
- `example.json`: the full text in and out, and the outcome

## One episode, start to finish

**Instruction:** `Put the {dragged_obj_1} into the {base_obj}.`

**What the model reads** (shortened), together with `camera.png`:

> Put the rainbow letter A at (0.500, 0.594) into the yellow and blue stripe bowl at (0.457, 0.531).

Those coordinates describe the *reference pictures*, not the scene. In the scene the "A" is somewhere else, and
the model has to find it.

| | Model's answer | Result |
|---|---|---|
| Sharp | Pick up the rainbow letter A at (0.723, 0.586), rotate -115 degrees, drop it at (0.500, 0.508) | Success |
| Strong blur | Pick up the rainbow letter A at (0.281, 0.656), rotate 159 degrees, drop it at (0.555, 0.500) | Failure |

(0, 0) is the top left of the image and (1, 1) the bottom right. With blur the model still *says* "rainbow
letter A", but points at the other rainbow letter.
