"""
Make a picture of every perturbation at every severity, so you can check they
look reasonable before spending GPU time.

    python3 preview_perturbations.py                 # uses a made-up tabletop scene
    python3 preview_perturbations.py --image frame.png   # uses a real VIMA frame you saved

To save a real frame from VIMA-Bench, in Python:
    from vima_bench import make
    env = make("visual_manipulation", seed=0); obs = env.reset()
    from PIL import Image; import numpy as np
    Image.fromarray(np.moveaxis(obs["rgb"]["front"], 0, -1)).save("frame.png")
"""

import argparse

import numpy as np
from PIL import Image, ImageDraw

from perturb import ALL_PERTURBATIONS, LEVELS, Perturber


def synthetic_scene():
    """A rough stand-in for a VIMA front-camera frame (128 x 256)."""
    img = Image.new("RGB", (256, 128), (70, 70, 80))
    d = ImageDraw.Draw(img)
    d.polygon([(20, 30), (236, 30), (256, 128), (0, 128)], fill=(170, 150, 120))  # table
    segm = Image.new("I", (256, 128), 0)
    ds = ImageDraw.Draw(segm)
    ds.polygon([(20, 30), (236, 30), (256, 128), (0, 128)], fill=1)
    objs = [((60, 70, 82, 92), (200, 40, 40), "rect"), ((150, 55, 172, 77), (40, 90, 210), "ellipse"),
            ((190, 85, 222, 105), (60, 170, 70), "rect")]
    for i, (box, col, kind) in enumerate(objs):
        (d.rectangle if kind == "rect" else d.ellipse)(box, fill=col)
        (ds.rectangle if kind == "rect" else ds.ellipse)(box, fill=10 + i)
    return np.moveaxis(np.asarray(img), -1, 0).copy(), np.asarray(segm).astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="")
    ap.add_argument("--out", default="perturbation_preview.png")
    args = ap.parse_args()

    if args.image:
        rgb = np.moveaxis(np.asarray(Image.open(args.image).convert("RGB")), -1, 0).copy()
        segm = None
    else:
        rgb, segm = synthetic_scene()
    _, h, w = rgb.shape

    pad, label_w, head_h = 4, 90, 16
    rows = ALL_PERTURBATIONS
    sheet = Image.new("RGB", (label_w + 4 * (w + pad), head_h + len(rows) * (h + pad)), "white")
    d = ImageDraw.Draw(sheet)
    for s in range(4):
        d.text((label_w + s * (w + pad) + 4, 2), "clean" if s == 0 else f"severity {s}", fill="black")
    for r, name in enumerate(rows):
        y = head_h + r * (h + pad)
        d.text((4, y + h // 2 - 12), name, fill="black")
        d.text((4, y + h // 2), ", ".join(str(v) for v in LEVELS[name][1:]), fill=(110, 110, 110))
        for s in range(4):
            out, _ = Perturber(name, s).apply_to_view(rgb, segm, b"preview")
            sheet.paste(Image.fromarray(np.moveaxis(out, 0, -1)), (label_w + s * (w + pad), y))
    sheet.save(args.out)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
