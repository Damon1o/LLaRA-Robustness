"""
Visual perturbations for testing LLaRA's robustness.

All images follow the VIMA-Bench convention: uint8 arrays shaped (3, H, W)
(channels first). Front-camera images are 128 x 256 (H x W).
Segmentation maps are int arrays shaped (H, W).

Two kinds of perturbation:
  * photometric  - change how pixels look (brightness, contrast, blur, noise,
                   distractor shapes). Object positions do not move.
  * geometric    - move the picture (shift, rotate). Object positions in the
                   image move, so the model's predicted coordinates must be
                   mapped back to the original camera frame before the robot
                   acts. This simulates a camera that was bumped but is still
                   calibrated, so we test the model, not the calibration.

Severity 0 is always the clean, unperturbed baseline.
"""

from __future__ import annotations

import copy
import math
import re
import zlib

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

# Severity levels for each perturbation. Index = severity (0 = clean).
LEVELS = {
    "brightness": [1.0, 0.7, 0.5, 0.3],   # multiply brightness (darker)
    "contrast":   [1.0, 0.7, 0.5, 0.3],   # multiply contrast
    "blur":       [0.0, 1.0, 2.0, 3.0],   # Gaussian blur radius, pixels
    "noise":      [0, 10, 20, 40],        # Gaussian noise std, 0-255 scale
    "distractors": [0, 1, 2, 4],          # extra fake objects drawn in the scene
    "shift":      [0, 4, 8, 16],          # translate image right/down, pixels
    "rotate":     [0.0, 5.0, 10.0, 20.0], # rotate about image center, degrees
}
ALL_PERTURBATIONS = list(LEVELS)

# Controls for the black strips that "shift" leaves on the left and top. Not part of the main sweep.
#   shiftedge  same shift, but the strips repeat the image's edge pixels instead of being black
#   border     same black strips, but the picture does not move
CONTROLS = ["shiftedge", "border"]
LEVELS.update({name: LEVELS["shift"] for name in CONTROLS})

PHOTOMETRIC = {"brightness", "contrast", "blur", "noise", "distractors", "border"}
GEOMETRIC = {"shift", "rotate", "shiftedge"}

# Colors similar to VIMA-Bench objects, used for distractors.
DISTRACTOR_COLORS = [
    (220, 40, 40), (40, 160, 60), (40, 80, 220), (230, 200, 40),
    (160, 60, 200), (240, 140, 40), (60, 200, 200), (200, 200, 200),
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _to_pil(img_chw: np.ndarray) -> Image.Image:
    return Image.fromarray(np.moveaxis(img_chw, 0, -1).astype(np.uint8))


def _to_chw(img: Image.Image) -> np.ndarray:
    return np.moveaxis(np.asarray(img, dtype=np.uint8), -1, 0).copy()


def _background_id(segm: np.ndarray) -> int:
    """Most common segmentation id = table/background."""
    vals, counts = np.unique(segm, return_counts=True)
    return int(vals[np.argmax(counts)])


class GeometricTransform:
    """Forward map p' = R(theta) (p - c) + c + t, in pixel coordinates (x, y)."""

    def __init__(self, width: int, height: int, dx: float = 0.0, dy: float = 0.0,
                 degrees: float = 0.0):
        self.w, self.h = width, height
        self.cx, self.cy = width / 2.0, height / 2.0
        self.dx, self.dy = dx, dy
        th = math.radians(degrees)
        # Image y points down, so this matrix rotates clockwise on screen
        # for positive degrees.
        self.A = np.array([[math.cos(th), -math.sin(th)],
                           [math.sin(th), math.cos(th)]])
        self.A_inv = self.A.T

    def forward(self, x: float, y: float) -> tuple[float, float]:
        v = self.A @ np.array([x - self.cx, y - self.cy])
        return v[0] + self.cx + self.dx, v[1] + self.cy + self.dy

    def inverse(self, x: float, y: float) -> tuple[float, float]:
        v = self.A_inv @ np.array([x - self.cx - self.dx, y - self.cy - self.dy])
        return v[0] + self.cx, v[1] + self.cy

    def _pil_coeffs(self):
        # PIL wants the inverse map: output pixel -> input pixel.
        # input = A_inv @ (out - c - t) + c
        a, b = self.A_inv[0]
        d, e = self.A_inv[1]
        ox, oy = self.cx + self.dx, self.cy + self.dy
        c = self.cx - a * ox - b * oy
        f = self.cy - d * ox - e * oy
        return (a, b, c, d, e, f)

    def warp_image(self, img_chw: np.ndarray, fill=(0, 0, 0)) -> np.ndarray:
        pil = _to_pil(img_chw)
        out = pil.transform(pil.size, Image.AFFINE, self._pil_coeffs(),
                            resample=Image.BILINEAR, fillcolor=fill)
        return _to_chw(out)

    def warp_segm(self, segm: np.ndarray) -> np.ndarray:
        bg = _background_id(segm)
        # Segmentation ids can exceed 255, so use a 32-bit integer image.
        pil = Image.fromarray(segm.astype(np.int32), mode="I")
        out = pil.transform(pil.size, Image.AFFINE, self._pil_coeffs(),
                            resample=Image.NEAREST, fillcolor=bg)
        return np.asarray(out).astype(segm.dtype)


# ---------------------------------------------------------------------------
# main class
# ---------------------------------------------------------------------------

class Perturber:
    """Applies one perturbation at one severity to VIMA observations."""

    def __init__(self, name: str = "none", severity: int = 0, base_seed: int = 0):
        if name != "none" and name not in LEVELS:
            raise ValueError(f"Unknown perturbation '{name}'. Choose from {ALL_PERTURBATIONS}")
        self.name = name
        self.severity = severity
        self.base_seed = base_seed
        self.value = 0 if name == "none" else LEVELS[name][severity]

    @property
    def active(self) -> bool:
        return self.name != "none" and self.severity > 0

    @property
    def geometric(self) -> bool:
        return self.active and self.name in GEOMETRIC

    def transform_for(self, width: int, height: int) -> GeometricTransform | None:
        if not self.geometric:
            return None
        if self.name in ("shift", "shiftedge"):
            return GeometricTransform(width, height, dx=self.value, dy=self.value / 2)
        return GeometricTransform(width, height, degrees=self.value)

    # -- photometric -------------------------------------------------------

    def _rng(self, key: bytes) -> np.random.Generator:
        # Same episode -> same random draws, so distractors stay put across steps.
        return np.random.default_rng(zlib.crc32(key) ^ self.base_seed)

    def photometric(self, img_chw: np.ndarray, rng_key: bytes = b"",
                    segm: np.ndarray | None = None) -> np.ndarray:
        if not self.active or self.name not in PHOTOMETRIC:
            return img_chw
        if self.name == "brightness":
            return _to_chw(ImageEnhance.Brightness(_to_pil(img_chw)).enhance(self.value))
        if self.name == "contrast":
            return _to_chw(ImageEnhance.Contrast(_to_pil(img_chw)).enhance(self.value))
        if self.name == "blur":
            return _to_chw(_to_pil(img_chw).filter(ImageFilter.GaussianBlur(self.value)))
        if self.name == "noise":
            rng = self._rng(rng_key + img_chw.tobytes()[:4096])
            noisy = img_chw.astype(np.float32) + rng.normal(0, self.value, img_chw.shape)
            return np.clip(noisy, 0, 255).astype(np.uint8)
        if self.name == "border":
            out = img_chw.copy()
            out[:, :, :self.value] = 0
            out[:, :self.value // 2, :] = 0
            return out
        if self.name == "distractors":
            return self._add_distractors(img_chw, int(self.value), self._rng(rng_key), segm)
        return img_chw

    @staticmethod
    def _add_distractors(img_chw, n, rng, segm=None):
        """Draw n solid shapes in free table space (avoiding real objects)."""
        from PIL import ImageDraw
        pil = _to_pil(img_chw)
        draw = ImageDraw.Draw(pil)
        _, h, w = img_chw.shape
        free = None
        if segm is not None:
            free = segm == _background_id(segm)
        placed = 0
        for _ in range(200):  # attempts
            if placed >= n:
                break
            s = int(rng.integers(10, 18))
            x0 = int(rng.integers(0, w - s))
            y0 = int(rng.integers(h // 4, h - s))  # stay roughly on the table
            if free is not None and not free[y0:y0 + s, x0:x0 + s].all():
                continue
            color = DISTRACTOR_COLORS[int(rng.integers(len(DISTRACTOR_COLORS)))]
            if rng.random() < 0.5:
                draw.rectangle([x0, y0, x0 + s, y0 + s], fill=color)
            else:
                draw.ellipse([x0, y0, x0 + s, y0 + s], fill=color)
            if free is not None:
                free[y0:y0 + s, x0:x0 + s] = False
            placed += 1
        return _to_chw(pil)

    # -- whole observation -------------------------------------------------

    def apply_to_view(self, rgb: np.ndarray, segm: np.ndarray | None, rng_key: bytes):
        """Return (new_rgb, new_segm) for one camera view."""
        if not self.active:
            return rgb, segm
        if self.geometric:
            _, h, w = rgb.shape
            tf = self.transform_for(w, h)
            # Areas that move into view from outside the original frame are black.
            new_rgb = tf.warp_image(rgb, fill=(0, 0, 0))
            if self.name == "shiftedge":
                dx, dy = self.value, self.value // 2
                new_rgb = np.pad(rgb, ((0, 0), (dy, 0), (dx, 0)), mode="edge")[:, :h, :w]
            new_segm = tf.warp_segm(segm) if segm is not None else None
            return new_rgb, new_segm
        return self.photometric(rgb, rng_key, segm), segm


# ---------------------------------------------------------------------------
# wrapping LLaRA's query / parse functions
# ---------------------------------------------------------------------------

_POINT_RE = re.compile(r"\(\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\)")
IMG_W, IMG_H = 256, 128  # VIMA front camera; matches parse_coordinate in vima_utils


def _perturb_view_dict(view: dict, perturber: Perturber, key: bytes, obs_mode: bool) -> dict:
    """Perturb the 'front' camera of an obs or a prompt asset (deep-copied)."""
    view = copy.deepcopy(view)
    rgb = view["rgb"]["front"]
    segm = None
    if "segm" in view and isinstance(view["segm"], dict) and "front" in view["segm"]:
        segm = np.asarray(view["segm"]["front"])
    new_rgb, new_segm = perturber.apply_to_view(np.asarray(rgb), segm, key)
    view["rgb"]["front"] = new_rgb
    if new_segm is not None and perturber.geometric:
        view["segm"]["front"] = new_segm
    return view


def unwarp_point_str(point_str: str, tf: GeometricTransform | None) -> str:
    """Map an '(x, y)' normalized point from the perturbed frame back to the original."""
    if tf is None:
        return point_str
    m = _POINT_RE.search(point_str)
    if not m:
        return point_str
    x, y = float(m.group(1)) * IMG_W, float(m.group(2)) * IMG_H
    ox, oy = tf.inverse(x, y)
    return f"({ox / IMG_W:.3f}, {oy / IMG_H:.3f})"


# Same pixel <-> world mapping as pos2pix_front / pix2pos_front in LLaRA's
# vima_utils.py, without the clipping (so it can be inverted exactly).
def _world_to_pix(i: float, j: float) -> tuple[float, float]:
    return (j + 0.5) * 251 + 3, (i - 0.25) * 178 + 34


def _pix_to_world(px: float, py: float) -> tuple[float, float]:
    return (py - 34) / 178 + 0.25, (px - 3) / 251 - 0.5


def _warp_action_hist(action_hist, tf: GeometricTransform):
    """
    LLaRA writes earlier actions into the prompt as image coordinates. When the
    camera view moves, those coordinates must move with it, or the history
    would disagree with the picture.
    """
    out = []
    for act in action_hist:
        act = dict(act)
        for k in ("pose0_position", "pose1_position"):
            if k in act:
                pos = np.asarray(act[k], dtype=np.float32).copy()
                px, py = _world_to_pix(float(pos[0]), float(pos[1]))
                qx, qy = tf.forward(px, py)
                pos[0], pos[1] = _pix_to_world(qx, qy)
                act[k] = pos
        out.append(act)
    return out


def wrap_query(query_fn, perturber: Perturber):
    """
    Wrap LLaRA's query_bc so the model sees perturbed images.

    For geometric perturbations, predicted pick/place points are mapped back
    to the original camera frame (rotation angles are relative, so they are
    left unchanged).
    """
    def wrapped(tokenizer, model, image_processor, prompt, prompt_mode,
                prompt_assets, action_hist, obs, detector, prompt_id):
        if not perturber.active:
            return query_fn(tokenizer, model, image_processor, prompt, prompt_mode,
                            prompt_assets, action_hist, obs, detector, prompt_id)

        # Episode-level key: the prompt text is fixed for an episode.
        key = prompt.encode("utf-8")
        p_obs = _perturb_view_dict(obs, perturber, key + b"obs", obs_mode=True)
        p_assets = {}
        for name, asset in (prompt_assets or {}).items():
            try:
                p_assets[name] = _perturb_view_dict(asset, perturber,
                                                    key + name.encode(), obs_mode=False)
            except (KeyError, TypeError):
                p_assets[name] = asset

        tf = perturber.transform_for(IMG_W, IMG_H)
        hist = _warp_action_hist(action_hist, tf) if tf is not None else action_hist

        parsed, prompt_txt, answer = query_fn(
            tokenizer, model, image_processor, prompt, prompt_mode,
            p_assets, hist, p_obs, detector, prompt_id)

        if tf is not None:
            parsed = [[unwarp_point_str(a[0], tf), unwarp_point_str(a[1], tf)] + list(a[2:])
                      if len(a) >= 2 else a for a in parsed]
        return parsed, prompt_txt, answer

    return wrapped
