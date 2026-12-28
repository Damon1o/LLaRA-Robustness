"""
Checks that run without a GPU, LLaVA or VIMA-Bench.

    python3 -m pytest tests -q
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from perturb import (ALL_PERTURBATIONS, GeometricTransform, Perturber, _pix_to_world,  # noqa: E402
                     _world_to_pix, wrap_query)

H, W = 128, 256


def make_scene(obj_xy=(180, 80), size=10):
    """Grey table with one red square object. Returns (rgb CHW, segm HW)."""
    rgb = np.full((3, H, W), 120, np.uint8)
    segm = np.zeros((H, W), np.int32)
    x, y = obj_xy
    rgb[:, y - size // 2:y + size // 2, x - size // 2:x + size // 2] = np.array([230, 20, 20])[:, None, None]
    segm[y - size // 2:y + size // 2, x - size // 2:x + size // 2] = 5
    return rgb, segm


def red_center(rgb):
    r, g, b = (rgb[i].astype(int) for i in range(3))
    mask = (r > g + 35) & (r > b + 35)
    ys, xs = np.nonzero(mask)
    return xs.mean(), ys.mean()


@pytest.mark.parametrize("dx,dy,deg", [(8, 4, 0), (0, 0, 10), (16, 8, 0), (0, 0, -20)])
def test_warp_matches_forward_map(dx, dy, deg):
    rgb, _ = make_scene()
    tf = GeometricTransform(W, H, dx=dx, dy=dy, degrees=deg)
    out = tf.warp_image(rgb, fill=(120, 120, 120))
    # Pixel centers sit at +0.5, so compare in that frame.
    ex, ey = tf.forward(180.0, 80.0)
    gx, gy = red_center(out)
    assert abs(gx - ex) < 1.5 and abs(gy - ey) < 1.5


def test_inverse_round_trip():
    tf = GeometricTransform(W, H, dx=5, dy=-3, degrees=13)
    for x, y in [(0, 0), (128, 64), (250, 120)]:
        assert np.allclose(tf.inverse(*tf.forward(x, y)), (x, y))


def test_world_pixel_round_trip():
    for i, j in [(0.3, -0.2), (0.5, 0.0), (0.7, 0.4)]:
        assert np.allclose(_pix_to_world(*_world_to_pix(i, j)), (i, j))


@pytest.mark.parametrize("name", ALL_PERTURBATIONS)
def test_every_perturbation_runs_and_keeps_shape(name):
    rgb, segm = make_scene()
    obs = {"rgb": {"front": rgb}, "segm": {"front": segm}}
    p = Perturber(name, 3)
    out_rgb, out_segm = p.apply_to_view(obs["rgb"]["front"], obs["segm"]["front"], b"k")
    assert out_rgb.shape == rgb.shape and out_rgb.dtype == np.uint8
    assert not np.array_equal(out_rgb, rgb), f"{name} at severity 3 changed nothing"
    assert out_segm.shape == segm.shape


def test_severity_zero_is_identity():
    rgb, segm = make_scene()
    for name in ALL_PERTURBATIONS:
        out, _ = Perturber(name, 0).apply_to_view(rgb, segm, b"k")
        assert np.array_equal(out, rgb)


def test_distractors_avoid_objects_and_are_stable():
    rgb, segm = make_scene()
    p = Perturber("distractors", 3)
    a = p.photometric(rgb, b"episode-1", segm)
    b = p.photometric(rgb, b"episode-1", segm)
    assert np.array_equal(a, b), "same episode should get the same distractors"
    obj = segm == 5
    assert np.array_equal(a[:, obj], rgb[:, obj]), "distractor drawn over a real object"


@pytest.mark.parametrize("name,sev", [("shift", 3), ("rotate", 3), ("rotate", 1), ("brightness", 3)])
def test_wrapped_query_end_to_end(name, sev):
    """
    A fake 'model' that points exactly at the red object in whatever image it
    is shown. After the wrapper maps its answer back, the point should land on
    the object's true position in the original camera frame.
    """
    rgb, segm = make_scene(obj_xy=(180, 80))
    obs = {"rgb": {"front": rgb}, "segm": {"front": segm}, "ee": 0}
    seen = {}

    def fake_query(tok, model, proc, prompt, mode, assets, hist, obs_in, det, pid):
        seen["obs"] = obs_in
        seen["hist"] = hist
        x, y = red_center(obs_in["rgb"]["front"])
        pt = f"({(x + 0.5) / W:.3f}, {(y + 0.5) / H:.3f})"
        return [[pt, pt, "0"]], "prompt", "answer"

    hist = [{"pose0_position": np.array([0.5, 0.0, 0], np.float32),
             "pose1_position": np.array([0.4, 0.2, 0], np.float32)}]
    wrapped = wrap_query(fake_query, Perturber(name, sev))
    parsed, _, _ = wrapped(None, None, None, "put the {dragged_obj} in the {base_obj}", "hso",
                           {}, hist, obs, None, -1)

    x_str, y_str = parsed[0][0].strip("()").split(",")
    px, py = float(x_str) * W, float(y_str) * H
    assert abs(px - 180) < 2 and abs(py - 80) < 2, (px, py)
    # The original observation must not be modified in place.
    assert np.array_equal(obs["rgb"]["front"], rgb)
    # History coordinates moved with the view for geometric perturbations.
    moved = not np.allclose(seen["hist"][0]["pose0_position"], hist[0]["pose0_position"])
    assert moved == (name in ("shift", "rotate"))
