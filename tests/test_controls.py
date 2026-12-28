"""The two border controls must differ from "shift" only in the way they are meant to."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from perturb import ALL_PERTURBATIONS, CONTROLS, Perturber  # noqa: E402

RNG = np.random.default_rng(0)
IMG = RNG.integers(1, 256, (3, 128, 256), dtype=np.uint8)  # no black pixels
SEGM = RNG.integers(0, 9, (128, 256)).astype(np.int32)


@pytest.mark.parametrize("sev", [1, 2, 3])
def test_controls(sev):
    dx = [0, 4, 8, 16][sev]
    dy = dx // 2
    shift, seg = Perturber("shift", sev).apply_to_view(IMG, SEGM, b"k")
    edge, seg_edge = Perturber("shiftedge", sev).apply_to_view(IMG, SEGM, b"k")
    border, seg_border = Perturber("border", sev).apply_to_view(IMG, SEGM, b"k")
    # shiftedge: same moved picture and same segmentation as shift, no black strips
    assert np.array_equal(edge[:, dy:, dx:], shift[:, dy:, dx:])
    assert np.array_equal(edge[:, dy:, dx:], IMG[:, :128 - dy, :256 - dx])
    assert np.array_equal(seg, seg_edge) and edge.min() > 0
    # border: same black strips as shift, picture and segmentation untouched
    assert np.array_equal(border == 0, shift == 0)
    assert np.array_equal(border[:, dy:, dx:], IMG[:, dy:, dx:]) and np.array_equal(seg_border, SEGM)
    # coordinates are mapped back for shiftedge exactly as for shift, and not at all for border
    a, b = (Perturber(n, sev).transform_for(256, 128) for n in ("shift", "shiftedge"))
    assert a.inverse(100, 60) == b.inverse(100, 60)
    assert Perturber("border", sev).transform_for(256, 128) is None


def test_main_sweep_unchanged():
    assert len(ALL_PERTURBATIONS) == 7 and not set(CONTROLS) & set(ALL_PERTURBATIONS)
