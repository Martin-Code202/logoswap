import numpy as np
import pytest
from PIL import Image

from logoswap import engine
from tests.conftest import MARK_X, MARK_Y, MARK_W, MARK_H

CX, CY = MARK_X + MARK_W // 2, MARK_Y + MARK_H // 2


def test_load_mark_keys_white_background(logo_png):
    alpha, ink, aspect = engine.load_mark(logo_png)
    assert (alpha > 0.5).any()
    assert 1.5 < aspect < 4          # 46x20 ink box
    assert ink.mean() < 60           # near-black ink picked up


def test_load_mark_blank_raises(tmp_path):
    p = tmp_path / 'blank.png'
    Image.fromarray(np.full((30, 60, 3), 255, np.uint8)).save(p)
    with pytest.raises(engine.EngineError):
        engine.load_mark(str(p))


def test_detect_finds_wordmark(product_img):
    hits = engine.detect(product_img)                # whole image, no band
    boxes = [(h['x'], h['y'], h['w'], h['h']) for h in hits]
    assert any(abs(x - MARK_X) <= 3 and abs(y - MARK_Y) <= 3 and
               abs(w - MARK_W) <= 6 and abs(h - MARK_H) <= 4
               for (x, y, w, h) in boxes), boxes


def test_detect_band_restricts(product_img):
    assert engine.detect(product_img, band=(10, 60)) == []


def test_ink_mask_lifts_dark_on_light(product_img):
    m, _ = engine.ink_mask(product_img, CX, CY, 30, 12)
    assert m is not None and m.sum() > 100


def test_erase_removes_ink(product_img):
    cleaned = engine.erase(product_img.copy(), [(CX, CY)], 30, 12)
    m, _ = engine.ink_mask(cleaned, CX, CY, 30, 12)
    before, _ = engine.ink_mask(product_img, CX, CY, 30, 12)
    assert m is None or m.sum() < before.sum() * 0.10
    # untouched corner of the panel stays byte-identical
    assert np.array_equal(cleaned[15:40, 15:40], product_img[15:40, 15:40])


def test_solve_rz_roundtrip():
    rx, ry, rz_true, width, aspect = 60.0, 0.0, 25.0, 50, 2.3
    target = engine.quad_angle(engine.rotated_quad((0, 0), width, aspect, rx, ry, rz_true))
    solved = engine.solve_rz(target, width, aspect, rx, ry)
    assert abs(solved - rz_true) < 0.5


def test_rotated_quad_foreshortens():
    flat = engine.rotated_quad((0, 0), 100, 2.0, 0, 0, 0)
    tilt = engine.rotated_quad((0, 0), 100, 2.0, 70, 0, 0)
    h = lambda q: (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    # cos(70 deg) ~ 0.34: the tilted mark must be squashed to about a third
    assert h(tilt) < h(flat) * 0.5


def test_lift_ink_never_dims_and_never_clips(product_img):
    navy = np.array([24, 30, 87], np.float32)
    lifted = engine.lift_ink(product_img, navy,
                             [(MARK_X, MARK_Y, MARK_W, MARK_H)], [(30, 12)])
    assert lifted.mean() >= navy.mean()              # 'match' rescues, never dims
    assert lifted.max() <= 245.0 + 1e-3              # no channel clips


def test_min_legible_width_positive(logo_png):
    alpha, _, _ = engine.load_mark(logo_png)
    assert engine.min_legible_width(alpha) > 0
