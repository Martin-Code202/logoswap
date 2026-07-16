"""Synthetic fixtures: a grey product panel with a dark 'wordmark' of solid
bars, and a black-on-white 'logo'. Bars, not font text, so nothing depends on
which fonts a CI box has installed."""
import numpy as np
import pytest
from PIL import Image

# the outgoing wordmark: 6 bars, 4px wide, 10px tall, 4px gaps -> box 44x10
MARK_X, MARK_Y, MARK_W, MARK_H = 140, 100, 44, 10


def _bars(canvas, x0, y0, n, bar_w, gap, h, color):
    for i in range(n):
        x = x0 + i * (bar_w + gap)
        canvas[y0:y0 + h, x:x + bar_w] = color
    return canvas


@pytest.fixture(scope='session')
def product_png(tmp_path_factory):
    """320x220 white backdrop, grey panel, dark navy wordmark bars."""
    img = np.full((220, 320, 3), 255, np.uint8)
    img[10:210, 10:310] = (170, 172, 176)                       # the panel
    # mild vertical lighting gradient so the erase row-solve has work to do
    grad = np.linspace(-8, 8, 200).astype(np.int16)[:, None, None]
    img[10:210, 10:310] = np.clip(img[10:210, 10:310].astype(np.int16) + grad, 0, 255)
    _bars(img, MARK_X, MARK_Y, 6, 4, 4, MARK_H, (30, 40, 90))   # navy mark
    p = tmp_path_factory.mktemp('fixtures') / 'product.png'
    Image.fromarray(img).save(p)
    return str(p)


@pytest.fixture(scope='session')
def logo_png(tmp_path_factory):
    """Black-on-white bar logo, 46x20 ink on a 60x30 canvas."""
    img = np.full((30, 60, 3), 255, np.uint8)
    _bars(img, 7, 5, 5, 6, 4, 20, (10, 10, 10))
    p = tmp_path_factory.mktemp('fixtures') / 'logo.png'
    Image.fromarray(img).save(p)
    return str(p)


@pytest.fixture()
def product_img(product_png):
    return np.asarray(Image.open(product_png).convert('RGB')).astype(np.float32)
