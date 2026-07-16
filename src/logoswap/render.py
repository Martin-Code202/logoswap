"""Render one Job: erase the outgoing marks, place the new brand, finish, save.

This is the only render path in the product -- the CLI, the batch runner and the
web UI all build a Job and call render_job(), so a fix lands everywhere at once.
"""
import os

import numpy as np
import cv2
from PIL import Image

from . import engine
from .engine import ANGLE_FLOOR
from .jobs import Job


def _resolve_ink(img, job, alpha_ink_aspect):
    """Forced colour, brand's own, or 'match' lifted off the outgoing marks."""
    alpha, ink, aspect = alpha_ink_aspect
    if job.ink == 'white':
        # near-white, not 255: pure 255 ink clips against the paper-white backdrop
        alpha, ink, aspect = engine.load_mark(job.logo, np.array([248, 249, 252], np.float32))
    elif isinstance(job.ink, tuple):
        alpha, ink, aspect = engine.load_mark(job.logo, np.asarray(job.ink, np.float32))
    elif job.ink == 'match' and job.marks:
        boxes = [m.box for m in job.marks]
        pads = [m.resolved_pad() for m in job.marks]
        ink = engine.lift_ink(img, ink, boxes, pads)
    return alpha, ink, aspect


def render_job(job: Job, log=lambda s: None) -> dict:
    """Run the full pipeline for one image. Returns a report dict."""
    img = np.asarray(Image.open(job.src).convert('RGB')).astype(np.float32)
    H, W, _ = img.shape

    loaded = engine.load_mark(job.logo)
    alpha, ink, aspect = _resolve_ink(img, job, loaded)

    # Raise the master scale until the smallest placed mark clears the logo's
    # legibility floor. A mark with sub-pixel strokes is not a sharpening
    # problem and no amount of tuning fixes it.
    widths = [m.width or m.box[2] for m in job.marks] + [a.width for a in job.add]
    scale = job.scale
    floor = engine.min_legible_width(alpha)
    if widths:
        while min(widths) * scale < floor:
            scale += 1
    if scale != job.scale:
        log(f'  scale raised {job.scale} -> {scale}: mark needs ~{floor}px to hold its strokes')

    # Erase each mark with ITS OWN pad -- pads are per-mark in the schema.
    cleaned = img.copy()
    for m in job.marks:
        pw, ph = m.resolved_pad()
        cleaned = engine.erase(cleaned, [m.center], pw, ph)
    for (x, y, w, h) in job.erase_only:
        cleaned = engine.erase(cleaned, [(x + w // 2, y + h // 2)], w // 2 + 6, h // 2 + 6)

    big = engine.upscale(cleaned, scale)
    fits = []

    for m in job.marks:
        cx, cy = m.center
        w = m.width or m.box[2]
        pw, ph = m.resolved_pad()
        if m.rotate:
            rx, ry, rz = m.rotate
            if rz == 'auto':
                # Solve rz PER MARK from its own baseline. rx and rz compound
                # through the projection, so rz is bisected until the rendered
                # quad's angle lands on the angle measured off the outgoing ink.
                tgt = engine.measured_angle(img, cx, cy, pw, ph)
                if tgt is None:
                    tgt = 0.0
                rz = engine.solve_rz(tgt, w, aspect, rx, ry)
                got = engine.quad_angle(engine.rotated_quad((cx, cy), w, aspect, rx, ry, rz))
                log(f'  solve_rz at {cx},{cy}: baseline {tgt:+.1f} deg -> '
                    f'rz={rz:+.1f} (renders {got:+.1f})')
            q = engine.rotated_quad((cx, cy), w, aspect, rx, ry, rz, m.persp)
            big, lw, lh = engine.place_quad(big, alpha, ink, q, scale)
            fits.append(f'3D {rx:g}/{ry:g}/{rz:g}')
        elif job.perspective == 'auto':
            q = engine.fit_quad(img, cx, cy, pw, ph, aspect)
            ang = engine.quad_angle(q) if q is not None else 0.0
            # Gate on the ANGLE alone. Baseline rotation is stable even on a
            # 50px mark; taper is not -- flat faces fit tapers down to 0.79 out
            # of noise, and honouring that would wedge a flat panel. A head-on
            # but strongly receding face is the case this misses; use rotate.
            if q is not None and abs(ang) >= ANGLE_FLOOR:
                big, lw, lh = engine.place_quad(big, alpha, ink, q, scale)
                fits.append(f'{ang:+.1f} deg')
            else:
                big, lw, lh = engine.place(big, alpha, ink, [(cx, cy)], w, scale)
                fits.append('flat')
        else:
            big, lw, lh = engine.place(big, alpha, ink, [(cx, cy)], w, scale)
            fits.append('flat (forced)')

    for a in job.add:                               # no old mark to erase
        if a.rotate:
            q = engine.rotated_quad(a.at, a.width, aspect, *a.rotate, persp=a.persp)
            big, lw, lh = engine.place_quad(big, alpha, ink, q, scale)
            fits.append(f'ADD 3D {a.rotate[0]:g}/{a.rotate[1]:g}/{a.rotate[2]:g}')
        else:
            big, lw, lh = engine.place(big, alpha, ink, [a.at], a.width, scale)
            fits.append('ADD flat')

    master = engine.finish(big, job.shadow, job.grade)

    written = []
    if job.sizes:
        out_dir = job.out or '.'
        stem = os.path.splitext(os.path.basename(job.src))[0]
        written = engine.export(master, out_dir, stem, job.sizes)
    else:
        # keep_size: deliver at the source dimensions -- supersampled down from
        # the master, plus a light unsharp to survive the resize.
        out = Image.fromarray(master).resize((W, H), Image.LANCZOS)
        arr = np.asarray(out).astype(np.float32)
        arr = np.clip(arr + 0.28 * (arr - cv2.GaussianBlur(arr, (0, 0), 0.9)), 0, 255)
        dst = job.out or _default_out(job.src)
        os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
        Image.fromarray(arr.astype(np.uint8)).save(dst, quality=95, subsampling=0)
        written = [dst]

    return dict(
        id=job.id, src=job.src, out=written, size=[W, H], scale=scale,
        ink=job.ink if isinstance(job.ink, str) else list(job.ink),
        ink_rgb=ink.round().astype(int).tolist(),
        shadow=job.shadow, grade=job.grade,
        marks=[list(m.box) for m in job.marks],
        add=[[*a.at, a.width] for a in job.add],
        fit=', '.join(fits),
    )


def _default_out(src):
    root, ext = os.path.splitext(src)
    return f'{root}_rebranded{ext or ".png"}'
