"""Core imaging engine: detect, erase, fit, place, finish.

Everything here is fully local -- numpy, OpenCV, Pillow. No image-generation
API, no key, no upload of the user's product shot to a third party.

Two core constraints this engine exists to handle:

  * A logo with thin or outlined strokes disappears below roughly 100 px of
    width. So the swap is always done on an upscaled master and the delivery
    sizes are supersampled down from it.

  * A printed mark obeys the surface it is printed on. If the face is rotated or
    receding, an axis-aligned paste reads as a sticker no matter how well it is
    shaded. So the new mark is fitted to the *outgoing* mark's own geometry --
    its baseline angle and its foreshortening -- and warped onto that quad.

The comments in this file encode review lessons that were paid for in rendered
batches. Do not strip them; do not "simplify" the robust statistics.
"""
import os

import numpy as np
import cv2
from PIL import Image


class EngineError(RuntimeError):
    """Raised when an input cannot be processed (bad logo, no ink, ...)."""


# ---------------------------------------------------------------- logo prep
def load_mark(path, ink=None, key_hi=215.0):
    """Key a white-background logo raster to alpha. Returns (alpha, rgb, aspect).

    key_hi is the luminance at and above which a pixel is considered pure
    background. It is deliberately well below 250: brand logos are routinely
    delivered as JPEG-compressed PNGs, and the mosquito ringing that hugs a bold
    stroke sits around luminance 225-250. Ramp the key from 250 and that ringing
    survives as alpha ~0.08 -- invisible at 40 px, but a visible pale rectangle
    behind the mark once it renders 1000+ px wide on the master.
    """
    raw = np.asarray(Image.open(path).convert('RGBA')).astype(np.float32)
    a_src, rgb = raw[..., 3] / 255.0, raw[..., :3]
    lum = rgb.mean(2)

    if (a_src < 0.9).mean() > 0.02:                 # real alpha channel present
        alpha = a_src
    else:                                           # keyed from the background
        for edge in range(3):                       # drop a solid scan border first
            for sl in (np.s_[edge], np.s_[-1 - edge]):
                if lum[sl].mean() < 40:
                    lum[sl] = 255.0
            for sl in (np.s_[:, edge], np.s_[:, -1 - edge]):
                if lum[sl].mean() < 40:
                    lum[sl] = 255.0
        dark = lum[lum < 120]
        ink_lum = float(np.percentile(dark, 20)) if dark.size else 0.0
        alpha = np.clip((key_hi - lum) / max(key_hi - ink_lum, 1.0), 0, 1)

    ys, xs = np.nonzero(alpha > 0.5)
    if not len(ys):
        raise EngineError(f'logo {path!r}: no ink found (is it white-on-white?)')
    sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    alpha, rgb = alpha[sl], rgb[sl]

    if ink is None:
        core = rgb[alpha > 0.85]
        ink = core.mean(0) if len(core) else np.array([20, 20, 20], np.float32)
    ink = np.asarray(ink, np.float32)

    aspect = alpha.shape[1] / max(alpha.shape[0], 1)
    return alpha, ink, aspect


def min_legible_width(alpha, target_stroke=1.5):
    """Width below which the mark's thinnest stroke turns to mush.

    Measured on the medial axis, not on all ink pixels: every stroke's *edge*
    sits ~1px from the background, so a low percentile over the raw distance
    transform just reports the antialiasing and always screams. The ridge value
    is the stroke's true half-width.
    """
    m = (alpha > 0.5).astype(np.uint8)
    if not m.any():
        return 60
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    ridge = dist == cv2.dilate(dist, np.ones((3, 3), np.uint8))   # local maxima
    vals = dist[ridge & (m > 0)]
    if not vals.size:
        return 60
    half = np.percentile(vals, 20)                  # the mark's thinnest strokes
    return int(round(alpha.shape[1] * target_stroke / max(half * 2, 0.5)))


# ---------------------------------------------------------------- detection
def detect(img, band=None, min_w=15, max_w=200):
    """Find wordmark-like clusters inside a horizontal band (whole image if None).

    The detector PROPOSES; a human (or a careful look at a contact sheet)
    disposes. Cabinet seams, screws and panel edges are also dark-on-light and
    can be picked up -- always read the reported boxes back against the image.
    """
    if band is None:
        band = (0, img.shape[0])
    y0, y1 = band
    sub = img[y0:y1].mean(2)
    bg = cv2.GaussianBlur(sub, (0, 0), 25)          # local background level
    # Polarity-agnostic, like ink_mask: a wordmark is printed navy on a grey
    # cabinet just as often as pale blue on a black gloss lid. A dark-only test
    # walks straight past the latter.
    mask = (np.abs(bg - sub) > 28).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 9), np.uint8))

    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    hits = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not (min_w <= w <= max_w and 3 <= h <= (y1 - y0) * 0.9):
            continue
        # wordmarks are wide and sparse; anything ribbon-thin is a bezel or seam
        if area < w * h * 0.12 or not (1.8 <= w / max(h, 1) <= 20):
            continue
        # plain ints, not numpy scalars: these dicts go straight to JSON
        hits.append(dict(cx=int(x + w // 2), cy=int(y0 + y + h // 2),
                         x=int(x), y=int(y0 + y), w=int(w), h=int(h)))
    return sorted(hits, key=lambda d: d['cx'])


# ---------------------------------------------------------------- geometry
# A mark square to the camera still fits a few degrees and a taper of ~0.8 out of
# noise. Below these floors, believe nothing and paste flat.
ANGLE_FLOOR = 2.0        # degrees of baseline rotation worth honouring
TAPER_FLOOR = 0.80       # above this ratio, treat the fit as un-tapered


def ink_mask(img, cx, cy, bw, bh):
    """The outgoing mark's ink, without assuming its polarity or its hue.

    Distance from the *local* surface colour, so this lifts navy off a grey
    cabinet, pale blue off a black gloss lid and white off a dark bezel with the
    same code. A luminance-only test misses low-contrast marks entirely -- a
    navy wordmark on a white cabinet can be luminance 160 on a 214 surface.
    """
    H, W, _ = img.shape
    xa, xb = max(cx - bw, 0), min(cx + bw, W)
    ya, yb = max(cy - bh, 0), min(cy + bh, H)
    sub = img[ya:yb, xa:xb]
    if sub.size == 0:
        return None, (xa, ya)
    base = cv2.GaussianBlur(sub, (0, 0), max(max(bw, bh) / 3.0, 2.0))
    d = np.linalg.norm(sub - base, axis=2)
    thr = max(8.0, float(np.percentile(d, 92)) * 0.40)
    m = (d > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Drop whatever bleeds in from the edge of the box. The erase box is a
    # rectangle laid over a photograph, so its corners routinely clip something
    # that is not the mark -- on a gloss lid, a specular highlight. A properly
    # padded box does not have the wordmark touching its border, but it does have
    # that highlight touching it. One such blob is enough to swing the fitted
    # baseline ~19 degrees, and the mark then lies at the wrong angle with no
    # other symptom. Bail out of the trim if it would eat most of the ink, which
    # means the pad was too tight to judge.
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        h, w = m.shape
        keep = np.zeros(n, bool)
        for i in range(1, n):
            x, y, cw, ch, area = stats[i]
            touches = x == 0 or y == 0 or x + cw >= w or y + ch >= h
            keep[i] = not touches
        trimmed = keep[lab] & (m > 0)
        if trimmed.sum() >= 0.40 * m.sum():
            m = trimmed.astype(np.uint8)
    return m, (xa, ya)


def fit_quad(img, cx, cy, bw, bh, aspect, min_px=40):
    """Fit the outgoing mark's baseline and foreshortening; return a dest quad.

    Principal axis of the ink gives the baseline angle. Then the ink is sliced
    along that axis and the top and bottom envelopes are fitted as lines -- if
    the face recedes, those lines converge, and that convergence IS the
    perspective. Corners come from the two envelope lines at the ink's extremes.

    The quad is then re-proportioned to the NEW logo's aspect, keeping the
    trapezoid's taper: the outgoing and incoming wordmarks rarely share an
    aspect ratio, and stretching the new one to fill the old one's box would
    distort it.

    Returns None when there isn't enough ink to fit honestly -- callers should
    fall back to an axis-aligned paste rather than trust a fit off 30 pixels.
    """
    m, (xa, ya) = ink_mask(img, cx, cy, bw, bh)
    if m is None or m.sum() < min_px:
        return None

    ys, xs = np.nonzero(m)
    pts = np.stack([xs, ys], 1).astype(np.float32)

    def axes(p):
        mu = p.mean(0)
        _, _, vt = np.linalg.svd(p - mu, full_matrices=False)
        # An eigenvector's sign is arbitrary. Left unpinned, the baseline comes
        # back as +176 deg instead of -4 and the mark renders flipped end-for-end.
        # Pin along-text to read left-to-right and across-text to point down the
        # image, so the corners really are TL, TR, BR, BL.
        uu = vt[0]
        if uu[0] < 0:
            uu = -uu
        vv = np.array([-uu[1], uu[0]], np.float32)
        if vv[1] < 0:
            vv = -vv
        return mu, uu, vv

    # Trim whatever isn't in the text band before trusting the axis. The erase
    # box is a rectangle, so it routinely catches something that is not the mark
    # -- a specular highlight in a corner, a bezel edge, a screw. One bright blob
    # off in a corner is enough to swing the fitted baseline by 19 degrees, and
    # the mark then lies down at the wrong angle with no other symptom.
    for _ in range(3):
        mu, u, v = axes(pts)
        t = (pts - mu) @ v
        med = float(np.median(t))
        mad = float(np.median(np.abs(t - med))) * 1.4826
        keep = np.abs(t - med) <= max(3.0 * mad, 2.0)
        if keep.all() or keep.sum() < min_px:
            break
        pts = pts[keep]

    mean, u, v = axes(pts)
    s = (pts - mean) @ u
    t = (pts - mean) @ v
    s0, s1 = float(np.percentile(s, 1)), float(np.percentile(s, 99))
    if s1 - s0 < 8:
        return None

    nb = 6
    edges = np.linspace(s0, s1, nb + 1)
    ss, mid, hgt = [], [], []
    for i in range(nb):
        sel = (s >= edges[i]) & (s < edges[i + 1])
        if sel.sum() < 6:
            continue
        a5, a95 = np.percentile(t[sel], 5), np.percentile(t[sel], 95)
        ss.append((edges[i] + edges[i + 1]) / 2.0)
        mid.append(float((a5 + a95) / 2.0))
        hgt.append(float(a95 - a5))
    if len(ss) < 3:
        return None

    # Fit the centreline and the height separately, rather than the two envelopes
    # independently. Independent envelopes on a short, noisy mark can be fitted
    # with opposing slopes and extrapolate to a wildly converging wedge -- on a
    # 52px logo whose measured thickness barely varies, that produced a taper of
    # 0.19. Real foreshortening on a product face is gentle; clamp it.
    ev = lambda f, x: float(f[0] * x + f[1])
    fc = np.polyfit(ss, mid, 1)
    fh = np.polyfit(ss, hgt, 1)
    hm = float(np.mean(hgt))
    h0 = float(np.clip(ev(fh, s0), 0.85 * hm, 1.18 * hm))
    h1 = float(np.clip(ev(fh, s1), 0.85 * hm, 1.18 * hm))
    c0, c1 = ev(fc, s0), ev(fc, s1)

    # Only believe the taper when it is well clear of the noise floor. A wordmark
    # 50px wide and 14px tall simply cannot support a trustworthy foreshortening
    # estimate: marks measured on faces that are demonstrably square to the camera
    # still fit tapers as low as 0.79 out of pure noise. Applying that would put a
    # spurious wedge into a perfectly flat panel. The baseline ANGLE, by contrast,
    # is stable at this size -- so a gently-tapered fit becomes a pure rotation.
    if min(h0, h1) / max(h0, h1, 1e-6) > TAPER_FLOOR:
        h0 = h1 = hm

    corners = [(s0, c0 - h0 / 2), (s1, c1 - h1 / 2),    # TL, TR
               (s1, c1 + h1 / 2), (s0, c0 + h0 / 2)]    # BR, BL
    quad = np.array([mean + a * u + b * v for a, b in corners], np.float32)
    quad += np.array([xa, ya], np.float32)

    # re-proportion the across-text extent to the new mark's aspect
    TL, TR, BR, BL = quad
    width = (np.linalg.norm(TR - TL) + np.linalg.norm(BR - BL)) / 2.0
    hL, hR = np.linalg.norm(BL - TL), np.linalg.norm(BR - TR)
    hM = (hL + hR) / 2.0
    if width < 4 or hM < 1e-3:
        return None
    k = (width / aspect) / hM

    out = []
    for top, bot in ((TL, BL), (TR, BR)):
        c, d = (top + bot) / 2.0, (bot - top)
        out.append((c - d * k / 2.0, c + d * k / 2.0))
    (TL2, BL2), (TR2, BR2) = out
    return np.array([TL2, TR2, BR2, BL2], np.float32)


def rotated_quad(center, width, aspect, rx, ry, rz, persp=2.5):
    """Project the mark's rectangle after a 3D rotation. CSS convention.

    A mark printed on a lid that tilts away from the camera is not merely rotated
    in the picture plane -- it is *foreshortened*, and the foreshortening is the
    larger part of the cue. A wordmark that keeps its full height while its
    baseline tilts still reads as a decal floating above the surface, because
    nothing about its proportions says the surface is receding.

    rx tilts the top of the mark away from the viewer (the big one: cos(70 deg)
    squashes the mark to a third of its height), ry swings it about the vertical,
    rz spins it in the picture plane. Axes and order match CSS
    `rotateX() rotateY() rotateZ()`, so angles read off a 3D transform tool
    transfer directly. persp is the camera distance in units of the mark's width;
    smaller means a stronger perspective divide.
    """
    a, b, c = (np.radians(v) for v in (rx, ry, rz))
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    R = Rx @ Ry @ Rz

    w, h = 1.0, 1.0 / aspect
    rect = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0],
                     [w / 2, h / 2, 0], [-w / 2, h / 2, 0]])          # TL TR BR BL
    p = rect @ R.T

    P = float(persp)
    z = np.clip(P - p[:, 2], 1e-3, None)
    proj = np.stack([p[:, 0] * P / z, p[:, 1] * P / z], 1)

    # scale so the mark's on-screen width is what the caller asked for
    span = (np.linalg.norm(proj[1] - proj[0]) + np.linalg.norm(proj[2] - proj[3])) / 2.0
    proj = proj * (float(width) / max(span, 1e-6))
    return (proj + np.asarray(center, np.float32)).astype(np.float32)


def quad_angle(quad):
    e = (quad[1] - quad[0]) + (quad[2] - quad[3])
    return float(np.degrees(np.arctan2(e[1], e[0])))


def quad_taper(quad):
    """Ratio of the far edge to the near edge; 1.0 means no foreshortening."""
    hL = np.linalg.norm(quad[3] - quad[0])
    hR = np.linalg.norm(quad[2] - quad[1])
    return float(min(hL, hR) / max(hL, hR, 1e-6))


def measured_angle(img, cx, cy, bw, bh):
    """Apparent baseline of the OUTGOING mark, straight off its ink.

    Used to solve rz for a 3D placement: the outgoing mark is the ground truth
    for how the printed face sits in the frame.
    """
    m, (xa, ya) = ink_mask(img, cx, cy, bw, bh)
    if m is None or m.sum() < 30:
        return None
    ys, xs = np.nonzero(m)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    for _ in range(3):
        mu = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - mu, full_matrices=False)
        u = vt[0]
        if u[0] < 0:
            u = -u
        v = np.array([-u[1], u[0]], np.float32)
        if v[1] < 0:
            v = -v
        t = (pts - mu) @ v
        med = float(np.median(t))
        mad = float(np.median(np.abs(t - med))) * 1.4826
        keep = np.abs(t - med) <= max(3.0 * mad, 2.0)
        if keep.all() or keep.sum() < 30:
            break
        pts = pts[keep]
    mu = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - mu, full_matrices=False)
    u = vt[0]
    if u[0] < 0:
        u = -u
    return float(np.degrees(np.arctan2(u[1], u[0])))


def solve_rz(target_deg, width, aspect, rx, ry):
    """Find the in-plane rz whose PROJECTION lands on target_deg.

    rx and rz compound: an in-plane spin is applied first, then the tilt, and the
    tilt exaggerates the apparent slope -- rz=-50 under rx=80 comes out looking
    like -60. Guessing at rz and eyeballing the result gets the sign and the
    magnitude wrong. Solve it instead: bisect on rz until the rendered quad's
    baseline equals the angle measured off the outgoing mark.
    """
    lo, hi = -89.0, 89.0
    f = lambda rz: quad_angle(rotated_quad((0, 0), width, aspect, rx, ry, rz))
    if f(lo) > f(hi):
        lo, hi = hi, lo
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if f(mid) < target_deg:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2.0, 1)


# ---------------------------------------------------------------- ink
def lift_ink(img, ink, marks, pads):
    """Brand hue, at the brightness the OUTGOING mark was rendered at.

    Brand navy is a fact about the brand; how bright a mark READS on a black
    gloss lid is a fact about the photograph. On a dark surface the brand value
    alone is unreadable, and pure white is a different brand -- so keep the hue
    and lift it to the luminance the outgoing mark was rendered at. That's the
    value the manufacturer's own photographer chose for that surface.

    marks are (x, y, w, h) boxes; pads are per-mark (bw, bh) half-extents.
    """
    lifts = []
    for (x, y, w, h), (pw, ph) in zip(marks, pads):
        m, (xa, ya) = ink_mask(img, x + w // 2, y + h // 2, pw, ph)
        if m is not None and m.sum() >= 20:
            sub = img[ya:ya + m.shape[0], xa:xa + m.shape[1]]
            vals = sub[m > 0].mean(1)
            # Polarity-aware percentile. The mask's rim always catches a halo of
            # SURFACE pixels around the strokes. For bright ink on a dark lid
            # that halo is dark, so the 92nd percentile is robustly the ink's
            # peak. For dark ink on a light panel the halo is BRIGHT -- the same
            # percentile lands in the halo and "matches" the new ink to the
            # panel itself, i.e. an invisible mark. Pick the percentile on the
            # ink's side of the surface.
            surf = float(np.median(sub[m == 0].mean(1))) if (m == 0).any() else 255.0
            pct = 92 if float(np.median(vals)) > surf else 8
            lifts.append(float(np.percentile(vals, pct)))
    if not lifts:
        return ink
    # Match the outgoing mark's PEAK, not its average. A darker replacement hue
    # at equal mean luminance still reads dimmer -- lift toward the old mark's
    # brightest ink instead.
    scale = float(np.mean(lifts)) / max(float(ink.mean()), 1e-3)
    # ...but cap it. Scaling RGB uniformly clips the dominant channel: navy
    # (24,30,87) x2.9 drives blue to 255 and the mark comes back MORE saturated
    # than the one it replaced. Cap so no channel clips, and never lift at all
    # below 1.0 -- 'match' exists to rescue a dark surface, not to dim a light one.
    cap = 245.0 / max(float(ink.max()), 1e-3)
    scale = max(1.0, min(scale, cap))
    return np.clip(ink * scale, 0, 255)


# ---------------------------------------------------------------- erase
def erase(img, centers, bw, bh):
    """Remove the old marks: inpaint, then solve the panel gradient, then re-grain."""
    H, W, _ = img.shape
    mask = np.zeros((H, W), np.uint8)
    for cx, cy in centers:
        mask[max(cy - bh, 0):cy + bh, max(cx - bw, 0):cx + bw] = 255

    out = cv2.inpaint(np.clip(img, 0, 255).astype(np.uint8), mask, 6,
                      cv2.INPAINT_TELEA).astype(np.float32)

    for cx, cy in centers:
        xa, xb = max(cx - bw - 6, 0), min(cx + bw + 6, W)
        ya, yb = max(cy - bh - 4, 0), min(cy + bh + 4, H)
        patch, m = img[ya:yb, xa:xb].copy(), mask[ya:yb, xa:xb] > 0

        ring = np.concatenate([
            img[max(ya - 10, 0):ya, xa:xb].reshape(-1, 3),
            img[yb:min(yb + 10, H), xa:xb].reshape(-1, 3),
        ])
        # A flat paper-white field has nothing to reconstruct -- reseat it and
        # stop. Judged on median/MAD, not mean/std: a marketing composite often
        # has a frame rule or a banner clipping the ring, and a handful of
        # saturated pixels blow past any std threshold while the median stays at
        # paper white.
        if ring.size:
            med = float(np.median(ring))
            mad = float(np.median(np.abs(ring - med))) * 1.4826
            if med > 247 and mad < 6:
                out[ya:yb, xa:xb] = np.where(m[..., None], 255.0, out[ya:yb, xa:xb])
                continue

        for r in range(patch.shape[0]):             # rows of a lit panel are ~linear
            if not m[r].any():
                continue
            keep = np.nonzero(~m[r])[0]
            if len(keep) < 2:
                continue
            gap = np.nonzero(m[r])[0]
            left, right = keep[keep < gap[0]], keep[keep > gap[-1]]
            for c in range(3):
                # Robust endpoints. Anchoring on the single nearest kept pixel
                # means anchoring on whatever happens to sit there -- a frame
                # rule, a screw, a bezel -- and the solve then washes that colour
                # across the whole patch. Take the median of a few instead.
                if len(left) and len(right):
                    lv = float(np.median(patch[r, left[-5:], c]))
                    rv = float(np.median(patch[r, right[:5], c]))
                    patch[r, gap, c] = np.interp(gap, [gap[0] - 1, gap[-1] + 1], [lv, rv])
                else:
                    patch[r, gap, c] = np.interp(gap, keep, patch[r, keep, c])
        patch = cv2.GaussianBlur(patch, (0, 0), 1.6)
        out[ya:yb, xa:xb] = np.where(m[..., None], patch, out[ya:yb, xa:xb])

    rng = np.random.default_rng(7)
    for cx, cy in centers:                          # a perfectly smooth patch reads as fake
        ya, yb = max(cy - bh, 0), min(cy + bh, H)
        xa, xb = max(cx - bw, 0), min(cx + bw, W)
        ref = img[max(ya - 14, 0):max(ya - 4, 1), xa:xb]
        if not ref.size:
            continue
        hp = ref - cv2.GaussianBlur(ref, (0, 0), 1.2)
        # Robust sigma, then capped. A plain std() over that strip averages in
        # whatever else it caught -- a cable, a specular highlight -- and then
        # sprays a box of that much "grain" onto a near-black gloss lid.
        sigma = min(float(np.median(np.abs(hp - np.median(hp))) * 1.4826), 2.0)
        if sigma < 0.4:                             # smooth surface: grain IS the tell
            continue
        out[ya:yb, xa:xb] += rng.normal(0, sigma, (yb - ya, xb - xa, 3)).astype(np.float32)
    return out


# ---------------------------------------------------------------- master
def upscale(img, scale):
    base = cv2.bilateralFilter(np.clip(img, 0, 255).astype(np.uint8), 5, 22, 5).astype(np.float32)
    base = img * 0.35 + base * 0.65                 # deblock, but keep real texture
    big = cv2.resize(base, (img.shape[1] * scale, img.shape[0] * scale),
                     interpolation=cv2.INTER_LANCZOS4)
    for radius, amount in ((3.0 * scale / 4, 0.55), (1.1 * scale / 4, 0.35)):
        big = big + amount * (big - cv2.GaussianBlur(big, (0, 0), radius))
    return np.clip(big, 0, 255)


def _shade_and_ink(bg, ink, scale):
    """The surface's own light drives the ink, plus gloss bounce off the panel."""
    surf = float(bg.mean())
    shade = cv2.GaussianBlur(bg.mean(2), (0, 0), 6 * scale)
    shade = shade / max(shade.mean(), 1e-6)
    # A dark gloss lid has almost no local shading to hand the ink, and what it
    # has would only muddy light ink -- so tighten the range on dark surfaces.
    lo, hi = (0.94, 1.06) if surf < 90 else (0.86, 1.14)
    shade = shade.clip(lo, hi)[..., None]
    # Ambient bounce scales with the surface. 7% is right on a lit grey panel;
    # on black it just drags white ink toward grey and the mark reads embossed.
    bounce = 0.07 * min(surf / 140.0, 1.0)
    col = ink[None, None, :] * shade
    return col * (1 - bounce) + bg * bounce


def _clean_alpha(a):
    """Floor the resampling ringing.

    Lanczos overshoots at a hard edge. Blowing a 300 px mark up to 1400 px, the
    ringing beside a heavy solid stroke lands as alpha ~0.05-0.10 out in the
    background -- and 5% ink over paper white is a visible pale rectangle
    hugging the mark. Real antialiasing sits well above this floor.
    """
    return np.clip((a - 0.10) / 0.90, 0, 1)


def place(big, alpha, ink, centers, width, scale):
    """Axis-aligned paste. Used when the printed face is square to the camera."""
    lw = width * scale
    lh = max(1, round(lw * alpha.shape[0] / alpha.shape[1]))
    a = Image.fromarray((alpha * 255).astype(np.uint8))
    a = np.asarray(a.resize((lw * 2, lh * 2), Image.LANCZOS)
                    .resize((lw, lh), Image.LANCZOS)).astype(np.float32) / 255.0
    a = _clean_alpha(a)

    for cx, cy in centers:
        px, py = cx * scale - lw // 2, cy * scale - lh // 2
        bg = big[py:py + lh, px:px + lw]
        col = _shade_and_ink(bg, ink, scale)
        al = a[..., None]
        big[py:py + lh, px:px + lw] = col * al + bg * (1 - al)
        s = scale
        r = big[py - s:py + lh + s, px - s:px + lw + s]
        big[py - s:py + lh + s, px - s:px + lw + s] = cv2.GaussianBlur(r, (0, 0), 0.5 * s)
    return big, lw, lh


def place_quad(big, alpha, ink, quad, scale):
    """Warp the mark onto a fitted quad, so it lies in the surface's plane.

    Everything else matches place(): same shading, same bounce, same half-pixel
    lens blur. The only difference is that the mark is warped through a
    homography rather than pasted square, so a receding face gets a receding
    mark instead of a sticker.
    """
    H, W, _ = big.shape
    dst = (np.asarray(quad, np.float32) * scale)
    lh, lw = alpha.shape
    src = np.array([[0, 0], [lw - 1, 0], [lw - 1, lh - 1], [0, lh - 1]], np.float32)

    pad = 2 * scale
    x0 = int(max(np.floor(dst[:, 0].min()) - pad, 0))
    x1 = int(min(np.ceil(dst[:, 0].max()) + pad, W))
    y0 = int(max(np.floor(dst[:, 1].min()) - pad, 0))
    y1 = int(min(np.ceil(dst[:, 1].max()) + pad, H))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return big, 0, 0

    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float32)
    M = T @ cv2.getPerspectiveTransform(src, dst)

    # supersample the warp: 2x then down, so the mark's edges get real antialiasing
    S = np.array([[2, 0, 0], [0, 2, 0], [0, 0, 1]], np.float32)
    a2 = cv2.warpPerspective(alpha, S @ M, ((x1 - x0) * 2, (y1 - y0) * 2),
                             flags=cv2.INTER_LINEAR, borderValue=0)
    a = cv2.resize(a2, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    a = _clean_alpha(a)

    bg = big[y0:y1, x0:x1]
    col = _shade_and_ink(bg, ink, scale)
    al = a[..., None]
    big[y0:y1, x0:x1] = col * al + bg * (1 - al)
    r = big[y0:y1, x0:x1]
    big[y0:y1, x0:x1] = cv2.GaussianBlur(r, (0, 0), 0.5 * scale)

    w = int(round((np.linalg.norm(dst[1] - dst[0]) + np.linalg.norm(dst[2] - dst[3])) / 2))
    h = int(round((np.linalg.norm(dst[3] - dst[0]) + np.linalg.norm(dst[2] - dst[1])) / 2))
    return big, w, h


# ---------------------------------------------------------------- finish
def finish(big, shadow_on=True, grade_on=True):
    """Studio finish: reseat backdrop at paper white, ground with a shadow, grade.

    NOT every frame is a product shot. A marketing composite with a frame and a
    banner, or a real-world installation photo, must not get this -- it will eat
    the frame and drop a shadow under a beach. Callers gate it per image.
    """
    H, W, _ = big.shape
    lum = big.mean(2)
    prod = (lum < 246).astype(np.float32)
    prod = cv2.morphologyEx(prod, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    prod = cv2.GaussianBlur(prod, (0, 0), 1.5)[..., None]

    out = big * prod + 255.0 * (1 - prod)           # seamless paper white

    shadow = np.zeros((H, W, 1), np.float32)
    if shadow_on:
        ys, xs = np.nonzero(lum < 246)
        if len(xs):
            cx = (xs.min() + xs.max()) / 2
            x0, x1, ybot = xs.min(), xs.max(), ys.max()
            s = H / 560.0
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

            def ell(cy, rx, ry, blur, strength):
                d = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
                return cv2.GaussianBlur(np.clip(1 - d, 0, 1) ** 0.7, (0, 0), blur) * strength

            shadow = ell(ybot + 10 * s, (x1 - x0) / 2 + 14 * s, 20 * s, 22 * s, 0.30) \
                   + ell(ybot - 1 * s, (x1 - x0) / 2 - 2 * s, 6 * s, 5 * s, 0.30)
            shadow = np.clip(shadow, 0, 0.42)[..., None]
            out = out * (1 - shadow * (1 - prod)) + (out * 0.35) * (shadow * (1 - prod))

    if grade_on:
        p = out / 255.0
        p = np.clip((p - 0.5) * 1.055 + 0.5, 0, 1)          # gentle contrast S
        g = p.mean(2, keepdims=True)
        p = np.clip(g + (p - g) * 1.10, 0, 1)               # rich, not neon
        p = np.clip(p ** 0.985, 0, 1)
        out = (p * 255.0) * prod + out * (1 - prod)         # product only, never the backdrop

    out = np.clip(out, 0, 255)
    bgm = (1 - prod) * (1 - np.clip(shadow / 0.42, 0, 1))
    return np.clip(out * (1 - bgm) + 255.0 * bgm, 0, 255).astype(np.uint8)


def export(master, out_dir, stem, sizes):
    """Write a delivery ladder, largest as PNG, rest as high-quality JPEG."""
    os.makedirs(out_dir, exist_ok=True)
    m, written = Image.fromarray(master), []
    for size in sorted(set(sizes), reverse=True):
        w = round(size * m.width / m.height) if m.width != m.height else size
        im = m.resize((w, size), Image.LANCZOS)
        a = np.asarray(im).astype(np.float32)
        a = np.clip(a + 0.28 * (a - cv2.GaussianBlur(a, (0, 0), 0.9)), 0, 255)
        ext = 'png' if size == max(sizes) else 'jpg'
        path = os.path.join(out_dir, f'{stem}_{size}.{ext}')
        Image.fromarray(a.astype(np.uint8)).save(path, quality=95, subsampling=0)
        written.append(path)
    return written
