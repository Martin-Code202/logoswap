# LogoSwap Studio

**Rebrand product photographs locally — no cloud, no credits, no upload.**

LogoSwap Studio erases the printed logo on an existing product photo, composites
a new one so it sits *in* the surface rather than on top of it, and (optionally)
finishes the frame as studio product photography. It was built and hardened on a
real 97-image catalogue rebrand, replacing an AI-editing workflow that cost
~3 credits per image — this does the same job for **$0 per image**, entirely on
your machine.

```
pip install logoswap-studio            # engine + CLI
pip install "logoswap-studio[web]"    # + local point-and-click web UI
```

## Why it doesn't look like a sticker

Cheap logo swaps fail two ways, and this engine is built around both:

1. **Thin strokes dissolve at small sizes.** Supplier photos are 500–800 px and
   a wordmark on them lands ~40 px wide. The swap is therefore done on an
   upscaled master and delivery sizes are supersampled down, so the mark's
   strokes are rendered where they are real. The engine warns when your
   width × scale is below the logo's measured legibility floor.

2. **A printed mark obeys its surface.** The engine fits the *outgoing* mark's
   own geometry — baseline angle, foreshortening — and warps the new mark onto
   it. For faces tilted away from the camera it places the mark in true 3D
   (`rotate rx,ry,rz`, CSS axis order) and can solve the in-plane angle
   numerically from the outgoing ink (`rz: "auto"`), because rx and rz compound
   through the projection and eyeballing rz gets it wrong.

Plus the details that sell the result: erased patches are re-grained so they
don't read as retouched, ink is shaded by the surface's own light with gloss
bounce, `ink: "match"` keeps your brand hue at the luminance the original
photographer chose for that surface, and the studio finish grades the product
only — never the backdrop.

## 60 seconds to a rebranded image

```bash
# 1. propose the old mark's location (verify by eye — seams fool detectors)
logoswap detect --src product.jpg

# 2. swap
logoswap swap --src product.jpg --logo brand.png \
    --mark 258,110,63,8 --ink match --shadow --grade

# tilted lid? place in 3D and let it solve the in-plane angle
logoswap swap --src product.jpg --logo brand.png \
    --mark 258,110,63,8 --rotate 45,0,auto --ink match
```

Or point and click:

```bash
logoswap serve          # http://127.0.0.1:8787 — drag, box the mark, swap
```

## Batches: a whole catalogue in one file

```json
{
  "defaults": { "logo": "brand.png", "ink": "match", "shadow": true, "grade": true },
  "jobs": [
    { "src": "shots/front.jpg",  "marks": [[258, 110, 63, 8]] },
    { "src": "shots/lid.jpg",    "marks": [{ "box": [231, 166, 58, 9],
                                             "rotate": [40, 0, "auto"] }],
      "_why": "lid recedes; rx by eye, rz solved from the outgoing baseline" },
    { "src": "shots/two-marks.jpg",
      "marks": [{ "box": [50, 30, 60, 9],  "rotate": [70, 0, "auto"] },
                { "box": [200, 150, 40, 8] }] }
  ]
}
```

```bash
logoswap batch jobs.json --out staged/ --workers 4
```

Every job is validated **before** rendering starts (a typo fails the batch, not
image 40 of 97), `rotate`/`pad` are **per mark** so an image with two
differently-oriented marks just works, failures are isolated per job, and
`report.json` records the fitted geometry and ink of every render for review.

## Python API

```python
from logoswap import detect_marks, swap, load_batch, run_batch

hits = detect_marks("product.jpg")
swap("product.jpg", "brand.png", marks=[[258, 110, 63, 8]], ink="match")
jobs, _ = load_batch("jobs.json"); run_batch(jobs, "staged/")
```

## Honest limits (read before selling to yourself)

- **Detection proposes; you dispose.** Panel seams and screws are also
  dark-on-light. Confirm every box by eye or contact sheet.
- **Auto perspective recovers rotation, not tilt.** A ~50 px mark cannot support
  a trustworthy foreshortening estimate, so a receding face needs `rotate` set
  by eye (rx does the work; rz can be `"auto"`).
- **Curved surfaces** (bottles, drums) need a displacement map, not a
  homography. Out of scope; the tool won't pretend otherwise.
- **Upscaled masters are reconstructed**, not captured — fine texture is soft
  under close inspection. The keep-size default sidesteps this.
- **The studio finish is for product shots.** Marketing composites and
  real-world photos should run with `shadow/grade` off or the finish will eat
  the frame.
- Rebrand only what you have the **right** to rebrand.

## Requirements

Python ≥ 3.9 · numpy · OpenCV (headless) · Pillow. No GPU, no network.

## License

Proprietary — see [LICENSE](LICENSE). Contact the author for commercial
licensing, OEM embedding, or a source license.
