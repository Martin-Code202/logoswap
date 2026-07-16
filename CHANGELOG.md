# Changelog

## 1.0.0 — 2026-07-17

First productized release, generalized from the `product-logo-swap` agent skill
and the ONEAC 97-image catalogue rebrand that hardened it.

### Engine (proven in production, kept intact)
- Three-pass erase: inpaint → robust row-gradient solve → capped re-grain.
- Polarity/hue-agnostic ink mask; border-blob rejection; MAD outlier trims.
- Perspective fit of the outgoing mark with noise-floor gates (angle 2°,
  taper 0.80) — never wedges a flat panel.
- True 3D placement (CSS axis order) with numeric `rz` solve against the
  outgoing baseline; `lift_ink` peak-matching with channel-clip cap.
- Legibility floor from the logo's medial-axis stroke width; auto scale raise.

### New in the product
- Validated job schema (`jobs.py`) — unknown fields fail loudly, before render.
- **Per-mark `rotate` and `pad`** (job-level values are defaults only). Fixes
  the two known batch-runner defects: two differently-oriented marks in one
  image, and narrow-but-tall erase patches.
- Single render path (`render.py`) shared by CLI, batch runner and web UI.
- Batch runner: up-front validation, per-job failure isolation, `report.json`,
  optional process-pool workers, `defaults` layering, relative-path resolution.
- CLI: `detect` / `swap` / `batch` / `serve`, non-zero exit on any failure.
- Local web UI (`[web]` extra): drag-and-drop, box marks on canvas, detect
  proposals, 3D controls, stateless localhost server.
- Package: pip-installable, console entry point, tests, Dockerfile.
