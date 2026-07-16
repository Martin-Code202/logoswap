"""Job schema: a validated, generic description of one rebranding render.

Design note -- rotate and pad are PER-MARK, not per-job. The first production
batch runner applied one rotation and one erase pad to every mark in an image,
which silently broke any image carrying two differently-oriented marks: mark #2
inherited mark #1's angle with no symptom in the output. The schema here scopes
both to the mark, with job-level values acting only as defaults.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union

Rotate = Tuple[float, float, Union[float, str]]     # (rx, ry, rz | 'auto')


class JobError(ValueError):
    """A job dict failed validation. The message says which field and why."""


def _box(v, ctx):
    try:
        x, y, w, h = (int(n) for n in v)
    except (TypeError, ValueError):
        raise JobError(f'{ctx}: expected [x, y, w, h], got {v!r}')
    if w <= 0 or h <= 0:
        raise JobError(f'{ctx}: box width/height must be positive, got {v!r}')
    return (x, y, w, h)


def _pad(v, ctx):
    if v is None:
        return None
    try:
        pw, ph = (int(n) for n in v)
    except (TypeError, ValueError):
        raise JobError(f'{ctx}: expected pad [half_w, half_h], got {v!r}')
    if pw <= 0 or ph <= 0:
        raise JobError(f'{ctx}: pad half-extents must be positive, got {v!r}')
    return (pw, ph)


def _rotate(v, ctx, allow_auto=True):
    if v is None:
        return None
    try:
        rx, ry, rz = v
        rx, ry = float(rx), float(ry)
    except (TypeError, ValueError):
        raise JobError(f"{ctx}: expected rotate [rx, ry, rz] (rz may be 'auto'), got {v!r}")
    if isinstance(rz, str):
        if rz != 'auto':
            raise JobError(f"{ctx}: rz must be a number or 'auto', got {rz!r}")
        if not allow_auto:
            # 'auto' solves rz from the OUTGOING mark's ink. An `add` placement
            # has no outgoing mark, so there is nothing to solve against.
            raise JobError(f"{ctx}: rz='auto' needs an outgoing mark to measure; "
                           f"give a concrete rz for added marks")
    else:
        rz = float(rz)
    return (rx, ry, rz)


@dataclass
class Mark:
    """One outgoing mark to erase and replace."""
    box: Tuple[int, int, int, int]                  # x, y, w, h of the OLD mark
    pad: Optional[Tuple[int, int]] = None           # erase half-extents; default from box
    rotate: Optional[Rotate] = None                 # 3D place; rz may be 'auto'
    width: Optional[int] = None                     # new mark width in source px; default old w
    persp: float = 2.5

    @property
    def center(self):
        x, y, w, h = self.box
        return (x + w // 2, y + h // 2)

    def resolved_pad(self):
        """Default pad: generous around the old mark, but overridable.

        The default ties both extents to the mark's size; when a mark sits near
        a bezel or a case edge, or needs a narrow-but-tall patch, pass `pad`
        explicitly -- a patch that crosses a strong edge lets the row-solve wash
        the wrong colour across it.
        """
        if self.pad:
            return self.pad
        _, _, w, h = self.box
        g = max(4, int(h * 0.35))
        return (w // 2 + g, h // 2 + g)


@dataclass
class Add:
    """Place a mark where there was none (no erase)."""
    at: Tuple[int, int]                             # centre
    width: int
    rotate: Optional[Rotate] = None                 # concrete rz only
    persp: float = 2.5


@dataclass
class Job:
    """One image's worth of work."""
    src: str
    logo: str
    marks: List[Mark] = field(default_factory=list)
    add: List[Add] = field(default_factory=list)
    erase_only: List[Tuple[int, int, int, int]] = field(default_factory=list)
    ink: Union[str, Tuple[float, float, float]] = 'auto'   # auto | match | white | (r,g,b)
    scale: int = 4                                  # raised automatically to legibility floor
    perspective: str = 'auto'                       # auto | off, for marks without rotate
    shadow: bool = False
    grade: bool = False
    keep_size: bool = True                          # output at the source dimensions
    sizes: Optional[List[int]] = None               # export ladder instead (implies keep_size=False)
    out: Optional[str] = None                       # output path (keep_size) or stem (ladder)
    id: Optional[str] = None                        # label used in reports; default src

    def __post_init__(self):
        if not self.marks and not self.add and not self.erase_only:
            raise JobError(f'job {self.id or self.src!r}: nothing to do '
                           f'(no marks, add, or erase_only)')
        if isinstance(self.ink, str) and self.ink not in ('auto', 'match', 'white'):
            raise JobError(f"job {self.id or self.src!r}: ink must be "
                           f"'auto' | 'match' | 'white' | [r,g,b], got {self.ink!r}")
        if self.perspective not in ('auto', 'off'):
            raise JobError(f"job {self.id or self.src!r}: perspective must be "
                           f"'auto' or 'off', got {self.perspective!r}")
        if self.scale < 1:
            raise JobError(f'job {self.id or self.src!r}: scale must be >= 1')
        self.id = self.id or self.src


def job_from_dict(d: dict, defaults: Optional[dict] = None) -> Job:
    """Build a validated Job from a JSON-shaped dict, layering batch defaults.

    Unknown keys are rejected -- a typo like "rotat" must fail loudly, not
    silently render a flat mark that someone has to catch by eye.
    """
    defaults = defaults or {}
    merged = {**defaults, **d}
    ctx = merged.get('id') or merged.get('src') or '<job>'

    known = {'src', 'logo', 'marks', 'add', 'erase_only', 'ink', 'scale',
             'perspective', 'shadow', 'grade', 'keep_size', 'sizes', 'out', 'id',
             'pad', 'rotate', 'persp'}
    unknown = set(merged) - known - {k for k in merged if k.startswith('_')}
    if unknown:
        raise JobError(f'{ctx}: unknown field(s) {sorted(unknown)!r}')

    if not merged.get('src'):
        raise JobError(f'{ctx}: missing "src"')
    if not merged.get('logo'):
        raise JobError(f'{ctx}: missing "logo" (set it per job or in batch defaults)')

    # job-level pad/rotate/persp act as defaults for marks that don't set their own
    job_pad = _pad(merged.get('pad'), ctx)
    job_rot = _rotate(merged.get('rotate'), ctx)
    job_persp = float(merged.get('persp', 2.5))

    marks = []
    for i, mv in enumerate(merged.get('marks', []) or []):
        mctx = f'{ctx} marks[{i}]'
        if isinstance(mv, dict):
            mk = set(mv) - {'box', 'pad', 'rotate', 'width', 'persp'} \
                 - {k for k in mv if k.startswith('_')}
            if mk:
                raise JobError(f'{mctx}: unknown field(s) {sorted(mk)!r}')
            if 'box' not in mv:
                raise JobError(f'{mctx}: missing "box"')
            marks.append(Mark(
                box=_box(mv['box'], mctx),
                pad=_pad(mv.get('pad'), mctx) or job_pad,
                rotate=_rotate(mv.get('rotate'), mctx) or job_rot,
                width=int(mv['width']) if mv.get('width') else None,
                persp=float(mv.get('persp', job_persp)),
            ))
        else:                                       # bare [x,y,w,h] shorthand
            marks.append(Mark(box=_box(mv, mctx), pad=job_pad,
                              rotate=job_rot, persp=job_persp))

    adds = []
    for i, av in enumerate(merged.get('add', []) or []):
        actx = f'{ctx} add[{i}]'
        if isinstance(av, dict):
            if 'at' not in av or 'width' not in av:
                raise JobError(f'{actx}: needs "at" [cx,cy] and "width"')
            adds.append(Add(
                at=tuple(int(n) for n in av['at']),
                width=int(av['width']),
                rotate=_rotate(av.get('rotate'), actx, allow_auto=False)
                       or _rotate(None if job_rot and job_rot[2] == 'auto' else job_rot,
                                  actx, allow_auto=False),
                persp=float(av.get('persp', job_persp)),
            ))
        else:                                       # bare [cx,cy,width] shorthand
            try:
                cx, cy, w = (int(n) for n in av)
            except (TypeError, ValueError):
                raise JobError(f'{actx}: expected [cx, cy, width], got {av!r}')
            rot = None if (job_rot and job_rot[2] == 'auto') else job_rot
            adds.append(Add(at=(cx, cy), width=w, rotate=rot, persp=job_persp))

    ink = merged.get('ink', 'auto')
    if isinstance(ink, (list, tuple)):
        ink = tuple(float(v) for v in ink)

    sizes = merged.get('sizes')
    return Job(
        src=merged['src'], logo=merged['logo'], marks=marks, add=adds,
        erase_only=[_box(b, f'{ctx} erase_only[{i}]')
                    for i, b in enumerate(merged.get('erase_only', []) or [])],
        ink=ink, scale=int(merged.get('scale', 4)),
        perspective=merged.get('perspective', 'auto'),
        shadow=bool(merged.get('shadow', False)), grade=bool(merged.get('grade', False)),
        keep_size=bool(merged.get('keep_size', sizes is None)),
        sizes=[int(s) for s in sizes] if sizes else None,
        out=merged.get('out'), id=merged.get('id'),
    )
