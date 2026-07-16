"""logoswap -- command-line interface.

    logoswap detect --src product.jpg [--band 120,160]
    logoswap swap   --src product.jpg --logo brand.png --mark 258,110,63,8 [...]
    logoswap batch  jobs.json --out staged/ [--workers 4]
    logoswap serve  [--host 127.0.0.1] [--port 8787]
"""
import argparse
import json
import sys

from . import __version__, detect_marks
from .batch import load_batch, run_batch
from .jobs import JobError, job_from_dict
from .render import render_job


def _ints(s):
    return [int(v) for v in s.split(',')]


def cmd_detect(a):
    band = tuple(_ints(a.band)) if a.band else None
    hits = detect_marks(a.src, band, a.min_w, a.max_w)
    if not hits:
        print('no wordmark-like clusters found; try --band y0,y1 or lower --min-w')
        return 1
    print('# read these back against the image before trusting them --')
    print('# seams, screws and panel edges are also dark-on-light.')
    for h in hits:
        print(f"--mark {h['x']},{h['y']},{h['w']},{h['h']}   "
              f"(centre {h['cx']},{h['cy']})")
    return 0


def cmd_swap(a):
    d = {'src': a.src, 'logo': a.logo, 'ink': a.ink,
         'perspective': a.perspective, 'shadow': a.shadow, 'grade': a.grade,
         'scale': a.scale, 'out': a.out}
    if a.ink and ',' in a.ink:
        d['ink'] = [float(v) for v in a.ink.split(',')]
    marks = []
    for m in a.mark or []:
        box = _ints(m)
        mark = {'box': box}
        if a.pad:
            mark['pad'] = _ints(a.pad)
        if a.rotate:
            rx, ry, rz = a.rotate.split(',')
            mark['rotate'] = [float(rx), float(ry),
                              'auto' if rz == 'auto' else float(rz)]
            mark['persp'] = a.persp
        if a.width:
            mark['width'] = a.width
        marks.append(mark)
    d['marks'] = marks
    if a.add:
        d['add'] = [_ints(v) for v in a.add]
    if a.erase_only:
        d['erase_only'] = [_ints(v) for v in a.erase_only]
    if a.sizes:
        d['sizes'] = _ints(a.sizes)
        d['out'] = a.out or '.'

    job = job_from_dict(d)
    rep = render_job(job, log=print)
    print(f"geom={rep['fit']}  ink={rep['ink_rgb']}  scale={rep['scale']}")
    for p in rep['out']:
        print('wrote', p)
    return 0


def cmd_batch(a):
    jobs, _ = load_batch(a.jobs)
    print(f'{len(jobs)} job(s) validated')

    def show(r):
        if 'error' in r:
            print(f"FAIL {r['id']}\n{r['error']}", file=sys.stderr)
        else:
            print(f"ok  {r['id'][:60]:62s} geom={r['fit']}")

    report = run_batch(jobs, a.out, workers=a.workers, on_result=show)
    failed = [r for r in report if 'error' in r]
    print(f"\nstaged {len(report) - len(failed)}/{len(report)} -> {a.out}  "
          f"(report.json written)")
    return 1 if failed else 0


def cmd_serve(a):
    try:
        from .server import serve
    except ImportError:
        print('web UI needs the [web] extra:  pip install "logoswap-studio[web]"',
              file=sys.stderr)
        return 1
    serve(host=a.host, port=a.port)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog='logoswap', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--version', action='version', version=f'logoswap {__version__}')
    sub = ap.add_subparsers(dest='cmd', required=True)

    d = sub.add_parser('detect', help='locate existing wordmarks (proposals)')
    d.add_argument('--src', required=True)
    d.add_argument('--band', help='y0,y1 rows to search (default: whole image)')
    d.add_argument('--min-w', type=int, default=15)
    d.add_argument('--max-w', type=int, default=200)

    s = sub.add_parser('swap', help='erase old mark(s), place the new brand')
    s.add_argument('--src', required=True)
    s.add_argument('--logo', required=True)
    s.add_argument('--mark', action='append', metavar='X,Y,W,H',
                   help='box of an OLD mark to erase and replace; repeat per mark')
    s.add_argument('--add', action='append', metavar='CX,CY,WIDTH',
                   help='place a mark where there was none (no erase)')
    s.add_argument('--erase-only', action='append', metavar='X,Y,W,H',
                   help='erase a mark without replacing it')
    s.add_argument('--ink', default='auto',
                   help="auto | match | white | R,G,B  ('match' inherits the outgoing "
                        "mark's rendered brightness, keeping the new brand's hue)")
    s.add_argument('--width', type=int, help='new mark width in source px (default: old width)')
    s.add_argument('--pad', metavar='W,H', help='erase half-extents override')
    s.add_argument('--rotate', metavar='RX,RY,RZ',
                   help="3D place, CSS axis order; RZ may be 'auto' to solve from "
                        'the outgoing baseline. Use when the printed face is tilted '
                        'away from the camera -- auto perspective cannot see tilt.')
    s.add_argument('--persp', type=float, default=2.5)
    s.add_argument('--perspective', default='auto', choices=('auto', 'off'))
    s.add_argument('--scale', type=int, default=4)
    s.add_argument('--shadow', action='store_true', help='studio grounding shadow')
    s.add_argument('--grade', action='store_true', help='studio contrast grade')
    s.add_argument('--sizes', help='export ladder instead of keep-size, e.g. 2240,1120,560')
    s.add_argument('--out', help='output path (or directory for --sizes)')

    b = sub.add_parser('batch', help='render a validated JSON job list')
    b.add_argument('jobs', help='batch JSON file')
    b.add_argument('--out', default='staged', help='stage directory (default: staged/)')
    b.add_argument('--workers', type=int, default=1)

    v = sub.add_parser('serve', help='local web UI (needs the [web] extra)')
    v.add_argument('--host', default='127.0.0.1')
    v.add_argument('--port', type=int, default=8787)

    a = ap.parse_args(argv)
    try:
        return {'detect': cmd_detect, 'swap': cmd_swap,
                'batch': cmd_batch, 'serve': cmd_serve}[a.cmd](a)
    except JobError as e:
        print(f'invalid job: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
