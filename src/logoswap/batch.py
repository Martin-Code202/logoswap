"""Batch runner: a JSON job list in, a staged directory + report.json out.

Batch file shape (a plain list of jobs also works):

    {
      "defaults": { "logo": "brand.png", "ink": "match", "shadow": true },
      "jobs": [
        { "src": "shots/front.jpg", "marks": [[258, 110, 63, 8]] },
        ...
      ]
    }

Every job is validated up front, so a typo fails the whole batch BEFORE any
rendering starts -- not 40 images in.
"""
import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

from .jobs import Job, JobError, job_from_dict
from .render import render_job


def load_batch(path):
    """Parse and validate a batch file. Returns (jobs, defaults)."""
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, list):
        raw, defaults = data, {}
    else:
        raw, defaults = data.get('jobs', []), data.get('defaults', {})
    if not raw:
        raise JobError(f'{path}: no jobs found')

    base = os.path.dirname(os.path.abspath(path))

    def absolutize(d):
        for k in ('src', 'logo', 'out'):
            if d.get(k) and not os.path.isabs(d[k]):
                d[k] = os.path.join(base, d[k])
        return d

    defaults = absolutize(dict(defaults))
    jobs = [job_from_dict(absolutize(dict(j)), defaults) for j in raw]
    return jobs, defaults


def _run_one(job: Job, out_dir: str):
    # route output into the stage directory unless the job pinned its own
    if not job.out and not job.sizes:
        stem = job.id.replace('/', '__').replace(os.sep, '__')
        root, ext = os.path.splitext(stem)
        job.out = os.path.join(out_dir, f'{root}{ext or ".png"}')
    lines = []
    rep = render_job(job, log=lines.append)
    rep['log'] = lines
    return rep


def run_batch(jobs, out_dir, workers=1, on_result=None):
    """Render all jobs; one failure doesn't kill the batch. Returns the report.

    Failures are recorded per job with the traceback, and the batch exits
    non-zero from the CLI if any job failed -- silent partial success is how a
    bad image ships.
    """
    os.makedirs(out_dir, exist_ok=True)
    report = []

    def record(rep):
        report.append(rep)
        if on_result:
            on_result(rep)

    if workers <= 1:
        for job in jobs:
            try:
                record(_run_one(job, out_dir))
            except Exception:
                record(dict(id=job.id, src=job.src, error=traceback.format_exc()))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_one, job, out_dir): job for job in jobs}
            for fut in as_completed(futs):
                job = futs[fut]
                try:
                    record(fut.result())
                except Exception:
                    record(dict(id=job.id, src=job.src, error=traceback.format_exc()))

    order = {j.id: i for i, j in enumerate(jobs)}
    report.sort(key=lambda r: order.get(r['id'], 1 << 30))
    with open(os.path.join(out_dir, 'report.json'), 'w') as f:
        json.dump(report, f, indent=1)
    return report
