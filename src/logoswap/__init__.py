"""LogoSwap Studio -- local-first product-photo rebranding.

Public API:

    from logoswap import detect_marks, swap, run_batch, load_batch, Job, job_from_dict

    hits = detect_marks('front.jpg')                       # propose old-mark boxes
    report = swap('front.jpg', 'brand.png',                # one image
                  marks=[[258, 110, 63, 8]], ink='match', shadow=True)
    jobs, _ = load_batch('batch.json')                     # many images
    run_batch(jobs, out_dir='staged/')
"""
import numpy as np
from PIL import Image

from .engine import EngineError
from .jobs import Job, JobError, Mark, Add, job_from_dict
from .batch import load_batch, run_batch
from .render import render_job

__version__ = '1.0.0'
__all__ = ['detect_marks', 'swap', 'render_job', 'run_batch', 'load_batch',
           'Job', 'Mark', 'Add', 'job_from_dict', 'JobError', 'EngineError',
           '__version__']


def detect_marks(src, band=None, min_w=15, max_w=200):
    """Locate wordmark-like clusters in an image file. Proposals, not verdicts."""
    from . import engine
    img = np.asarray(Image.open(src).convert('RGB')).astype(np.float32)
    return engine.detect(img, band, min_w, max_w)


def swap(src, logo, **kwargs):
    """One-call swap for a single image. kwargs mirror the Job schema."""
    job = job_from_dict({'src': src, 'logo': logo, **kwargs})
    return render_job(job)
