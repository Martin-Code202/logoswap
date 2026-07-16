"""Local web UI: drag in a product shot and a logo, box the old mark, swap.

Stateless by design -- every request carries its own files, nothing is kept on
disk beyond the request, and the server binds to localhost by default. The
product's promise is "your photos never leave your machine"; keep it that way.
"""
import io
import json
import os
import tempfile

import numpy as np
from PIL import Image

try:
    from fastapi import FastAPI, File, Form, UploadFile
    from fastapi.responses import HTMLResponse, Response, JSONResponse
except ImportError as e:                            # pragma: no cover
    raise ImportError('web UI needs the [web] extra: pip install "logoswap-studio[web]"') from e

from . import engine, __version__
from .jobs import JobError, job_from_dict
from .render import render_job

app = FastAPI(title='LogoSwap Studio', version=__version__)


def _to_tmp(data: bytes, suffix: str) -> str:
    f = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    f.write(data)
    f.close()
    return f.name


@app.get('/', response_class=HTMLResponse)
def index():
    path = os.path.join(os.path.dirname(__file__), 'web', 'index.html')
    with open(path, encoding='utf-8') as f:
        return f.read()


@app.post('/api/detect')
async def api_detect(image: UploadFile = File(...),
                     band: str = Form(None), min_w: int = Form(15), max_w: int = Form(200)):
    img = np.asarray(Image.open(io.BytesIO(await image.read())).convert('RGB')).astype(np.float32)
    b = tuple(int(v) for v in band.split(',')) if band else None
    hits = engine.detect(img, b, min_w, max_w)
    return {'hits': hits, 'note': 'proposals only -- seams, screws and panel '
                                  'edges are also dark-on-light; confirm by eye'}


@app.post('/api/swap')
async def api_swap(image: UploadFile = File(...), logo: UploadFile = File(...),
                   job: str = Form(...)):
    src = _to_tmp(await image.read(), os.path.splitext(image.filename or 'i.png')[1] or '.png')
    lg = _to_tmp(await logo.read(), os.path.splitext(logo.filename or 'l.png')[1] or '.png')
    out = tempfile.NamedTemporaryFile(suffix='.png', delete=False).name
    try:
        d = json.loads(job)
        d.update(src=src, logo=lg, out=out, sizes=None, keep_size=True)
        lines = []
        rep = render_job(job_from_dict(d), log=lines.append)
        rep['log'] = lines
        with open(out, 'rb') as f:
            png = f.read()
        return Response(content=png, media_type='image/png',
                        headers={'X-LogoSwap-Report': json.dumps(
                            {k: rep[k] for k in ('fit', 'ink_rgb', 'scale', 'log')})})
    except (JobError, engine.EngineError) as e:
        return JSONResponse({'error': str(e)}, status_code=422)
    finally:
        for p in (src, lg, out):
            try:
                os.unlink(p)
            except OSError:
                pass


def serve(host='127.0.0.1', port=8787):            # pragma: no cover
    import uvicorn
    print(f'LogoSwap Studio {__version__} -- http://{host}:{port}  (local only; '
          f'your images never leave this machine)')
    uvicorn.run(app, host=host, port=port, log_level='warning')
