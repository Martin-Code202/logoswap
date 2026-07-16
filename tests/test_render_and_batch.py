import json
import os

import numpy as np
from PIL import Image

import logoswap
from logoswap.batch import load_batch, run_batch
from logoswap.cli import main as cli_main
from tests.conftest import MARK_X, MARK_Y, MARK_W, MARK_H

MARK = [MARK_X, MARK_Y, MARK_W, MARK_H]


def test_swap_end_to_end(product_png, logo_png, tmp_path):
    out = str(tmp_path / 'out.png')
    rep = logoswap.swap(product_png, logo_png, marks=[MARK], ink='match',
                        scale=2, out=out)
    assert os.path.exists(out)
    src = Image.open(product_png)
    dst = Image.open(out)
    assert dst.size == src.size                      # keep_size honoured
    # new ink present where the mark was placed
    a = np.asarray(dst.convert('RGB')).astype(np.float32)
    band = a[MARK_Y - 4:MARK_Y + MARK_H + 4, MARK_X - 4:MARK_X + MARK_W + 4]
    assert band.min() < 120                          # dark strokes exist
    assert 'flat' in rep['fit'] or 'deg' in rep['fit']


def test_swap_3d_rotate_auto(product_png, logo_png, tmp_path):
    out = str(tmp_path / 'out3d.png')
    rep = logoswap.swap(product_png, logo_png, out=out, scale=2,
                        marks=[{'box': MARK, 'rotate': [55, 0, 'auto']}])
    assert os.path.exists(out)
    assert rep['fit'].startswith('3D 55/0/')


def test_scale_raised_to_legibility_floor(product_png, logo_png, tmp_path):
    rep = logoswap.swap(product_png, logo_png, out=str(tmp_path / 'o.png'),
                        marks=[{'box': MARK, 'width': 4}], scale=1)
    assert rep['scale'] > 1                          # 4px mark cannot hold strokes at 1x


def test_batch_partial_failure(product_png, logo_png, tmp_path):
    batch = {
        'defaults': {'logo': logo_png, 'ink': 'match', 'scale': 2},
        'jobs': [
            {'src': product_png, 'marks': [MARK], 'id': 'good'},
            {'src': str(tmp_path / 'missing.png'), 'marks': [MARK], 'id': 'bad'},
        ],
    }
    bp = tmp_path / 'batch.json'
    bp.write_text(json.dumps(batch))
    jobs, _ = load_batch(str(bp))
    out_dir = str(tmp_path / 'staged')
    report = run_batch(jobs, out_dir)
    assert os.path.exists(os.path.join(out_dir, 'report.json'))
    by_id = {r['id']: r for r in report}
    assert 'error' not in by_id['good'] and os.path.exists(by_id['good']['out'][0])
    assert 'error' in by_id['bad']


def test_cli_batch_exit_codes(product_png, logo_png, tmp_path, capsys):
    bp = tmp_path / 'b.json'
    bp.write_text(json.dumps({'defaults': {'logo': logo_png, 'scale': 2},
                              'jobs': [{'src': product_png, 'marks': [MARK]}]}))
    rc = cli_main(['batch', str(bp), '--out', str(tmp_path / 's')])
    assert rc == 0
    assert 'staged 1/1' in capsys.readouterr().out


def test_cli_detect(product_png, capsys):
    rc = cli_main(['detect', '--src', product_png])
    assert rc == 0
    assert '--mark' in capsys.readouterr().out


def test_cli_invalid_job(product_png, logo_png, capsys):
    rc = cli_main(['swap', '--src', product_png, '--logo', logo_png])
    assert rc == 2
    assert 'invalid job' in capsys.readouterr().err
