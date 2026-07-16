import pytest

from logoswap.jobs import JobError, job_from_dict


BASE = {'src': 'a.png', 'logo': 'l.png'}


def test_bare_box_shorthand():
    j = job_from_dict({**BASE, 'marks': [[10, 20, 30, 8]]})
    assert j.marks[0].box == (10, 20, 30, 8)
    assert j.marks[0].center == (25, 24)


def test_default_pad_derived_from_box():
    j = job_from_dict({**BASE, 'marks': [[10, 20, 30, 8]]})
    pw, ph = j.marks[0].resolved_pad()
    assert pw > 15 and ph > 4


def test_per_mark_pad_override():
    """Regression: pads were once per-job, so a narrow-but-tall patch was impossible."""
    j = job_from_dict({**BASE, 'marks': [
        {'box': [10, 20, 30, 8], 'pad': [8, 30]},    # narrow but TALL
        {'box': [100, 20, 30, 8]},
    ]})
    assert j.marks[0].resolved_pad() == (8, 30)
    assert j.marks[1].resolved_pad() != (8, 30)


def test_per_mark_rotate_independent():
    """Regression: rotate was once per-job; mark #2 silently inherited mark #1's angle."""
    j = job_from_dict({**BASE, 'marks': [
        {'box': [10, 20, 30, 8], 'rotate': [60, 0, 'auto']},
        {'box': [100, 150, 30, 8], 'rotate': [20, 0, -35]},
    ]})
    assert j.marks[0].rotate == (60.0, 0.0, 'auto')
    assert j.marks[1].rotate == (20.0, 0.0, -35.0)


def test_job_level_rotate_is_only_a_default():
    j = job_from_dict({**BASE, 'rotate': [45, 0, 'auto'], 'marks': [
        [10, 20, 30, 8],
        {'box': [100, 150, 30, 8], 'rotate': [70, 0, 12]},
    ]})
    assert j.marks[0].rotate == (45.0, 0.0, 'auto')
    assert j.marks[1].rotate == (70.0, 0.0, 12.0)


def test_add_rejects_auto_rz():
    with pytest.raises(JobError, match="auto"):
        job_from_dict({**BASE, 'add': [{'at': [50, 50], 'width': 40,
                                        'rotate': [45, 0, 'auto']}]})


def test_unknown_field_fails_loudly():
    with pytest.raises(JobError, match='rotat'):
        job_from_dict({**BASE, 'marks': [[1, 2, 3, 4]], 'rotat': [1, 2, 3]})


def test_underscore_comment_fields_allowed():
    j = job_from_dict({**BASE, 'marks': [[1, 2, 3, 4]],
                       '_why': 'black gloss lid, blue mark'})
    assert j.marks


def test_missing_logo():
    with pytest.raises(JobError, match='logo'):
        job_from_dict({'src': 'a.png', 'marks': [[1, 2, 3, 4]]})


def test_empty_job():
    with pytest.raises(JobError, match='nothing to do'):
        job_from_dict(BASE)


def test_bad_ink():
    with pytest.raises(JobError, match='ink'):
        job_from_dict({**BASE, 'marks': [[1, 2, 3, 4]], 'ink': 'navyish'})


def test_rgb_ink_and_defaults_layering():
    j = job_from_dict({'src': 'a.png', 'marks': [[1, 2, 3, 4]], 'ink': [24, 30, 87]},
                      defaults={'logo': 'l.png', 'shadow': True})
    assert j.ink == (24.0, 30.0, 87.0)
    assert j.logo == 'l.png' and j.shadow is True
