import numpy as np
import pytest

from inspectline import drift
from inspectline.fixture import checkerboard


def px(values):
    return np.array([[values]], np.uint8).repeat(3, axis=0).reshape(1, len(values), 1).repeat(3, axis=2)


def test_shift_bytes():
    a = np.array([[[250, 20, 250]]], np.uint8)
    assert drift.perturb(a, "bright", "x").tolist() == [[[255, 60, 255]]]
    c = np.array([[[0, 128, 0]]], np.uint8)
    assert drift.perturb(c, "contrast", "x").tolist() == [[[51, 128, 51]]]
    img = checkerboard(96, 128, size=32)
    n1, n2 = drift.perturb(img, "noise", "id-1"), drift.perturb(img, "noise", "id-1")
    assert n1.dtype == np.uint8 and (n1 == n2).all() and not (n1 == img).all()
    assert not (drift.perturb(img, "noise", "id-2") == n1).all()
    assert (drift.perturb(img, "clean", "x") == img).all()
    b = drift.perturb(img, "blur", "x")
    assert b.shape == img.shape and b.dtype == np.uint8 and b.std() < img.std()
    with pytest.raises(ValueError):
        drift.perturb(img, "fog", "x")
    assert drift.CONDITIONS == ("clean", "bright", "blur", "noise", "contrast")


def test_luminance_stats():
    flat = np.full((300, 200, 3), 51, np.uint8)
    s = drift.luminance_stats(flat)
    assert s.shape == (3,) and abs(s[0] - 0.2) < 1e-6 and s[1] == 0 and s[2] == 0
    s2 = drift.luminance_stats(checkerboard(0, 255))
    assert abs(s2[0] - 0.5) < 1e-3 and s2[2] > 0


def make_rows(n, start=0, shift=None):
    rows = []
    for i in range(start, start + n):
        img = checkerboard(90 + i % 7, 130 + i % 5)
        if shift:
            img = drift.perturb(img, shift, f"r{i}")
        e = np.zeros(512, np.float32)
        e[0], e[1 + i % 3] = 1.0, 0.05
        rows.append({"id": f"r{i:03d}", "stats": drift.luminance_stats(img), "embedding": e / np.linalg.norm(e)})
    return rows


def test_known_mean_shift():
    ref = drift.fit_reference(make_rows(40), make_rows(40, 40))
    assert set(ref) >= {"stats_mean", "stats_std", "emb_mean", "stats_scale", "emb_scale", "threshold"}
    assert min(ref["stats_std"]) >= 0.005 and ref["stats_scale"] >= 1e-6
    clean = drift.score_window(ref, make_rows(20, 100))
    shifted = drift.score_window(ref, make_rows(20, 100, shift="bright"))
    assert shifted["alert"] is True and shifted["score"] > ref["threshold"]
    assert shifted["stats_distance"] > clean["stats_distance"]
    assert set(clean) == {"count", "stats_distance", "embedding_distance", "score", "threshold", "alert"}


def test_reference_is_deterministic_and_jsonable():
    import json

    a = drift.fit_reference(make_rows(40), make_rows(40, 40))
    b = drift.fit_reference(make_rows(40), list(reversed(make_rows(40, 40))))
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)  # val sorted by id, seed 43


def test_threshold_strict_and_warmup():
    ref = drift.fit_reference(make_rows(40), make_rows(40, 40))
    w = make_rows(20, 200, shift="contrast")
    s = drift.score_window(ref, w)["score"]
    assert drift.score_window(dict(ref, threshold=s), w)["alert"] is False
    assert drift.score_window(dict(ref, threshold=s * 0.999), w)["alert"] is True
    warm = drift.score_window(ref, w[:19])
    assert warm == {"count": 19, "stats_distance": None, "embedding_distance": None, "score": None,
                    "threshold": ref["threshold"], "alert": False}


def test_paired_windows():
    from inspectline import evaluate as E

    good = [f"g{i:02d}" for i in range(30)]
    w1 = E.draw_windows(good, 100, 45)
    assert w1 == E.draw_windows(list(reversed(good)), 100, 45)
    assert len(w1) == 100 and all(len(set(w)) == 20 for w in w1)
    rows = [{"id": i, "category": "carpet", "split": "test", "condition": c, "defect": "good",
             "stats": [0.5, 0.1, 0.01], "embedding": [1.0] + [0.0] * 511}
            for i in good for c in drift.CONDITIONS]
    per = E.window_rows(rows, w1[0])
    assert set(per) == set(drift.CONDITIONS)
    ids = [sorted(r["id"] for r in per[c]) for c in drift.CONDITIONS]
    assert all(x == ids[0] for x in ids) and sorted(w1[0]) == ids[0]
