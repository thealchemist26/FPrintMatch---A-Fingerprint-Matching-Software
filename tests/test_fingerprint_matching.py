"""Run with `python -m pytest tests`. Uses synthetic ridge patterns, not real fingerprints."""
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import gaussian_filter, rotate

NOTEBOOK = Path(__file__).resolve().parent.parent / "Fingerprint_Matching.ipynb"


@pytest.fixture(scope="module")
def module():
    source = "".join(json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"][0]["source"])
    namespace = {"__name__": "fprintmatch"}
    exec(source, namespace)
    return namespace


def ridge_pattern(seed, size=300):
    rng = np.random.default_rng(seed)
    warp = gaussian_filter(rng.normal(size=(size, size)), 25)
    y, x = np.mgrid[:size, :size]
    distance = np.hypot(x - rng.uniform(80, 220), (y - rng.uniform(80, 220)) * rng.uniform(0.6, 1))
    return np.sin(distance / 1.5 + warp / warp.std() * 4)


def scan(pattern, seed, angle=0, shift=(0, 0)):
    """A noisy image of the pattern, turned and moved."""
    moved = np.roll(rotate(pattern, angle, reshape=False, mode="reflect"), shift, (0, 1))
    noisy = moved + np.random.default_rng(seed).normal(0, 0.8, pattern.shape)
    return ((noisy - noisy.min()) / np.ptp(noisy) * 255).astype(np.uint8)


def test_matching_prints_score_higher_than_different_prints(module):
    compare = module["compare_fingerprints"]
    patterns = [ridge_pattern(seed) for seed in range(4)]
    placed = [(0, (0, 0)), (6, (15, -10)), (-12, (-20, 5)), (17, (10, 10))]
    same, different = [], []
    for i, (angle, shift) in enumerate(placed):
        sample = scan(patterns[i], 100 + i, angle, shift) / 255
        same.append(compare(scan(patterns[i], i) / 255, sample)[0])
        different.append(compare(scan(patterns[i - 1], 200 + i) / 255, sample)[0])
    assert min(same) > 65
    assert max(different) < 50


def test_buttons(module, capsys, monkeypatch):
    app = module["FingerprintMatcher"]()

    def upload(widget, image):
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, "PNG")
        widget.value = ({"name": "print.png", "type": "image/png", "size": 1,
                         "content": memoryview(buffer.getvalue()), "last_modified": datetime.now(timezone.utc)},)

    monkeypatch.setattr(module["plt"], "show", lambda: None)
    app.match_btn.click()
    assert "Please process images first" in capsys.readouterr().out
    upload(app.ref_upload, scan(ridge_pattern(0), 1))
    upload(app.samp_upload, scan(ridge_pattern(0), 2, angle=4))
    app.process_btn.click()
    app.match_btn.click()
    output = capsys.readouterr().out
    assert "processed successfully" in output
    assert "Similarity Score" in output
