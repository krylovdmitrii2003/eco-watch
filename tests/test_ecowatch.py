"""Проверки от обработки сигнала до отчёта, без сетевых запросов."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from ecowatch.__main__ import intervals, scan
from ecowatch.evaluate import calibrate, metrics, split
from ecowatch.model import HOP, RATE, WINDOW, Detector, read_audio, sustained, windows


@pytest.mark.parametrize(
    "size, n", [(10, 1), (WINDOW, 1), (WINDOW + HOP, 2), (80000, 10)]
)
def test_windows(size, n):
    frames = list(windows(np.ones(size, dtype="float32")))
    assert len(frames) == n
    assert all(len(w) == WINDOW for w in frames)
    assert np.count_nonzero(frames[-1]) == size - (n - 1) * HOP


def test_stereo_resampling(tmp_path):
    path = tmp_path / "stereo.wav"
    sf.write(path, np.tile([0.75, -0.25], (8000, 1)), 8000)
    x = read_audio(path)
    assert x.shape == (RATE,) and x.dtype == np.float32
    assert x.mean() == pytest.approx(0.25, abs=1e-3)


def test_persistence():
    assert not intervals([1], 0.9, 0.14)
    assert sustained([0.1, 0.9, 0.1]) == 0.1
    assert intervals([0.14, 0.14, 0.4, 0, 0.9, 0.9], 3.2, 0.14) == [[0, 3.2]]


def test_separated_events():
    assert intervals([1, 1, 0, 0, 1, 1], 3, 0.5) == [[0, 1.455], [1.92, 3]]


def test_real_model():
    detector = Detector()
    path = Path("data/demo/1-116765-A-41.wav")
    values = detector.scores(read_audio(path))
    assert detector.target == 341
    assert sustained(values) == pytest.approx(0.33203125, abs=0.01)
    assert intervals(values, 5, 0.14) == [[1.44, 3.375]]


def test_no_source_leak():
    frame = pd.DataFrame({"fold": [1, 2, 5], "src_file": [5, 6, 6]})
    assert split(frame).tolist() == ["dev", "excluded", "test"]
    results = pd.read_csv("reports/scores.csv")
    dev = results[results.split == "dev"]
    test = results[results.split == "test"]
    assert set(dev.src_file).isdisjoint(test.src_file)
    with pytest.raises(ValueError):
        calibrate(test)
    threshold, _ = calibrate(dev)
    assert threshold == 0.14
    assert (
        metrics(test, threshold)
        == json.loads(Path("reports/evaluation.json").read_text())["test"]
    )


def test_corrupt_file(tmp_path):
    bad = tmp_path / "broken.wav"
    bad.write_bytes(b"bad")
    out = tmp_path / "report"
    assert scan(bad, out, 0.14) == 1
    assert json.loads((out / "errors.json").read_text())[0]["file"] == bad.name
    assert (out / "alerts.jsonl").read_text() == ""


def test_demo(tmp_path):
    assert scan(Path("data/demo"), tmp_path, 0.14, demo=True) == 0
    assert json.loads((tmp_path / "alerts.jsonl").read_text())["start"] == 1.44
    assert len(pd.read_csv(tmp_path / "files.csv")) == 5
    assert "data:audio/wav;base64," in (tmp_path / "index.html").read_text(
        encoding="utf-8"
    )
