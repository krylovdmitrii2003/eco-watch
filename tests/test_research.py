"""Проверки акустической диагностики и эксперимента с шумом без архива."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from ecowatch.benchmark import AGGREGATIONS, prepare
from ecowatch.diagnostics import decisions
from ecowatch.noise import LEVELS, aggregate, design, mix, summarize_noise


@pytest.mark.parametrize("level", LEVELS)
def test_mix(level):
    x = np.array([1, 0.9, -1, 0], dtype=np.float32)
    n = np.array([0.85, 0.4, -0.5, 0.3], dtype=np.float32)
    combined, clean, background = mix(x, n, level)
    assert np.abs(combined).max() <= 1
    assert combined.dtype == np.float32
    np.testing.assert_allclose(combined, clean + background, atol=1e-6)
    snr = 10 * np.log10(np.mean(clean**2) / np.mean(background**2))
    assert snr == pytest.approx(level, abs=1e-5)


def test_invalid_mix():
    for invalid in [np.zeros(3), np.ones(2), np.full(3, np.nan)]:
        with pytest.raises(ValueError):
            mix(np.ones(3), invalid, 0)


def test_aggregations():
    data = prepare(pd.read_csv("reports/scores.csv"))
    windows = data[[f"w{i}" for i in range(10)]].to_numpy()
    values = pd.DataFrame([aggregate(row) for row in windows])
    pd.testing.assert_frame_equal(data[list(AGGREGATIONS)], values)


def test_noise_report():
    meta = pd.read_csv("data/esc50.csv")
    trials = pd.read_csv("reports/noise_trials.csv")
    columns = ["noise", "snr_db", "target_file", "noise_file"]
    expected = {
        (kind, level, target, noise)
        for kind, level, targets, noises in design(meta)
        for target, noise in product(targets, noises)
    }
    assert len(trials) == len(expected) == 2560
    assert set(trials[columns].itertuples(index=False, name=None)) == expected
    assert not trials.isna().any().any()
    assert set(trials.target_file) | set(trials.noise_file) <= set(
        meta.loc[meta.fold >= 4, "filename"]
    )
    thresholds = pd.read_csv("reports/benchmark.csv", index_col="rule").threshold
    summary = summarize_noise(trials, thresholds)
    pd.testing.assert_frame_equal(summary, pd.read_csv("reports/noise_summary.csv"))
    assert (summary.clean_hits - summary.lost + summary.gained).equals(
        summary.mixed_hits
    )


def test_diagnostics():
    data = pd.read_csv("reports/scores.csv")
    folds = pd.read_csv("reports/cv_folds.csv")
    outputs = decisions(data, folds)
    saved = pd.read_csv("reports/diagnostics.csv")
    pd.testing.assert_frame_equal(outputs, saved[outputs.columns])
    assert saved.centroid_hz.between(0, 8000).all()
    assert saved.clipped_samples.between(0, saved.samples).all()
    target = data.category.eq("chainsaw")
    for rule in AGGREGATIONS:
        by_fold = folds[folds.rule.eq(rule)].set_index("fold")
        for label, mask in [("tp", target), ("fp", ~target)]:
            counts = (mask & outputs[rule]).groupby(outputs.cv_fold).sum()
            assert counts.equals(by_fold[label])
