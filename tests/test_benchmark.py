"""Проверка равных оценок, разделения источников и сохранённых результатов."""

import pandas as pd
import pytest

from ecowatch.benchmark import compare, precision_recall


def test_ties():
    data = pd.DataFrame(
        {
            "category": ["chainsaw", "dog", "chainsaw"],
            "score": [0.8, 0.8, 0.2],
        }
    )
    curve = precision_recall(data, "score")
    assert curve.precision.tolist() == pytest.approx([0.5, 2 / 3])
    assert curve.recall.tolist() == [0.5, 1.0]
    pd.testing.assert_frame_equal(curve, precision_recall(data.iloc[::-1], "score"))


def test_disjoint_sources():
    data = pd.DataFrame({"split": ["dev", "test"], "src_file": [7, 7]})
    with pytest.raises(ValueError, match="Общий источник"):
        compare(data)


def test_published_results():
    data = pd.read_csv("reports/scores.csv")
    result = compare(data)
    saved = pd.read_csv("reports/benchmark.csv", index_col="rule")
    pd.testing.assert_frame_equal(result, saved, atol=1e-8)
    # Изменение меток теста не должно влиять на подбор порогов.
    changed = data.copy()
    mask = data.split.eq("test")
    changed.loc[mask, "category"] = data.loc[mask, "category"].shift(
        1, fill_value="dog"
    )
    pd.testing.assert_series_equal(result.threshold, compare(changed).threshold)
