"""Проверки группировки, агрегации и изоляции внешней выборки."""

import pandas as pd
import pytest

from ecowatch.benchmark import (
    AGGREGATIONS,
    cross_validate,
    group_folds,
    prepare,
    summarize,
)


@pytest.fixture(scope="module")
def data():
    return pd.read_csv("reports/scores.csv")


@pytest.fixture(scope="module")
def folds(data):
    return cross_validate(data)


def test_groups(data):
    groups = group_folds(data)
    assert groups.groupby(data.src_file).nunique().eq(1).all()
    assert groups.ne(data.fold).sum() == 5
    assert data.category.eq("chainsaw").groupby(groups).sum().eq(8).all()
    shuffled = data.sample(frac=1, random_state=17)
    pd.testing.assert_series_equal(groups, group_folds(shuffled).sort_index())


def test_aggregation(data):
    row = data.iloc[:1].copy()
    for i, value in enumerate([0.9, 0.1, 0.6, 0.3, 0, 0, 0, 0, 0, 0]):
        row[f"w{i}"] = value
    row["max_score"] = 0.9
    row["score"] = 0.3
    assert prepare(row).top3.item() == pytest.approx(0.6)
    with pytest.raises(ValueError, match="Агрегации"):
        prepare(row.assign(score=0.9))


def test_external_labels_do_not_affect_selection(data, folds):
    # Переставляем метки лишь в одном внешнем фолде с общими исходниками.
    changed = data.copy()
    mask = group_folds(data).eq(4)
    changed.loc[mask, "category"] = data.loc[mask, "category"].shift(
        12, fill_value="dog"
    )
    before = folds.loc[folds.fold == 4]
    after = cross_validate(changed).query("fold == 4")
    cols = ["rule", "aggregation", "threshold", "inner_f2"]
    pd.testing.assert_frame_equal(before[cols], after[cols])
    assert not before.tp.equals(after.tp)


def test_nested_results(folds):
    for _, part in folds.groupby("fold"):
        rules = part.set_index("rule")
        winner = rules.loc[list(AGGREGATIONS), "inner_f2"].idxmax()
        pd.testing.assert_series_equal(
            rules.loc[winner], rules.loc["selected"], check_names=False
        )
    assert folds.groupby("rule").files.sum().eq(2000).all()
    assert folds.groupby("rule").sources.sum().eq(1524).all()
    saved = pd.read_csv("reports/cv_folds.csv")
    summary = pd.read_csv("reports/cv_summary.csv", index_col="rule")
    pd.testing.assert_frame_equal(folds, saved, atol=1e-8, rtol=0)
    pd.testing.assert_frame_equal(summarize(folds), summary, atol=1e-8, rtol=0)
