"""Сравнение правил отбора на сохранённых результатах ESC-50."""

from pathlib import Path

import pandas as pd

from .evaluate import calibrate, metrics

METHODS = {"rms": "RMS", "max_score": "YAMNet · максимум", "score": "EcoWatch · пара"}


def precision_recall(frame, column):
    """Добавляем одинаковые оценки одновременно, без сортировки по меткам."""
    labels = frame.category.eq("chainsaw")
    if not labels.any():
        raise ValueError("Для расчёта полноты нужны положительные примеры")
    groups = (
        labels.groupby(frame[column]).agg(["sum", "size"]).sort_index(ascending=False)
    )
    totals = groups.cumsum()
    return pd.DataFrame(
        {
            "precision": totals["sum"] / totals["size"],
            "recall": totals["sum"] / labels.sum(),
        }
    )


def compare(frame):
    """Для каждого правила настраиваем свой порог только на dev."""
    dev = frame.loc[frame.split == "dev"]
    test = frame.loc[frame.split == "test"]
    if set(dev.src_file).intersection(test.src_file):
        raise ValueError("Общий источник в dev и test")
    rows = []
    for column in METHODS:
        threshold, _ = calibrate(dev.assign(score=dev[column]))
        stats = metrics(test.assign(score=test[column]), threshold)
        curve = precision_recall(test, column)
        # AP — сумма значений precision, взвешенных приростами recall.
        delta = curve.recall.diff().fillna(curve.recall.iloc[0])
        ap = (curve.precision * delta).sum()
        rows.append(
            {
                "rule": column,
                "threshold": threshold,
                "alerts": stats["tp"] + stats["fp"],
                **stats,
                "ap": ap,
            }
        )
    return pd.DataFrame(rows).set_index("rule")


def main():
    directory = Path("reports")
    result = compare(pd.read_csv(directory / "scores.csv"))
    result.to_csv(directory / "benchmark.csv", float_format="%.8f")
    print(result.round(4).to_string())


if __name__ == "__main__":
    main()
