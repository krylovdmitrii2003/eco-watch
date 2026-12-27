"""Сравнение правил отбора на сохранённых результатах ESC-50."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import calibrate, metrics

# При равном среднем F₂ приоритет у первого из сравниваемых правил.
AGGREGATIONS = {
    "max_score": "YAMNet · максимум",
    "top3": "YAMNet · топ-3",
    "score": "EcoWatch · пара",
}
METHODS = {"rms": "RMS", **AGGREGATIONS}
SELECTED = "selected"
FOLDS = (1, 2, 3, 4, 5)


def prepare(frame):
    """Десять окон на пятисекундный файл. Метки при агрегации не нужны."""
    windows = frame[[f"w{i}" for i in range(10)]].to_numpy(dtype=float)
    if not np.isfinite(windows).all() or not np.isfinite(frame.rms).all():
        raise ValueError("Некорректные оценки")
    pair = np.minimum(windows[:, :-1], windows[:, 1:]).max(axis=1)
    if not (
        np.array_equal(frame.score, pair)
        and np.array_equal(frame.max_score, windows.max(axis=1))
    ):
        raise ValueError("Агрегации не совпадают с оценками окон")
    return frame.assign(top3=np.sort(windows, axis=1)[:, -3:].mean(axis=1))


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


def evaluate_rule(test, column, threshold):
    """Метрики по файлам на пороге и по всей кривой precision–recall."""
    stats = metrics(test.assign(score=test[column]), threshold)
    curve = precision_recall(test, column)
    delta = curve.recall.diff().fillna(curve.recall.iloc[0])
    return {
        "threshold": threshold,
        "alerts": stats["tp"] + stats["fp"],
        **stats,
        "ap": (curve.precision * delta).sum(),
    }


def compare(frame):
    """Первоначальное разбиение 1–3 / 4–5 для сопоставления с демо."""
    dev = frame.loc[frame.split == "dev"]
    test = frame.loc[frame.split == "test"]
    if set(dev.src_file).intersection(test.src_file):
        raise ValueError("Общий источник в dev и test")
    data = prepare(frame)
    train = data.loc[data.split == "dev"]
    holdout = data.loc[data.split == "test"]
    rows = []
    for column in METHODS:
        threshold, _ = calibrate(train.assign(score=train[column]))
        stats = evaluate_rule(holdout, column, threshold)
        rows.append({"rule": column, **stats})
    return pd.DataFrame(rows).set_index("rule")


def group_folds(frame):
    """Все фрагменты источника закрепляем за его первым фолдом ESC-50."""
    if (
        frame[["src_file", "fold", "category", "filename"]].isna().any().any()
        or frame.filename.duplicated().any()
        or not frame.fold.isin(FOLDS).all()
    ):
        raise ValueError("Проверьте метаданные ESC-50")
    groups = frame.groupby("src_file").fold.transform("min")
    counts = frame.category.eq("chainsaw").groupby(groups).nunique()
    if set(counts.index) != set(FOLDS) or counts.min() < 2:
        raise ValueError("В каждом фолде нужны оба класса")
    return groups


def cross_validate(frame):
    """Внешние фолды оценивают фиксированные правила и процедуру выбора."""
    data = prepare(frame)
    groups = group_folds(data)
    parts = {k: data.loc[groups == k] for k in FOLDS}

    @lru_cache(maxsize=None)
    def fit(column, train_folds):
        # Кэш локален для запуска. Ключ содержит только фолды настройки.
        train = pd.concat([parts[k] for k in train_folds])
        dev = train.assign(score=train[column], split="dev")
        return calibrate(dev)[0]

    rows = []
    for outer in FOLDS:
        train = tuple(k for k in FOLDS if k != outer)
        inner_f2 = {}
        for column in AGGREGATIONS:
            values = []
            for inner in train:
                threshold = fit(column, tuple(k for k in train if k != inner))
                val = parts[inner]
                values.append(metrics(val.assign(score=val[column]), threshold)["f2"])
            inner_f2[column] = np.mean(values)
        winner = max(inner_f2, key=inner_f2.get)

        test = parts[outer]
        for rule, column in [(c, c) for c in METHODS] + [(SELECTED, winner)]:
            threshold = fit(column, train)
            rows.append(
                {
                    "fold": outer,
                    "rule": rule,
                    "aggregation": column,
                    "files": len(test),
                    "sources": test.src_file.nunique(),
                    "inner_f2": inner_f2.get(column, np.nan),
                    **evaluate_rule(test, column, threshold),
                }
            )
    return pd.DataFrame(rows)


def summarize(folds):
    """Равный вес фолдов для метрик, суммарная нагрузка для инспектора."""
    grouped = folds.groupby("rule", sort=False)
    counts = grouped[["alerts", "tp", "fp", "fn", "tn"]].sum()
    scores = grouped[["precision", "recall", "f2", "ap"]].agg(["mean", "std"])
    scores.columns = ["_".join(key) for key in scores.columns]
    return counts.join(scores)


def main():
    directory = Path("reports")
    frame = pd.read_csv(directory / "scores.csv")
    result = compare(frame)
    folds = cross_validate(frame)
    summary = summarize(folds)
    result.to_csv(directory / "benchmark.csv", float_format="%.8f")
    folds.to_csv(directory / "cv_folds.csv", index=False, float_format="%.8f")
    summary.to_csv(directory / "cv_summary.csv", float_format="%.8f")
    print(result.round(4).to_string())
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
