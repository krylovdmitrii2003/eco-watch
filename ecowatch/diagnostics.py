"""Акустические характеристики и ошибки на внешних фолдах."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

from .benchmark import AGGREGATIONS, group_folds, prepare
from .evaluate import DATA
from .model import RATE, resampled_audio


def describe_audio(path, expected_hash):
    """Считаем превышения до ограничения, спектр — на входе модели."""
    raw = resampled_audio(path)
    x = np.clip(raw, -1, 1)
    if sha256(x.tobytes()).hexdigest() != expected_hash:
        raise ValueError(f"Сигнал отличается от использованного при оценке: {path}")
    freq, power = welch(x, fs=RATE, nperseg=1024)
    if not power.sum():
        raise ValueError(f"Нулевая мощность сигнала: {path}")
    return {
        "filename": path.name,
        "clipped_samples": int((np.abs(raw) > 1).sum()),
        "samples": len(raw),
        "centroid_hz": np.average(freq, weights=power),
    }


def decisions(frame, folds):
    """Для каждого файла используем только порог его внешнего фолда."""
    data = prepare(frame)
    groups = group_folds(data)
    thresholds = folds.pivot(index="fold", columns="rule", values="threshold")
    result = data[["filename", "category", "src_file"]].assign(cv_fold=groups)
    for rule in AGGREGATIONS:
        cut = groups.map(thresholds[rule])
        if not cut.between(0.01, 0.99).all():
            raise ValueError("Отсутствует корректный внешний порог")
        result[rule] = data[rule].ge(cut)
    return result


def main():
    directory = Path("reports")
    frame = pd.read_csv(directory / "scores.csv")
    records = [
        describe_audio(DATA / "audio" / row.filename, row.audio_hash)
        for row in frame.itertuples()
    ]
    outputs = decisions(frame, pd.read_csv(directory / "cv_folds.csv"))
    results = outputs.merge(pd.DataFrame(records), on="filename", validate="one_to_one")
    results.to_csv(directory / "diagnostics.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
