"""Стресс-тест фиксированных правил демо на синтетических смесях ESC-50."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .benchmark import AGGREGATIONS, compare
from .evaluate import DATA, META, split
from .model import Detector, read_audio, sustained

LEVELS = (20, 10, 5, 0, -5)
BACKGROUNDS = ("rain", "wind")
REPORTS = Path("reports")


def mix(signal, noise, snr_db):
    """Возвращаем смесь и два контроля с одинаковым общим ослаблением."""
    if signal.shape != noise.shape or signal.ndim != 1 or not signal.size:
        raise ValueError("Нужны два одномерных сигнала одинаковой длины")
    powers = np.array([np.mean(x**2) for x in (signal, noise)])
    if not np.isfinite(powers).all() or powers.min() <= 0:
        raise ValueError("Для SNR нужна положительная конечная мощность")
    scale = float(np.sqrt(powers[0] / powers[1])) * 10 ** (-snr_db / 20)
    background = noise * scale
    combined = signal + background
    gain = max(1.0, *(float(np.abs(x).max()) for x in (combined, signal, background)))
    return combined / gain, signal / gain, background / gain


def aggregate(scores):
    """Те же три оценки файла, что и в основном сравнении."""
    return {
        "max_score": float(scores.max()),
        "top3": float(np.sort(scores.astype(float))[-3:].mean()),
        "score": sustained(scores),
    }


def run_condition(task):
    """Один процесс обрабатывает все пары для одного фона и уровня SNR."""
    kind, level, targets, backgrounds = task
    detector = Detector()
    audio = {name: read_audio(DATA / "audio" / name) for name in targets + backgrounds}
    rows = []
    for target in targets:
        for background in backgrounds:
            signals = mix(audio[target], audio[background], level)
            row = {
                "target_file": target,
                "noise_file": background,
                "noise": kind,
                "snr_db": level,
            }
            for label, x in zip(("mixed", "clean", "background"), signals, strict=True):
                values = aggregate(detector.scores(x))
                row.update({f"{label}_{key}": value for key, value in values.items()})
            rows.append(row)
    return rows


def design(frame):
    """Обе составляющие берём только из исходного теста."""
    test = frame.loc[split(frame) == "test"]

    def files(label):
        return sorted(test.loc[test.category.eq(label), "filename"])

    return [
        (kind, level, files("chainsaw"), files(kind))
        for kind in BACKGROUNDS
        for level in LEVELS
    ]


def summarize_noise(trials, thresholds):
    """Парные потери и новые срабатывания относительно чистого контроля."""
    rows = []
    for (kind, level), group in trials.groupby(["noise", "snr_db"], sort=False):
        for rule in AGGREGATIONS:
            cut = thresholds[rule]
            clean = group[f"clean_{rule}"].ge(cut)
            mixed = group[f"mixed_{rule}"].ge(cut)
            background = group[f"background_{rule}"].ge(cut)
            rows.append(
                {
                    "noise": kind,
                    "snr_db": level,
                    "rule": rule,
                    "threshold": cut,
                    "pairs": len(group),
                    "clean_hits": clean.sum(),
                    "mixed_hits": mixed.sum(),
                    "lost": (clean & ~mixed).sum(),
                    "gained": (~clean & mixed).sum(),
                    "background_hits": background.sum(),
                    "recall": mixed.mean(),
                }
            )
    return pd.DataFrame(rows)


def main():
    source = Path("data/esc50.csv")
    if sha256(source.read_bytes()).hexdigest() != META:
        raise ValueError("Ожидалась зафиксированная версия ESC-50")
    frame = pd.read_csv(REPORTS / "scores.csv")
    meta = pd.read_csv(source)
    pd.testing.assert_frame_equal(frame[meta.columns], meta)
    if not np.array_equal(frame.split, split(meta)):
        raise ValueError("Изменилось исходное разбиение")
    thresholds = compare(frame).threshold
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for result in pool.map(run_condition, design(meta)):
            rows.extend(result)
            print(result[0]["noise"], result[0]["snr_db"], len(result), flush=True)
    trials = pd.DataFrame(rows)
    trials.to_csv(REPORTS / "noise_trials.csv", index=False)
    summary = summarize_noise(trials, thresholds)
    summary.to_csv(REPORTS / "noise_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
