"""Воспроизводимый эксперимент на ESC-50. Запуск из корня проекта."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from .model import Detector, read_audio, sustained

DATA = Path("data/esc50")
META = "ca660da60191a97de289983a05821c9382d852a38a2ba8428980816b68cf6246"


def split(meta):
    """Тест сохраняем целиком. Из разработки исключаем общие источники."""
    test = meta.fold.isin([4, 5])
    shared = meta.src_file.isin(meta.loc[test, "src_file"])
    return np.select([test, shared], ["test", "excluded"], default="dev")


def metrics(frame, threshold):
    y = frame.category.eq("chainsaw")
    pred = frame.score.ge(threshold)
    tp = int((y & pred).sum())
    fp = int((~y & pred).sum())
    fn = int((y & ~pred).sum())
    tn = len(y) - tp - fp - fn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f2": 5 * tp / max(1, 5 * tp + 4 * fn + fp),
    }


def calibrate(dev):
    """При равном F2 выбираем более строгий порог, используя только dev."""
    if not dev.split.eq("dev").all() or dev.empty:
        raise ValueError("Для настройки порога допустима только часть dev")
    grid = pd.DataFrame(
        [dict(threshold=i / 100, **metrics(dev, i / 100)) for i in range(1, 100)]
    )
    best = grid.sort_values(["f2", "threshold"]).iloc[-1]
    return float(best.threshold), grid


def infer(meta, folder):
    detector = Detector()
    rows = []
    for name in meta.filename:
        path = folder / name
        info = sf.info(path)
        if (info.frames, info.samplerate, info.channels) != (220500, 44100, 1):
            raise ValueError(f"Неверный формат ESC-50: {name}")
        x = read_audio(path)
        scores = detector.scores(x)
        rows.append(
            dict(
                filename=name,
                audio_hash=sha256(x.tobytes()).hexdigest(),
                rms=float(np.sqrt(np.mean(x**2))),
                peak=float(np.abs(x).max()),
                score=sustained(scores),
                max_score=float(scores.max()),
                **{f"w{i}": float(s) for i, s in enumerate(scores)},
            )
        )
    return meta.merge(pd.DataFrame(rows), on="filename", validate="one_to_one")


def main():
    source = DATA / "meta/esc50.csv"
    if sha256(source.read_bytes()).hexdigest() != META:
        raise ValueError("Ожидалась зафиксированная версия ESC-50")
    meta = pd.read_csv(source)
    if meta.isna().any().any() or meta.filename.duplicated().any():
        raise ValueError("Нарушена целостность метаданных")
    result = infer(meta, DATA / "audio")
    result["split"] = split(result)
    if result.audio_hash.duplicated().any():
        raise ValueError("Найдены идентичные сигналы. Проверьте разделение.")
    dev = result[result.split == "dev"]
    test = result[result.split == "test"]
    threshold, grid = calibrate(dev)
    output = Path("reports")
    output.mkdir(exist_ok=True)
    result.to_csv(output / "scores.csv", index=False)
    grid.to_csv(output / "thresholds.csv", index=False)
    report = {
        "threshold": threshold,
        "dev": metrics(dev, threshold),
        "test": metrics(test, threshold),
    }
    summary = json.dumps(report, indent=2)
    (output / "evaluation.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
