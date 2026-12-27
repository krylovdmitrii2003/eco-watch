"""Сверка двух интерфейсов YAMNet на одинаковых окнах демозаписей."""

import csv
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.components.containers import AudioData

from ecowatch.model import MODEL, RATE, Detector, read_audio, windows


def main():
    detector = Detector()
    paths = sorted(Path("data/demo").glob("*.wav"))
    if not paths:
        raise FileNotFoundError("Нет демонстрационных WAV")
    rows = []
    with mp.tasks.audio.AudioClassifier.create_from_model_path(
        str(MODEL)
    ) as classifier:
        for path in paths:
            for i, frame in enumerate(windows(read_audio(path))):
                clip = AudioData.create_from_array(frame, RATE)
                result = classifier.classify(clip)
                labels = result[0].classifications[0].categories
                other = next(c.score for c in labels if c.category_name == "Chainsaw")
                lite = float(detector.predict(frame)[detector.target])
                rows.append([path.name, i, lite, other, abs(lite - other)])
    with Path("reports/prototypes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "window", "litert", "mediapipe", "abs_diff"])
        writer.writerows(rows)
    print(f"Окон {len(rows)}, максимальное отклонение {max(r[-1] for r in rows)}")
    np.testing.assert_allclose([r[2] for r in rows], [r[3] for r in rows], atol=1 / 256)


if __name__ == "__main__":
    main()
