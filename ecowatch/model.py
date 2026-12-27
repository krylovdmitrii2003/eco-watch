"""Подготовка сигнала и запуск официальной модели YAMNet."""

from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf
from ai_edge_litert.interpreter import Interpreter
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "data/yamnet.tflite"
DIGEST = "4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf"
RATE = 16000
WINDOW = 15600
HOP = 7680


def resampled_audio(path):
    """Переводим PCM в моно float32 и приводим частоту к 16 кГц."""
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Пустая запись или некорректные отсчёты")
    mono = x.mean(axis=1)
    if rate != RATE:
        mono = resample_poly(mono, RATE, rate)
    return mono


def read_audio(path):
    """Ограничиваем амплитуду диапазоном входа YAMNet."""
    return np.clip(resampled_audio(path), -1, 1)


def windows(x):
    """Покрываем хвост одним неполным окном с нулевым дополнением."""
    if not len(x):
        raise ValueError("Пустой сигнал")
    for start in range(0, len(x), HOP):
        frame = x[start : start + WINDOW]
        if len(frame) < WINDOW:
            frame = np.pad(frame, (0, WINDOW - len(frame)))
        yield frame
        if start + WINDOW >= len(x):
            break


class Detector:
    """Один интерпретатор используется повторно для всех файлов."""

    def __init__(self, path=MODEL):
        if sha256(path.read_bytes()).hexdigest() != DIGEST:
            raise ValueError("Контрольная сумма YAMNet не совпадает")
        with ZipFile(path) as archive:
            labels = archive.read("yamnet_label_list.txt").decode().splitlines()
        self.target = labels.index("Chainsaw")
        self.engine = Interpreter(model_path=str(path), num_threads=1)
        self.engine.allocate_tensors()
        inp = self.engine.get_input_details()[0]
        out = self.engine.get_output_details()[0]
        if tuple(inp["shape"]) != (WINDOW,) or tuple(out["shape"]) != (1, len(labels)):
            raise ValueError("Модель не соответствует формату YAMNet")
        self.input_id = inp["index"]
        self.output_id = out["index"]

    def predict(self, frame):
        self.engine.set_tensor(self.input_id, frame)
        self.engine.invoke()
        return self.engine.get_tensor(self.output_id)[0]

    def scores(self, x):
        return np.array([self.predict(w)[self.target] for w in windows(x)])


def sustained(scores):
    """Оценка самой сильной пары соседних окон по более слабому из двух."""
    if len(scores) < 2:
        return 0.0
    return float(np.minimum(scores[:-1], scores[1:]).max())
