"""Пакетный анализ WAV, локальные оповещения и интерактивный отчёт."""

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

from .model import HOP, RATE, ROOT, WINDOW, Detector, read_audio, sustained


def intervals(scores, duration, threshold):
    """Объединяем перекрывающиеся пары в один интервал для прослушивания."""
    events = []
    for i, (a, b) in enumerate(itertools.pairwise(scores)):
        if min(a, b) < threshold:
            continue
        start = i * HOP / RATE
        end = min(duration, ((i + 1) * HOP + WINDOW) / RATE)
        if events and events[-1][1] >= start:
            events[-1][1] = end
        else:
            events.append([start, end])
    return events


def render(records, threshold, path, *, demo=False):
    """Данные вставляем как JSON, исключая HTML-разметку из имён файлов."""
    template = (ROOT / "ecowatch/report.html").read_text(encoding="utf-8")
    payload = {"records": records, "threshold": threshold, "demo": demo}
    if demo:
        with (ROOT / "reports/scores.csv").open(encoding="utf-8") as f:
            payload["test"] = [
                [row["filename"], row["category"], float(row["score"])]
                for row in csv.DictReader(f)
                if row["split"] == "test"
            ]
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace(
        "<", "\\u003c"
    )
    path.write_text(template.replace("/*DATA*/", data), encoding="utf-8")


def scan(source, output, threshold, demo=False):
    """Файлы обрабатываются по одному. Ошибки регистрируются отдельно."""
    import base64

    files = (
        [source]
        if source.is_file()
        else sorted(
            p for p in source.rglob("*") if p.is_file() and p.suffix.lower() == ".wav"
        )
    )
    if not files or source.is_file() and source.suffix.lower() != ".wav":
        raise ValueError("Укажите WAV-файл или каталог с WAV")
    detector = Detector()
    output.mkdir(exist_ok=True, parents=True)
    records, errors = [], []
    base = source if source.is_dir() else source.parent
    with (output / "alerts.jsonl").open("w", encoding="utf-8") as log:
        for path in files:
            name = path.relative_to(base).as_posix()
            try:
                x = read_audio(path)
            except (OSError, ValueError, RuntimeError) as exc:
                errors.append({"file": name, "error": str(exc)})
                print(f"Пропущен {name}: {exc}", file=sys.stderr)
                continue
            values = detector.scores(x)
            score = sustained(values)
            duration = len(x) / RATE
            events = intervals(values, duration, threshold)
            audio = path.resolve().as_uri()
            if demo:
                audio = (
                    "data:audio/wav;base64,"
                    + base64.b64encode(path.read_bytes()).decode()
                )
            row = {
                "file": name,
                "seconds": duration,
                "score": score,
                "count": len(events),
                "scores": values.tolist(),
                "audio": audio,
            }
            records.append(row)
            for start, end in events:
                event = {
                    "file": name,
                    "start": start,
                    "end": end,
                    "threshold": threshold,
                    "file_score": score,
                    "action": "Проверить запись",
                }
                print(json.dumps(event, ensure_ascii=False), file=log, flush=True)
                print(f"ПРОВЕРИТЬ · {name} · {start:.2f}–{end:.2f} с", flush=True)
    with (output / "files.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["file", "seconds", "score", "count"],
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(records)
    (output / "errors.json").write_text(
        json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    render(records, threshold, output / "index.html", demo=demo)
    print(f"Обработано {len(records)}, ошибок {len(errors)}. Отчёт в {output}")
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, nargs="?", help="WAV или папка. Без аргумента — демо"
    )
    parser.add_argument("--out", type=Path, default=Path("out"))
    parser.add_argument("--threshold", type=float, default=0.14)
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("Порог должен быть больше 0 и не выше 1")
    try:
        return scan(
            args.source or ROOT / "data/demo",
            args.out,
            args.threshold,
            args.source is None,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
