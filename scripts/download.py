"""Скачивание ESC-50 или импорт уже загруженного архива из GitHub."""

import sys
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://codeload.github.com/karolpiczak/ESC-50/zip/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
REF = b"33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
META = "ca660da60191a97de289983a05821c9382d852a38a2ba8428980816b68cf6246"


def install(archive, target):
    """Из архива фиксированной ревизии копируем только нужные файлы."""
    with ZipFile(archive) as z:
        if z.comment != REF:
            raise ValueError(f"Используйте архив коммита {REF.decode()}")
        root = z.namelist()[0].split("/")[0]
        names = [
            name
            for name in z.namelist()
            if name.startswith(f"{root}/audio/") and name.endswith(".wav")
        ]
        if len(names) != 2000:
            raise ValueError("Ожидалось 2000 записей")
        for name in names + [f"{root}/meta/esc50.csv", f"{root}/LICENSE"]:
            folder = (
                "audio"
                if name.endswith(".wav")
                else "meta"
                if name.endswith(".csv")
                else ""
            )
            dest = target / folder / Path(name).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, dest.open("wb") as out:
                copyfileobj(src, out)
        with (target / "meta/esc50.csv").open("rb") as src:
            if file_digest(src, "sha256").hexdigest() != META:
                raise ValueError("Не совпадает контрольная сумма метаданных")


def main():
    target = Path("data/esc50")
    if target.exists():
        raise SystemExit(
            "Папка data/esc50 уже существует. Файлы сохранены без изменений."
        )
    with TemporaryDirectory(dir="data") as tmp:
        if len(sys.argv) > 1:
            archive = Path(sys.argv[1])
        else:
            archive = Path(tmp) / "esc50.zip"
            with urlopen(URL, timeout=120) as src, archive.open("wb") as out:
                copyfileobj(src, out)
        ready = Path(tmp) / "dataset"
        install(archive, ready)
        ready.rename(target)
    print("Готово. 2000 файлов в data/esc50/audio")


if __name__ == "__main__":
    main()
