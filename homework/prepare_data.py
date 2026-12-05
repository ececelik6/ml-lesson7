import argparse
import logging
import random
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from common import DATA, RESULTS, SEED, init_logging, read_json, sha256, write_json


SPLITS = {"train", "val", "test"}
AUX = {"images", "labels", "__macosx"}
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}


def extract_archive(archive_path):
    """Распаковывает только допустимые файлы классов, сохраняя исходные байты."""
    with ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Исходный архив не прошёл проверку CRC.")
        entries, roots = {}, set()
        for item in archive.infolist():
            parts = PurePosixPath(item.filename).parts
            if item.is_dir() or len(parts) < 3 or parts[-3] not in SPLITS:
                continue
            split, label, name = parts[-3:]
            if label.casefold() in AUX or PurePosixPath(name).suffix.lower() not in EXTENSIONS:
                continue
            if any(part in (".", "..") or "\\" in part or ":" in part for part in (label, name)):
                raise ValueError(f"Недопустимый путь: {item.filename}")
            relative = Path(split, label, name)
            if relative in entries:
                raise ValueError(f"Повтор пути: {relative}")
            entries[relative] = item
            roots.add(parts[:-3])
        if len(roots) != 1 or not {"train", "test"} <= {path.parts[0] for path in entries}:
            raise ValueError("В архиве ожидаются папки train и test с классами.")
        for relative, item in entries.items():
            output = DATA / relative
            payload = archive.read(item)
            if output.exists():
                if output.read_bytes() != payload:
                    raise ValueError(f"Существующий файл отличается от архива: {relative}")
            else:
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(payload)
    return len(entries)


def physical_files(split):
    """Возвращает только изображения внутри непосредственных папок классов."""
    directory = DATA / split
    if not directory.is_dir():
        return []
    return sorted(path.relative_to(DATA).as_posix()
                  for group in directory.iterdir() if group.is_dir() and group.name.casefold() not in AUX
                  for path in group.iterdir() if path.is_file() and path.suffix.lower() in EXTENSIONS)


def category(relative):
    return PurePosixPath(relative).parts[1]


def prepare(archive, reference):
    count = extract_archive(archive)
    physical = {split: physical_files(split) for split in ("train", "val", "test")}
    classes = {name: index for index, name in enumerate(sorted(set(map(category, physical["train"]))))}
    if not classes or set(map(category, physical["test"])) != set(classes):
        raise ValueError("Списки обучающих и тестовых классов различаются.")
    if physical["val"]:
        selected = physical
        origin = "official_validation"
    elif reference is not None:
        lesson5 = read_json(reference)
        selected = lesson5["splits"]
        if lesson5["class_to_idx"] != classes:
            raise ValueError("Индексы классов расходятся с уроком 5.")
        origin = "lesson5_manifest"
    else:
        rng = random.Random(SEED)
        train, val = [], []
        for label in classes:
            group = [path for path in physical["train"] if category(path) == label]
            if len(group) < 2:
                raise ValueError(f"Недостаточно файлов класса {label}.")
            rng.shuffle(group)
            threshold = min(len(group) - 1, max(1, round(len(group) / 6)))
            val.extend(group[:threshold])
            train.extend(group[threshold:])
        selected = {"train": sorted(train), "val": sorted(val), "test": physical["test"]}
        origin = "stratified_train"
    listed = [path for items in selected.values() for path in items]
    if (len(listed) != len(set(listed)) or set(listed) != {p for rows in physical.values() for p in rows}
            or set(selected["test"]) != set(physical["test"])):
        raise ValueError("Разделы пересекаются, потеряли файлы или затронули официальный тест.")
    hashes = [{sha256(DATA / path) for path in selected[split]} for split in ("train", "val", "test")]
    if any(hashes[a] & hashes[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Обнаружены дубликаты файлов между выборками.")
    class_counts = {split: dict(Counter(map(category, items))) for split, items in selected.items()}
    if any(set(group) != set(classes) for group in class_counts.values()):
        raise ValueError("Не все классы представлены в каждой выборке.")
    write_json(RESULTS / "data_split.json", {
        "source": "real", "archive": archive.name, "archive_sha256": sha256(archive),
        "archive_images": count, "kind": origin, "seed": SEED, "class_to_idx": classes,
        "lesson5_manifest_sha256": sha256(reference) if origin == "lesson5_manifest" else None,
        "splits": selected, "counts": {key: len(rows) for key, rows in selected.items()},
        "class_counts": class_counts,
    })
    logging.info("Реальные данные: обучение %d, валидация %d, тест %d, классов %d.",
                 *(len(selected[split]) for split in ("train", "val", "test")), len(classes))


def main():
    init_logging()
    parser = argparse.ArgumentParser(description="Готовит изображения героев и проверяет разбиение.")
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--lesson5-split", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.lesson5_split)


if __name__ == "__main__":
    main()

