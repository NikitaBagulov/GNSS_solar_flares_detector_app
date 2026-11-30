"""File and directory helpers for browsing published results."""

from pathlib import Path
from urllib.parse import quote


FILE_TYPE_LABELS = {
    ".csv": "CSV",
    ".h5": "HDF5",
    ".hdf5": "HDF5",
    ".hdf": "HDF",
    ".json": "JSON",
    ".png": "PNG",
    ".jpg": "JPG",
    ".jpeg": "JPEG",
    ".txt": "TXT",
}


def relative_url(root: Path, path: Path) -> str:
    return "/" + quote(path.relative_to(root).as_posix())


def safe_stat(path: Path):
    try:
        return path.stat()
    except OSError:
        return None


def format_size(size: int | None) -> str:
    if size is None:
        return "-"
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def parse_size_label(label: str) -> float:
    if not label or label == "-":
        return 0.0
    value, _, unit = label.partition(" ")
    try:
        number = float(value)
    except ValueError:
        return 0.0
    unit = unit.upper()
    powers = {"B": 0, "KB": 1, "MB": 2, "GB": 3, "TB": 4}
    return number * (1024 ** powers.get(unit, 0))


def file_kind(path: Path) -> str:
    if path.is_dir():
        return "Folder"
    return FILE_TYPE_LABELS.get(path.suffix.lower(), path.suffix[1:].upper() or "File")


def dir_size(path: Path) -> int:
    total = 0
    for child in path.rglob("*"):
        if child.is_file():
            stat = safe_stat(child)
            if stat:
                total += stat.st_size
    return total


def count_files(path: Path, pattern: str) -> int:
    if not path.exists():
        return 0
    return sum(1 for item in path.rglob(pattern) if item.is_file())


def first_png(path: Path) -> Path | None:
    if not path.exists():
        return None
    for item in path.rglob("*.png"):
        if item.is_file():
            return item
    return None


def newest_mtime(path: Path) -> float:
    newest = 0.0
    for item in path.rglob("*"):
        stat = safe_stat(item)
        if stat and stat.st_mtime > newest:
            newest = stat.st_mtime
    stat = safe_stat(path)
    if stat and stat.st_mtime > newest:
        newest = stat.st_mtime
    return newest
