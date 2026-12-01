"""Additional indices of fixed-cell dTEC derivatives; never modifies base indices."""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import csv
import json
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np

from index_functions.day_night_index import compute_day_night_index
from index_functions.gsflai import compute_archived_gsflai_index
from index_functions.isfai import compute_archived_isfai_index

VERSION = "cell2deg-central30s-v1"
PRODUCTS = ("dtec_2_10", "dtec_10_20", "dtec_20_60")
FUNCTIONS = {
    "day_night_index": compute_day_night_index,
    "gsflai_index": compute_archived_gsflai_index,
    "isfai_index": compute_archived_isfai_index,
}
FIELDS = ["time", "n_cells", *FUNCTIONS]
CELL_IDS = np.arange(90 * 180)
COORDINATES = np.column_stack(
    (CELL_IDS // 180 * 2 - 89, CELL_IDS % 180 * 2 - 179)
)


def product_for_map(path: Path) -> str | None:
    for product in PRODUCTS:
        if path.name == f"map_{product}.h5" or (
            path.name.startswith(f"map_{product}_") and path.suffix == ".h5"
        ):
            return product
    return None


def fingerprint(path: Path) -> dict:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "version": VERSION}


def output_path(source: Path) -> Path:
    event = source.parent.parent if source.parent.name == "maps" else source.parent
    return event / "indices_derivative" / source.name.replace("map_", "indices_derivative_", 1).replace(".h5", ".csv")


def cell_means(array: np.ndarray) -> np.ndarray:
    if array.dtype.names:
        lat, lon, vals = (array[name] for name in ("lat", "lon", "vals"))
    else:
        lat, lon, vals = array[:, :3].T
    valid = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(vals)
    valid &= (lat >= -90) & (lat <= 90)
    lat, lon, vals = lat[valid], lon[valid], vals[valid]
    ilat = np.clip(((lat + 90) // 2).astype(int), 0, 89)
    ilon = (((lon + 180) % 360) // 2).astype(int)
    ids = ilat * 180 + ilon
    counts = np.bincount(ids, minlength=16200)
    sums = np.bincount(ids, weights=vals, minlength=16200)
    return np.divide(sums, counts, out=np.full(16200, np.nan), where=counts > 0)


def derivative_rows(source: Path, stop_event=None):
    """Stream three epochs at a time, keeping memory independent of event length."""
    window = deque(maxlen=3)
    with h5py.File(source, "r") as h5:
        for key in sorted(h5["data"]):
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("Derivative worker stopping")
            time = datetime.fromisoformat(key).replace(tzinfo=timezone.utc)
            window.append((time, cell_means(h5["data"][key][:])))
            if len(window) != 3:
                continue
            (before, a), (center, b), (after, c) = window
            if (center - before).total_seconds() != 30 or (after - center).total_seconds() != 30:
                continue
            valid = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
            if not valid.any():
                continue
            # (after-before) is one minute. Signed TECu/min, not abs(rate).
            points = np.column_stack((COORDINATES[valid], c[valid] - a[valid])).tolist()
            row = {"time": center.isoformat(), "n_cells": int(valid.sum())}
            row.update({name: func(points, center) for name, func in FUNCTIONS.items()})
            if not all(np.isfinite(row[name]) for name in FUNCTIONS):
                raise ValueError(f"Nonfinite derivative index at {center}")
            yield row


def is_current(source: Path) -> bool:
    target = output_path(source)
    try:
        metadata = json.loads(target.with_suffix(".json").read_text())
        if metadata["source"] != fingerprint(source):
            return False
        with target.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != FIELDS:
                return False
            count = 0
            for row in reader:
                datetime.fromisoformat(row["time"])
                if int(row["n_cells"]) < 1 or not all(
                    np.isfinite(float(row[name])) for name in FUNCTIONS
                ):
                    return False
                count += 1
            return count > 0 and count == metadata["rows"]
    except (OSError, ValueError, KeyError, TypeError):
        return False


def calculate(source: Path, stop_event=None) -> Path:
    if product_for_map(source) is None:
        raise ValueError(f"Not a supported dTEC map: {source}")
    if is_current(source):
        return output_path(source)
    initial = fingerprint(source)
    target = output_path(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = []
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, suffix=".tmp",
                                         newline="", delete=False) as stream:
            temporary.append(Path(stream.name))
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            count = 0
            for row in derivative_rows(source, stop_event):
                writer.writerow(row)
                count += 1
        if not count:
            raise ValueError(f"No valid 30-second derivative epochs: {source}")
        if fingerprint(source) != initial:
            raise RuntimeError(f"Source changed during derivative calculation: {source}")
        metadata = {
            "source": initial, "source_path": str(source), "rows": count,
            "units": "TECu/min", "cell_size_deg": 2, "cadence_seconds": 30,
            "method": "central difference of fixed-cell means; no interpolation",
            "warning": "Field derivative, not GNSS-track derivative; cell sampling varies.",
        }
        with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, suffix=".tmp",
                                         delete=False) as stream:
            temporary.append(Path(stream.name))
            json.dump(metadata, stream, indent=2)
        # Metadata is committed last, so an interrupted publish is revalidated.
        os.replace(temporary[0], target)
        os.replace(temporary[1], target.with_suffix(".json"))
        return target
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)
