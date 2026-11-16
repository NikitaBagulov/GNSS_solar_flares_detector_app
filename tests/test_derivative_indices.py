import json
import threading
from datetime import datetime, timedelta

import h5py
import numpy as np
import pytest

from pipeline.derivative_indices import (
    calculate, cell_means, derivative_rows, is_current, output_path,
)
from pipeline.derivative_worker import enqueue_catalog, run_worker
from pipeline.queue import SQLiteJobQueue


def make_map(tmp_path, product="dtec_2_10", offsets=(0, 30, 60, 90)):
    path = tmp_path / "results" / "C" / "event" / "maps" / f"map_{product}.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        data = h5.create_group("data")
        for offset in offsets:
            a = np.array([
                (1., 1., offset / 60),
                (1., 3., offset / 60),
                (1., -179., offset / 60),
            ], dtype=[("lat", "f8"), ("lon", "f8"), ("vals", "f8")])
            time = datetime(2024, 1, 1, 12) + timedelta(seconds=offset)
            data.create_dataset(time.strftime("%Y-%m-%d %H:%M:%S.%f"), data=a)
    return path


def test_signed_rate_and_all_indices(tmp_path, monkeypatch):
    source = make_map(tmp_path)
    seen = []
    def index(points, time):
        seen.append(np.asarray(points)[:, 2])
        return float(np.mean(np.asarray(points)[:, 2]))
    monkeypatch.setattr("pipeline.derivative_indices.FUNCTIONS", {
        "day_night_index": index, "gsflai_index": index, "isfai_index": index,
    })
    rows = list(derivative_rows(source))
    assert len(rows) == 2
    assert all(row["n_cells"] == 3 for row in rows)
    assert all(row["gsflai_index"] == 1 for row in rows)
    assert all(np.allclose(values, 1) for values in seen)


def test_no_gap_bridging(tmp_path):
    source = make_map(tmp_path, offsets=(0, 30, 90, 120))
    assert list(derivative_rows(source)) == []
    with pytest.raises(ValueError, match="No valid"):
        calculate(source)
    assert not output_path(source).exists()


def test_empty_cells_not_interpolated():
    a = np.array([[1, 1, 2], [1, 1, 4], [3, 3, np.nan]])
    means = cell_means(a)
    assert np.isfinite(means).sum() == 1
    assert means[np.isfinite(means)][0] == 3


def test_atomic_sidecar_and_preserve_original(tmp_path):
    source = make_map(tmp_path)
    before = source.read_bytes()
    ordinary = source.parent.parent / "indices" / "indices_dtec_2_10.csv"
    ordinary.parent.mkdir()
    ordinary.write_text("untouched")
    target = calculate(source)
    assert is_current(source)
    stamp = target.stat().st_mtime_ns
    assert calculate(source) == target
    assert target.stat().st_mtime_ns == stamp
    assert source.read_bytes() == before
    assert ordinary.read_text() == "untouched"
    assert json.loads(target.with_suffix(".json").read_text())["units"] == "TECu/min"
    target.write_text("broken")
    assert not is_current(source)
    calculate(source)
    assert is_current(source)
    assert not list(target.parent.glob("*.tmp"))


def test_catalog_all_classes_no_roti_and_repair(tmp_path):
    source = make_map(tmp_path)
    make_map(tmp_path, product="roti")
    make_map(tmp_path, product="dtec_10_20")
    queue = SQLiteJobQueue(tmp_path / "jobs.sqlite3")
    assert enqueue_catalog(queue, tmp_path / "results") == 2
    enqueue_catalog(queue, tmp_path / "results")
    assert queue._connection().execute("SELECT count(*) FROM jobs").fetchone()[0] == 2
    job = queue.claim()
    calculate(type(source)(job.payload["source"]))
    queue.succeed(job.id)
    output_path(type(source)(job.payload["source"])).unlink()
    enqueue_catalog(queue, tmp_path / "results")
    assert queue._get(job.id).status == "pending"


def test_roti_rejected_and_interrupt(tmp_path):
    with pytest.raises(ValueError, match="Not a supported"):
        calculate(make_map(tmp_path, product="roti"))
    stop = threading.Event()
    stop.set()
    source = make_map(tmp_path)
    with pytest.raises(InterruptedError):
        calculate(source, stop)
    assert not output_path(source).exists()


def test_worker_processes_catalog(tmp_path, monkeypatch):
    source = make_map(tmp_path)
    stop = threading.Event()
    original = calculate
    def finish(path, stop_event):
        target = original(path, stop_event)
        stop.set()
        return target
    monkeypatch.setattr("pipeline.derivative_worker.calculate", finish)
    run_worker(stop, tmp_path / "data", tmp_path / "results")
    assert is_current(source)
    queue = SQLiteJobQueue(tmp_path / "data" / "derivative_indices.sqlite3")
    assert queue._connection().execute("SELECT status FROM jobs").fetchone()[0] == "succeeded"
