"""Independent resumable catalog backfill, automatically started by queue mode."""
from __future__ import annotations

import fcntl
import hashlib
import logging
from pathlib import Path
import threading
import time

from pipeline.derivative_indices import (
    VERSION, calculate, fingerprint, is_current, product_for_map,
)
from pipeline.queue import SQLiteJobQueue

LOGGER = logging.getLogger(__name__)


def enqueue_catalog(queue: SQLiteJobQueue, results_root: Path) -> int:
    count = 0
    for source in sorted(results_root.rglob("map_*.h5")):
        if product_for_map(source) is None or is_current(source):
            continue
        signature = fingerprint(source)
        revision = hashlib.sha256(
            f"{signature['size']}:{signature['mtime_ns']}:{VERSION}".encode()
        ).hexdigest()
        job_id = queue.enqueue(
            "derivative_index", flare_key=str(source.resolve()), target_date=revision,
            payload={"source": str(source.resolve())},
        )
        # A successful job whose output was removed/corrupted needs repair.
        queue._connection().execute(
            "UPDATE jobs SET status='pending', attempts=0 WHERE id=? AND status='succeeded'",
            (job_id,),
        )
        count += 1
    return count


def run_worker(stop_event: threading.Event, data_root: Path, results_root: Path) -> None:
    data_root.mkdir(parents=True, exist_ok=True)
    # A second queue-mode process must not reclaim this worker's active jobs.
    with (data_root / "derivative_indices.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            LOGGER.info("Derivative worker already running")
            return
        queue = SQLiteJobQueue(data_root / "derivative_indices.sqlite3")
        queue.recover_stale(0)
        last_scan = float("-inf")
        while not stop_event.is_set():
            if time.monotonic() - last_scan >= 1800:
                try:
                    count = enqueue_catalog(queue, results_root)
                    LOGGER.info("Derivative catalog scan: %s outstanding dTEC maps", count)
                except Exception:
                    LOGGER.exception("Derivative catalog scan failed")
                last_scan = time.monotonic()
            job = queue.claim()
            if job is None:
                stop_event.wait(5)
                continue
            try:
                source = Path(job.payload["source"])
                LOGGER.info("Derivative job %s: %s", job.id, source)
                target = calculate(source, stop_event)
                queue.succeed(job.id)
                LOGGER.info("Derivative job %s completed: %s", job.id, target)
            except InterruptedError as error:
                queue.fail(job.id, error, retry_delay_seconds=0)
                return
            except Exception as error:
                LOGGER.exception("Derivative job %s failed", job.id)
                queue.fail(job.id, error)


def start_worker(stop_event: threading.Event, data_root: Path,
                 results_root: Path = Path("results")) -> threading.Thread:
    def supervise():
        while not stop_event.is_set():
            try:
                run_worker(stop_event, data_root, results_root)
                return
            except Exception:
                LOGGER.exception("Derivative worker interrupted; retrying in 60s")
                stop_event.wait(60)

    thread = threading.Thread(target=supervise, name="derivative-indices", daemon=True)
    thread.start()
    return thread
