"""SQLite queue dispatcher for the staged flare processing pipeline."""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from pipeline.queue import Job, SQLiteJobQueue
from pipeline.runner import (
    PipelineConfig,
    run_discovery,
    run_download_for_date,
    run_index_calculation_for_flare,
    run_plotting_for_flare,
    run_preprocessing_for_flares,
    should_plot_flare,
)

LOGGER = logging.getLogger(__name__)


class QueueDispatcher:
    extended_tec: str | None = None

    def __init__(self, db_path: Path, config: PipelineConfig, max_attempts: int = 3) -> None:
        self.queue = SQLiteJobQueue(db_path)
        self.config = config
        self.max_attempts = max_attempts
        self.extended_tec = os.getenv("GNSS_EXTENDED_X_TEC")
        if self.extended_tec not in (None, "slant", "vertical"):
            raise ValueError("GNSS_EXTENDED_X_TEC must be slant or vertical")

    def _extended_event(self, flare_key):
        from pipeline.runner import _load_tracker

        catalog = _load_tracker(self.config)._load_all_flares()
        matched = catalog[catalog.flare_key.astype(str) == flare_key]
        if len(matched) != 1:
            raise ValueError(f"Expected one catalog entry for {flare_key}")
        return matched.iloc[0], catalog

    def discover(self) -> int:
        started = time.monotonic()
        LOGGER.info("Refreshing flare catalog from upstream sources")
        result = run_discovery(self.config)
        classes = {}
        if self.extended_tec:
            from pipeline.runner import _flare_classes_by_key, _load_tracker

            classes = _flare_classes_by_key(_load_tracker(self.config))
        grouped = {}
        extended_count = 0
        last_report = time.monotonic()
        for flare_key in result.flare_keys:
            flare_date = self._flare_date(flare_key)
            if flare_date is not None:
                grouped.setdefault(flare_date.isoformat(), []).append(flare_key)
                if classes.get(flare_key, "").startswith("X"):
                    self.queue.enqueue("extended_x_v1", flare_key=flare_key,
                                       target_date=flare_date.isoformat(), max_attempts=self.max_attempts)
                    extended_count += 1
                    now = time.monotonic()
                    if now - last_report >= 30:
                        LOGGER.info("Очередь X · обработано %d событий каталога для постановки в очередь",
                                    extended_count)
                        last_report = now
        for target_date, flare_keys in grouped.items():
            self.queue.enqueue("download", target_date=target_date, payload={"flare_keys": flare_keys}, max_attempts=self.max_attempts)
        LOGGER.info("Каталог · %d дат · %d событий X проверено для очереди расширенного расчёта · %.1f с",
                    len(grouped), extended_count, time.monotonic() - started)
        return len(grouped)

    def run(
        self,
        stop_event: threading.Event,
        poll_seconds: int = 5,
        stale_timeout_seconds: int = 7200,
        discovery_interval_seconds: int = 1800,
    ) -> None:
        # Recover and drain existing queue work before potentially expensive API discovery.
        last_discovery = time.monotonic() - discovery_interval_seconds
        while not stop_event.is_set():
            recovered = self.queue.recover_stale(stale_timeout_seconds)
            if recovered:
                LOGGER.warning("Recovered %s stale queue job(s)", recovered)
            job = self.queue.claim()
            if job is None:
                if time.monotonic() - last_discovery >= discovery_interval_seconds:
                    last_discovery = time.monotonic()
                    try:
                        LOGGER.info("Starting flare discovery")
                        discovered_dates = self.discover()
                        LOGGER.info("Flare discovery completed; queued %s date(s)", discovered_dates)
                    except Exception:
                        LOGGER.exception("Discovery iteration failed; queue worker will retry later")
                stop_event.wait(poll_seconds)
                continue
            try:
                LOGGER.info(
                    "Starting queue job id=%s type=%s flare=%s date=%s attempt=%s/%s",
                    job.id,
                    job.job_type,
                    job.flare_key,
                    job.target_date,
                    job.attempts,
                    job.max_attempts,
                )
                self._execute(job)
                self.queue.succeed(job.id)
                LOGGER.info("Completed queue job id=%s type=%s", job.id, job.job_type)
            except Exception as error:
                LOGGER.exception("Queue job %s failed: %s", job.id, error)
                self.queue.fail(job.id, error)

    def _execute(self, job: Job) -> None:
        if job.job_type == "extended_x_v1":
            from pipeline.extended_x import rebuild, utc
            from pipeline.runner import _build_data_manager

            row, catalog = self._extended_event(job.flare_key)
            start, peak, end = (utc(str(row[k])) for k in ("start_time", "peak_time", "end_time"))
            name = f"{start:%Y-%m-%d}_{row['class']}"
            same = catalog[(catalog["class"] == row["class"])
                           & (catalog.start_time.astype(str).str[:10] == start.date().isoformat())]
            if len(same) > 1:
                name += f"_{start:%H%M%S}_{peak:%H%M%S}_{end:%Y%m%dT%H%M%S}"
            out = Path("results") / "X" / name
            args = SimpleNamespace(attempts=3, unlabelled_tec=self.extended_tec)
            if not rebuild({k: str(row[k]) for k in ("start_time", "end_time")}, out,
                           _build_data_manager(self.config), args):
                raise RuntimeError(f"Incomplete extended results: {out / 'coverage.json'}")
            return
        if job.job_type == "download":
            if not run_download_for_date(self.config, date.fromisoformat(job.target_date or "")):
                raise RuntimeError(f"download failed for {job.target_date}")
            self.queue.enqueue(
                "preprocess",
                target_date=job.target_date,
                payload={"flare_keys": job.payload.get("flare_keys", [])},
                max_attempts=self.max_attempts,
            )
            return
        if job.job_type == "preprocess":
            flare_keys = {str(key) for key in job.payload.get("flare_keys", [])}
            if self.extended_tec:
                from pipeline.runner import _flare_classes_by_key, _load_tracker

                classes = _flare_classes_by_key(_load_tracker(self.config))
                flare_keys = {key for key in flare_keys if not classes.get(key, "").startswith("X")}
                if not flare_keys:
                    return
            result = run_preprocessing_for_flares(self.config, flare_keys)
            if flare_keys - set(result.flare_keys):
                raise RuntimeError(f"preprocessing produced no maps for {sorted(flare_keys - set(result.flare_keys))}")
            for flare_key in flare_keys:
                self.queue.enqueue("index", flare_key=flare_key, target_date=job.target_date, max_attempts=self.max_attempts)
            return
        if job.job_type == "index":
            if not job.flare_key:
                raise ValueError("index job has no flare_key")
            if self.extended_tec:
                row, _ = self._extended_event(job.flare_key)
                if str(row["class"]).startswith("X"):
                    return
            result = run_index_calculation_for_flare(
                self.config,
                job.flare_key,
                force_recompute=bool(job.payload.get("force_recompute", False)),
            )
            if job.flare_key not in result.flare_keys:
                raise RuntimeError(f"index produced no result for {job.flare_key}")
            if self._should_plot(job.flare_key):
                self.queue.enqueue("plot", flare_key=job.flare_key, target_date=job.target_date, max_attempts=self.max_attempts)
            return
        if job.job_type == "plot":
            if not job.flare_key:
                raise ValueError("plot job has no flare_key")
            result = run_plotting_for_flare(self.config, job.flare_key)
            if job.flare_key not in result.plotted_flare_keys:
                raise RuntimeError(f"plot produced no result for {job.flare_key}")
            return
        raise ValueError(f"unknown queue job type: {job.job_type}")

    def _flare_date(self, flare_key: str) -> date | None:
        from pipeline.runner import _flare_date_for_key, _load_tracker

        return _flare_date_for_key(_load_tracker(self.config), flare_key)

    def _should_plot(self, flare_key: str) -> bool:
        from pipeline.runner import _flare_classes_by_key, _flare_date_for_key, _load_tracker

        tracker = _load_tracker(self.config)
        return should_plot_flare(
            flare_key,
            _flare_date_for_key(tracker, flare_key),
            _flare_classes_by_key(tracker).get(flare_key),
        )
