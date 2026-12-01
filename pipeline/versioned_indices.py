"""Compute and publish independent spatial-index CSVs without changing archives."""

import csv
from datetime import datetime, timezone
import json
from tempfile import NamedTemporaryFile

import h5py
import numpy as np

from index_functions.chapman import COS70, DEFAULT_HEIGHT_KM, DEFAULT_SCALE_KM, EARTH_RADIUS_KM, atmosphere_x, chapman
from index_functions.gsflai import MIN_SPREAD, SIGMA_LIMIT, fit_spatial, gsflai_regression
from index_functions.isfai import isfai_estimate
from index_functions.solar_geometry import spatial_observations
from index_functions.versions import VERSIONS


def estimate_versions(points, time, x, *, common_region=False):
    mu, values = spatial_observations(points, time)
    for version in VERSIONS:
        if version.startswith("gsflai"):
            row = gsflai_regression(mu, values, clip="2sigma" in version, common_region=common_region)
            row["value"] = row["a1"]
        else:
            value, count = isfai_estimate(mu, values, x=x if "chapman" in version else None)
            row = dict(value=value, n_selected=count)
        yield version, dict(time=time.isoformat(), n_input=len(points), **row)


def experimental_g2(points, time, x):
    mu, values = spatial_observations(points, time)
    keep = mu >= COS70 - 1e-15
    a, b = fit_spatial(1 / chapman(x, mu[keep]), values[keep])
    return a + b


def write_versioned_indices(source, event, product, *, overwrite=False,
                            height_km=DEFAULT_HEIGHT_KM, scale_km=DEFAULT_SCALE_KM):
    from .IndexCalculator import TIME_FORMAT

    x = atmosphere_x(height_km, scale_km)
    stat = source.stat()
    metadata = dict(source=source.name, source_size=stat.st_size, source_mtime_ns=stat.st_mtime_ns,
                    height_km=height_km, scale_km=scale_km, earth_radius_km=EARTH_RADIUS_KM,
                    chapman_x=x, sigma_limit=SIGMA_LIMIT, sigma_ddof=0, min_samples=2,
                    min_centered_sum_squares=MIN_SPREAD, missing="blank_csv", cadence="native_map_epochs")
    root = event / "indices_versions"
    paths = {v: root / v / f"{product}.csv" for v in VERSIONS}
    expected = {v: dict(metadata, version=v) for v in VERSIONS}

    def current(v, path):
        try:
            return path.stat().st_size > 0 and json.loads(path.with_suffix(".json").read_text()) == expected[v]
        except (OSError, ValueError):
            return False

    if not overwrite and all(current(v, p) for v, p in paths.items()):
        return paths

    rows = {v: [] for v in VERSIONS}
    with h5py.File(source, "r") as maps:
        for key in sorted(maps["data"]):
            time = datetime.strptime(key, TIME_FORMAT).replace(tzinfo=timezone.utc)
            for version, row in estimate_versions(maps["data"][key][:], time, x):
                rows[version].append(row)

    def publish(path, write):
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as temp:
            temporary = path.parent / temp.name
            try:
                write(temp)
                temp.flush()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    for version, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)

        def write_csv(file):
            fields = list(rows[version][0]) if rows[version] else ["time", "value"]
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for row in rows[version]:
                writer.writerow({k: "" if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v
                                 for k, v in row.items()})

        path.with_suffix(".json").unlink(missing_ok=True)
        publish(path, write_csv)
        publish(path.with_suffix(".json"), lambda file: json.dump(expected[version], file, indent=2))
    return paths
