"""Isolated SIMuRG pilot: expanded maps and link-level TEC rates."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import gzip
import os
from pathlib import Path
import sys
import time

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from download_functions.DataManager import DataManager
from download_functions.simurg_hdf import download_simurg_hdf
from simurg_core.geometry.spheric import mapping_function
from simurg_core.storage.hdf_maps import store_maps_time_based
from simurg_core.storage.hdf_query import get_map_chunked
from simurg_core.storage.hdf_storage import get_sites_attrs

PRODUCTS = ("roti", "dtec_2_10", "dtec_10_20", "dtec_20_60")
STEP = 30


def utc(value):
    stamp = datetime.fromisoformat(value)
    return stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp.astimezone(timezone.utc)


def link_samples(t, tec, el, az, *, already_vertical=False):
    """Map each link to an approximate vertical series, rejecting gaps and duplicates."""
    t = np.asarray(t, dtype=float)
    order = np.argsort(t)
    t, tec, el, az = (np.asarray(x)[order] for x in (t, tec, el, az))
    unique = np.r_[True, np.diff(t) != 0] & np.r_[np.diff(t) != 0, True] if len(t) else np.zeros(0, bool)
    good = unique & np.isfinite(tec) & np.isfinite(el) & np.isfinite(az) & (el >= np.deg2rad(10))
    vertical = np.full(len(t), np.nan)
    vertical[good] = tec[good] if already_vertical else tec[good] * mapping_function(el[good])
    rate = np.full(len(t), np.nan)
    if len(t) > 1:
        adjacent = good[1:] & good[:-1] & (np.diff(t) == STEP)
        rate[1:] = np.where(adjacent, np.diff(vertical) * (60 / STEP), np.nan)
    for i in np.flatnonzero(good):
        yield t[i], el[i], az[i], tec[i], vertical[i], rate[i]


def export_links(path, output, first, last):
    count = 0
    with h5py.File(path) as hdf, gzip.open(output, "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("station", "satellite", "station_lat_rad", "station_lon_rad",
                         "timestamp_utc", "elevation_rad", "azimuth_rad", "tec_input_tecu",
                         "mapped_tec_tecu", "rate_tecu_per_min"))
        for name, site in hdf.items():
            if not isinstance(site, h5py.Group) or not {"lat", "lon"} <= set(site.attrs):
                continue
            for sat, link in site.items():
                fields = ("timestamp", "tec", "elevation", "azimuth")
                if not isinstance(link, h5py.Group) or not set(fields) <= set(link):
                    continue
                t = link["timestamp"][:]
                indices = np.flatnonzero((t >= first.timestamp() - STEP) & (t <= last.timestamp()))
                if not len(indices):
                    continue
                for stamp, el, az, tec, vertical, rate in link_samples(t[indices], *(link[f][indices] for f in fields[1:])):
                    if stamp < first.timestamp():
                        continue
                    writer.writerow((name, sat, site.attrs["lat"], site.attrs["lon"],
                                     datetime.fromtimestamp(stamp, timezone.utc).isoformat(),
                                     el, az, tec, vertical, rate if np.isfinite(rate) else ""))
                    count += 1
    if not count:
        raise ValueError("No usable link TEC observations in this HDF/window")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=utc, default=utc("2017-09-06T11:53"))
    parser.add_argument("--end", type=utc, default=utc("2017-09-06T12:10"))
    parser.add_argument("--before-min", type=int, default=120)
    parser.add_argument("--after-min", type=int, default=120)
    parser.add_argument("--hdf", type=Path, help="Reuse an existing daily OBS HDF")
    parser.add_argument("--data-root", type=Path, default=Path("data/extended_pilot"))
    parser.add_argument("--output", type=Path, default=Path("results_extended/X/2017-09-06_X9.3"))
    args = parser.parse_args()
    first = args.start - timedelta(minutes=args.before_min)
    last = args.end + timedelta(minutes=args.after_min)
    if (min(args.before_min, args.after_min) < 0 or args.start > args.end
            or first.date() != last.date()
            or any(t.timestamp() % STEP for t in (first, last))):
        parser.error("Require nonnegative padding, ordered 30-second boundaries and a single UTC day")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ["TZ"] = "UTC"
    time.tzset()  # SIMuRG map keys are constructed with datetime.fromtimestamp().
    path = args.hdf
    if path is None:
        manager = DataManager(str(args.data_root))
        path = manager.get_download_path("simurg_hdf", first.date(),
                                         f"simurg_obs_{first:%Y%m%d}.h5", create_dir=False)
        downloaded = download_simurg_hdf(first.date(), manager)
        with h5py.File(downloaded) as hdf:
            if not len(hdf):
                raise ValueError("Empty SIMuRG HDF")
        if downloaded != path:
            downloaded.replace(path)
    print(f"{first.isoformat()} — {last.isoformat()}; source: {path}", flush=True)
    times = [first + timedelta(seconds=s) for s in range(0, int((last - first).total_seconds()) + 1, STEP)]
    sites = get_sites_attrs(path)
    maps = output / "maps"
    maps.mkdir()
    counts = dict.fromkeys(PRODUCTS, 0)
    for i, chunk in enumerate(get_map_chunked(sites, times, file_path=path, product_types=PRODUCTS,
                                              roti_type="mapping_function", chunk=120)):
        product = PRODUCTS[i % len(PRODUCTS)]
        if chunk:
            store_maps_time_based({"sites": "sites"}, chunk, str(maps / f"map_{product}.h5"), lock=False)
            counts[product] += len(chunk)
    print(f"Requested epochs={len(times)}; stored epochs: {counts}", flush=True)
    if not all(counts.values()):
        raise ValueError("At least one GNSS product has no maps")
    export_links(path, output / "link_tec_and_rate.csv.gz", first, last)


if __name__ == "__main__":
    main()
