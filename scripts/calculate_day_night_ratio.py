"""Compute a separate Day/Night ratio CSV for each archived event map."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from index_functions.day_night_index import compute_day_night_components
from pipeline.IndexCalculator import TIME_FORMAT
from pipeline.map_filters import maybe_filter_roti_points

NIGHT_OFFSET = 0.05


def write_ratio(source, output, min_abs_night):
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(source, "r") as maps, NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=output.parent, delete=False
    ) as temp:
        temporary = Path(temp.name)
        try:
            writer = csv.writer(temp)
            writer.writerow(["time", "day_night_ratio", "mu_day", "mu_night", "status",
                             "min_abs_denominator", "night_offset", "denominator"])
            for key in sorted(maps["data"]):
                time = datetime.strptime(key, TIME_FORMAT).replace(tzinfo=timezone.utc)
                if time.second != 0:
                    continue
                points = maybe_filter_roti_points(maps["data"][key][:], source.stem)
                if points.dtype.names:
                    points = np.column_stack([points[name] for name in ("lat", "lon", "vals")])
                parts = compute_day_night_components(points, time, variant="distance_weight_cos")
                if parts is None:
                    ratio, day, night, status = "", "", "", "undefined_support"
                    denominator = ""
                else:
                    day, night = parts["mu_day"], parts["mu_night"]
                    denominator = night + NIGHT_OFFSET
                    if abs(denominator) <= min_abs_night:
                        ratio, status = "", "small_denominator"
                    else:
                        ratio = day / denominator
                        status = "negative_denominator" if denominator < 0 else "ok"
                writer.writerow([time.isoformat(), ratio, day, night, status, min_abs_night,
                                 NIGHT_OFFSET, denominator])
            temp.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--min-abs-denominator", "--min-abs-night",
                        dest="min_abs_night", type=float, default=1e-6,
                        help="Skip ratios when the absolute shifted denominator is at or below this value")
    parser.add_argument("--event", help="Process only this event directory name")
    args = parser.parse_args()
    if not 0 <= args.min_abs_night < float("inf"):
        parser.error("--min-abs-denominator must be finite and nonnegative")
    sources = []
    for path in sorted(args.results.rglob("map_*.h5")):
        event = path.parent.parent if path.parent.name == "maps" else path.parent
        if args.event is None or args.event == event.name:
            sources.append((path, event / "indices_day_night_ratio" / f"{path.stem}.csv"))
    if not sources:
        parser.error("No matching HDF5 maps found")
    failed = 0
    for source, output in sources:
        try:
            write_ratio(source, output, args.min_abs_night)
        except (OSError, RuntimeError, KeyError, ValueError, TypeError) as exc:
            failed += 1
            print(f"SKIPPED {source}: {exc}", file=sys.stderr, flush=True)
        else:
            print(output, flush=True)
    print(f"Day/Night ratio: {len(sources) - failed} written, {failed} skipped.", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
