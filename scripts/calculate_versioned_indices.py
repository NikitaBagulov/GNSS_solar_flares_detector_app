"""Backfill versioned indices from existing SIMuRG HDF5 maps."""

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from index_functions.chapman import DEFAULT_HEIGHT_KM, DEFAULT_SCALE_KM, atmosphere_x
from pipeline.versioned_indices import write_versioned_indices

PRODUCTS = ("roti", "dtec_2_10", "dtec_10_20", "dtec_20_60")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--event")
    parser.add_argument("--height-km", type=float, default=os.getenv("GNSS_CHAPMAN_HEIGHT_KM", DEFAULT_HEIGHT_KM))
    parser.add_argument("--scale-km", type=float, default=os.getenv("GNSS_CHAPMAN_SCALE_KM", DEFAULT_SCALE_KM))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        atmosphere_x(args.height_km, args.scale_km)
    except ValueError as exc:
        parser.error(str(exc))
    count, failures = 0, 0
    for source in sorted(args.results.rglob("map_*.h5")):
        product = source.stem.removeprefix("map_")
        if product not in PRODUCTS:
            continue
        event = source.parent.parent if source.parent.name == "maps" else source.parent
        if args.event and event.name != args.event:
            continue
        count += 1
        try:
            write_versioned_indices(source, event, product, overwrite=args.overwrite,
                                    height_km=args.height_km, scale_km=args.scale_km)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            failures += 1
            print(f"{source}: {exc}", file=sys.stderr)
        else:
            print(f"{event.name}: {product}")
    if not count:
        parser.error("No matching maps")
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
