"""Publish experimental D−N with χ < 75° and compare X flares on common minutes."""

import argparse
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from index_functions.day_night_index import compute_day_night_components
from pipeline.map_filters import maybe_filter_roti_points

VERSION = "day_night_chi75"
PRODUCTS = ("roti", "dtec_2_10", "dtec_10_20", "dtec_20_60")
BASELINE, ISFAI = "D−N", "ISFAI v2"
METHODS = (BASELINE, VERSION, ISFAI)


def write_index(path, dest):
    rows = []
    with h5py.File(path, "r") as maps:
        for key in sorted(maps["data"]):
            stamp = pd.to_datetime(key, utc=True)
            if stamp != stamp.floor("min"):
                continue
            grid = maybe_filter_roti_points(maps["data"][key][:], path.stem)
            if grid.dtype.names:
                grid = np.column_stack([grid[k] for k in ("lat", "lon", "vals")])
            parts = compute_day_night_components(grid, stamp.to_pydatetime(), exclude_terminator_deg=15)
            rows.append((stamp, *(parts[k] for k in ("contrast", "mu_day", "mu_night", "n_day", "n_night"))
                         ) if parts else (stamp, np.nan, np.nan, np.nan, 0, 0))
    if not rows:
        raise ValueError("No whole-minute epochs in HDF5 map")
    dest.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=["time", "value", "day", "night", "n_day", "n_night"])
    with NamedTemporaryFile(dir=dest.parent, suffix=".partial", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        frame.to_csv(temp, index=False)
        temp.chmod(0o644)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)


def relative(event, product, letter="X"):
    return Path(letter) / event / "indices_versions" / VERSION / f"{product}.csv"


def compare(root, server, output):
    import run

    t = run.HERE / "tables"
    data = pd.read_csv(t / "time_series.csv")
    data["time"] = pd.to_datetime(data.time, utc=True, format="mixed")
    cat = pd.read_csv(t / "catalog.csv").drop_duplicates("event", keep=False).set_index("event")
    results = []
    output.mkdir(parents=True, exist_ok=True)
    for (event, product), frame in data[data.event.str.contains("_X")].groupby(["event", "product"]):
        rel = relative(event, product)
        try:
            new = pd.read_csv(f"{server.rstrip('/')}/{rel.as_posix()}" if server else root / rel)
        except FileNotFoundError:
            continue
        except HTTPError as error:
            if error.code == 404:
                continue
            raise
        if event not in cat.index:
            continue
        frame = frame.set_index("time").sort_index()
        frame[VERSION] = pd.Series(new.value.to_numpy(), index=pd.to_datetime(new.time, utc=True, format="mixed"))
        row = cat.loc[event]
        start = pd.Timestamp(row.start_time) - pd.Timedelta(minutes=15)
        end = pd.Timestamp(row.end_time) + pd.Timedelta(minutes=15)
        frame = frame.loc[start:end].replace([np.inf, -np.inf], np.nan)
        common = frame.dropna(subset=list(METHODS))
        for driver in run.DRIVERS:
            best = {m: [] for m in METHODS}
            for lag in range(-15, 16):
                v = frame[driver].reindex(common.index - pd.Timedelta(minutes=lag)).to_numpy()
                valid = np.isfinite(v)
                for m in METHODS:
                    r = run.pearson(common[m].to_numpy()[valid], v[valid])
                    if np.isfinite(r):
                        best[m].append((r, -abs(lag), lag, valid.sum()))
            if all(best.values()):
                for m, scores in best.items():
                    r, _, lag, n = max(scores, key=lambda s: s[:2])
                    results.append(dict(event=event, product=product, driver=driver, method=m,
                                        r=r, lag_min=lag, n_pairs=n))
    if not results:
        raise SystemExit("No comparable X events with published D−N 75°.")
    detail = pd.DataFrame(results)
    detail.to_csv(output / "event_correlations.csv", index=False)
    summary = detail.groupby(["product", "driver", "method"]).r.agg(mean_r="mean", n="size").reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    run.set_plt_def_params()
    fig, axes = run.plt.subplots(1, 2, sharey=True, figsize=(13, 6), layout="constrained")
    for ax, driver, title in zip(axes, run.DRIVERS, ("SXR", "EUV")):
        rows = summary[summary.driver == driver].pivot(index="product", columns="method", values="mean_r")
        values = rows.reindex(index=run.PRODUCTS, columns=METHODS).to_numpy()
        im = ax.imshow(values, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
        ax.set(title=title, xticks=range(3), xticklabels=["D-N", "D-N 75°", "ISFAI"],
               yticks=range(4), yticklabels=run.LABELS)
        ax.grid(False)
        for (i, j), value in np.ndenumerate(values):
            if (run.PRODUCTS[i], METHODS[j]) in set(zip(summary["product"], summary.method)) and np.isfinite(value):
                n = summary.loc[(summary["product"] == run.PRODUCTS[i]) & (summary.driver == driver)
                                & (summary.method == METHODS[j]), "n"].iloc[0]
                ax.text(j, i, f"{value:.3f}\nn={n}", ha="center", va="center",
                        color="white" if abs(value) > .65 else "black", fontsize=17)
    fig.colorbar(im, ax=axes, label="Mean event maximum r (1)")
    for ext in ("png", "pdf"):
        fig.savefig(output / f"correlations_x_dn75.{ext}", bbox_inches="tight")
    print(f"{detail.event.nunique()} comparable X events")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    publish = commands.add_parser("publish")
    publish.add_argument("--results", type=Path, required=True)
    publish.add_argument("--classes", nargs="+", choices=list("CMX"), default=["X"])
    publish.add_argument("--resume", action="store_true", help="Skip existing nonempty CSV files")
    compare_cmd = commands.add_parser("compare")
    source = compare_cmd.add_mutually_exclusive_group(required=True)
    source.add_argument("--results", type=Path)
    source.add_argument("--server")
    compare_cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "compare":
        compare(args.results, args.server, args.output)
        return
    paths = sorted({path for letter in args.classes
                    for path in (args.results / letter).glob("*/maps/map_*.h5")})
    if not paths:
        parser.error(f"No maps for {', '.join(args.classes)} under {args.results}")
    written = skipped = failed = 0
    for path in paths:
        product = path.stem.removeprefix("map_")
        if product in PRODUCTS:
            event = path.parent.parent
            dest = args.results / relative(event.name, product, event.parent.name)
            if args.resume and dest.is_file() and dest.stat().st_size > 0:
                skipped += 1
                continue
            try:
                write_index(path, dest)
            except (OSError, RuntimeError, KeyError, ValueError, TypeError) as exc:
                failed += 1
                print(f"FAILED {path}: {exc}", file=sys.stderr, flush=True)
            else:
                written += 1
                print(dest, flush=True)
    print(f"D-N 75°: written={written}, existing={skipped}, failed={failed}", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
