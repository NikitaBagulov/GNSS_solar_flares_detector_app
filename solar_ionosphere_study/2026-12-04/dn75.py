"""Publish experimental D−N with χ < 75° and compare flares on common minutes."""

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
BASELINE, GSFLAI, ISFAI = "D−N", "GSFLAI v2", "ISFAI v2"
METHODS = (BASELINE, VERSION, GSFLAI, ISFAI)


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


def compare(root, server, output, classes=("C", "M", "X")):
    import run

    t = run.HERE / "tables"
    data = pd.read_csv(t / "time_series.csv")
    data["time"] = pd.to_datetime(data.time, utc=True, format="mixed")
    cat = pd.read_csv(t / "catalog.csv").drop_duplicates("event", keep=False).set_index("event")
    results = []
    output.mkdir(parents=True, exist_ok=True)
    data["letter"] = data.event.str.extract(r"_([CMX])[^_]*$")
    for (letter, event, product), frame in data[data.letter.isin(classes)].groupby(["letter", "event", "product"]):
        rel = relative(event, product, letter)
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
                    results.append(dict(letter=letter, event=event, product=product, driver=driver, method=m,
                                        r=r, lag_min=lag, n_pairs=n))
    if not results:
        raise SystemExit("No comparable events with published D−N 75°.")
    detail = pd.DataFrame(results)
    detail.to_csv(output / "event_correlations.csv", index=False)
    summary = detail.groupby(["letter", "product", "driver", "method"]).r.agg(mean_r="mean", n="size").reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    run.set_plt_def_params()
    keys = pd.MultiIndex.from_product([classes, PRODUCTS], names=["letter", "product"])
    fig, axes = run.plt.subplots(1, 2, sharey=True, figsize=(16, 4 + 2 * len(classes)), layout="constrained")
    for ax, driver, title in zip(axes, run.DRIVERS, ("SXR · GOES/XRS-B", "EUV · SEM 26–34 nm")):
        rows = summary[summary.driver == driver].set_index(["letter", "product", "method"])
        values = rows.mean_r.unstack().reindex(index=keys, columns=METHODS).to_numpy()
        counts = rows.n.unstack().reindex(index=keys, columns=METHODS).to_numpy()
        im = ax.imshow(values, vmin=0, vmax=1, cmap="Reds", aspect="auto")
        ax.set(title=title, xticks=range(4), xticklabels=["D-N", "D-N 75°", "GSFLAI", "ISFAI"],
               yticks=range(len(keys)), yticklabels=[f"{letter} · {label}" for letter in classes for label in run.LABELS])
        ax.grid(False)
        for boundary in range(4, len(keys), 4):
            ax.axhline(boundary - .5, color="white", lw=2)
        for (i, j), value in np.ndenumerate(values):
            label = f"{value:.3f}\n(n={counts[i,j]:.0f})" if np.isfinite(value) else "—"
            ax.text(j, i, label, ha="center", va="center",
                    color="white" if value > .65 else "black", fontsize=15)
    fig.colorbar(im, ax=axes, ticks=np.linspace(0, 1, 6), label="Mean event maximum r (1)")
    for ext in ("png", "pdf"):
        fig.savefig(output / f"correlations_{''.join(classes).lower()}_dn75.{ext}", bbox_inches="tight")
    print(detail.groupby("letter").event.nunique().to_string())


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
    compare_cmd.add_argument("--classes", nargs="+", choices=list("CMX"), default=list("CMX"))
    args = parser.parse_args()
    if args.command == "compare":
        compare(args.results, args.server, args.output, tuple(dict.fromkeys(args.classes)))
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
