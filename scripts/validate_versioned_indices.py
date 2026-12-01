"""Compare spatial-index estimators on identical map epochs and solar samples."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from index_functions.chapman import atmosphere_x, chapman, chapman_reference
from index_functions.gsflai import gsflai_regression
from index_functions.isfai import isfai_estimate
from index_functions.solar_geometry import spatial_observations
from index_functions.versions import VERSIONS
from pipeline.IndexCalculator import TIME_FORMAT
from pipeline.versioned_indices import estimate_versions, experimental_g2


ATMOSPHERES = [(200, 50), (150, 25), (300, 75), (150, 75), (300, 25)]
LAGS = np.arange(-30, 31)


def minute_numbers(times):
    return times.dt.as_unit("ns").astype("int64").to_numpy() // 60_000_000_000


def array_pairs(times, left, right, lag):
    target = times + lag
    idx = np.searchsorted(times, target)
    found = idx < len(times)
    found[found] &= times[idx[found]] == target[found]
    x, y = left[idx[found]], right[found]
    finite = np.isfinite(x) & np.isfinite(y)
    return x[finite], y[finite]


def pearson(x, y):
    if len(x) < 3 or not np.ptp(x) or not np.ptp(y):
        return np.nan
    x, y = x - x.mean(), y - y.mean()
    denominator = np.sqrt(np.dot(x, x) * np.dot(y, y))
    return float(np.dot(x, y) / denominator) if denominator else np.nan


def regression(data):
    sample = data[["index_value", "xray", "euv"]].replace([np.inf, -np.inf], np.nan).dropna()
    n = len(sample)
    invalid = dict(reg_n=n, reg_r2=np.nan, reg_status="underdetermined_or_constant")
    if n < 4 or not np.ptp(sample.index_value):
        return invalid
    drivers = sample[["xray", "euv"]]
    scale = drivers.std()
    if (scale == 0).any():
        return invalid
    design = np.column_stack([np.ones(n), (drivers - drivers.mean()) / scale])
    coefficients, _, rank, _ = np.linalg.lstsq(design, sample.index_value, rcond=None)
    if rank < 3:
        return invalid
    residuals = sample.index_value - design @ coefficients
    total = sample.index_value - sample.index_value.mean()
    return dict(reg_n=n, reg_r2=1 - np.sum(residuals ** 2) / np.sum(total ** 2), reg_status="ok")


def solar(event, folder, column):
    path = event / folder / f"{folder}.csv"
    if not path.is_file():
        return pd.Series(dtype=float)
    frame = pd.read_csv(path)
    times = pd.to_datetime(frame.iloc[:, 0], format="mixed", utc=True, errors="coerce").dt.floor("min")
    flux = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if column == "xrsb" and "xrsb_quality" in frame:
        flux = flux.where(pd.to_numeric(frame["xrsb_quality"], errors="coerce").eq(0))
    return flux.groupby(times).mean()


def plot_product(data, path):
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for axis, versions in zip(axes, (list(VERSIONS)[:2], list(VERSIONS)[2:])):
        for version in versions:
            axis.plot(data.index, data[version], label=version)
        axis.legend()
        axes[2].plot(data.index, data[versions[1]] - data[versions[0]], label=versions[1])
    axes[2].set_ylabel("v2 − v1")
    axes[2].legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_spatial(points, time, path):
    mu, values = spatial_observations(points, time)
    fit = gsflai_regression(mu, values)
    keep = mu > -0.2
    mu, values = mu[keep], values[keep]
    if not len(mu) or not np.isfinite(fit["a0"]):
        return
    initial = fit["a0"] * mu + fit["b0"]
    tol = 16 * np.finfo(float).eps * max(np.max(np.abs(values)), abs(fit["a0"]), abs(fit["b0"]))
    retained = (np.ones(len(mu), dtype=bool) if fit["sigma_e"] <= tol
                else np.abs(values - initial) <= 2 * fit["sigma_e"] + tol)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    grid = np.linspace(mu.min(), mu.max(), 100)
    for axis, mask, stage in zip(axes, (np.ones(len(mu), dtype=bool), retained), (0, 1)):
        axis.scatter(mu[mask], values[mask], s=1, alpha=.15)
        axis.plot(grid, fit[f"a{stage}"] * grid + fit[f"b{stage}"], color="red")
        axis.set(xlabel="cos(SZA)", title=f"{'Before' if stage == 0 else 'After'} clipping · {mask.sum()} points")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def geometry(output):
    angles = np.linspace(0, 70, 14001)
    mu = np.cos(np.deg2rad(angles))
    fig, axis = plt.subplots()
    axis.plot(angles, mu, "--", label="cos(SZA)")
    rows = []
    for h, H in ATMOSPHERES:
        x = atmosphere_x(h, H)
        exact = np.array([chapman_reference(x, m) for m in mu])
        interpolated = chapman(x, mu)
        error = abs(interpolated - exact)
        rows.append(dict(height_km=h, scale_km=H, x=x, max_abs=error.max(),
                         max_rel=(error / exact).max(), inv_ch_70=1 / exact[-1]))
        axis.plot(angles, 1 / interpolated, label=f"h={h}, H={H} km")
    axis.set(xlabel="Solar zenith angle (°)", ylabel="Inverse Chapman function")
    axis.legend()
    fig.savefig(output / "chapman.png", dpi=140)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(output / "chapman_accuracy.csv", index=False)


def summary(data, event, product, version):
    values = data["index_value"]
    row = dict(event=event, product=product, version=version, n=values.count(),
               events=data.loc[values.notna(), "event"].nunique(),
               maximum=values.max(), mean=values.mean(), median=values.median())
    row.update(regression(data))
    for driver in ("xray", "euv"):
        pieces = [piece.sort_values("time") for _, piece in data.groupby("event")]
        arrays = [(minute_numbers(p.time), p.index_value.to_numpy(), p[driver].to_numpy()) for p in pieces]
        correlations, counts = [], []
        for shift in LAGS:
            pairs = [array_pairs(*a, shift) for a in arrays]
            left, right = (np.concatenate(items) for items in zip(*pairs))
            correlations.append(pearson(left, right))
            counts.append(len(left))
        r0, n = correlations[len(LAGS) // 2], counts[len(LAGS) // 2]
        i = np.nanargmax(correlations) if np.isfinite(correlations).any() else None
        best, lag = (correlations[i], LAGS[i]) if i is not None else (np.nan, np.nan)
        row.update({f"{driver}_r0": r0, f"{driver}_rmax": best,
                    f"{driver}_lag_min": lag, f"{driver}_n0": n,
                    f"{driver}_n_at_max": counts[i] if i is not None else 0,
                    f"{driver}_events": data.loc[values.notna() & data[driver].notna(), "event"].nunique()})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps", type=Path, nargs="+", help="One or more roots containing event maps/")
    parser.add_argument("--solar-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    geometry(args.out)
    pieces = []
    x = atmosphere_x()
    for source in sorted(set().union(*(set(root.rglob("maps/map_*.h5")) for root in args.maps))):
        product = source.stem.removeprefix("map_")
        if product not in ("roti", "dtec_2_10", "dtec_10_20", "dtec_20_60"):
            continue
        event = source.parent.parent
        control = event.name == "2017-09-06_X9.3"
        rows = []
        try:
            with h5py.File(source, "r") as maps:
                for key in sorted(maps["data"]):
                    stamp = datetime.strptime(key, TIME_FORMAT).replace(tzinfo=timezone.utc)
                    minute = stamp.replace(second=0, microsecond=0)
                    if stamp.second or control and not ("11:38" <= minute.strftime("%H:%M") <= "12:25"):
                        continue
                    points = maps["data"][key][:]
                    values = {v: row["value"] for v, row in estimate_versions(points, stamp, x)}
                    if control:
                        values.update({f"common_{v}": r["value"] for v, r in
                                       estimate_versions(points, stamp, x, common_region=True)})
                        values["experimental_g2"] = experimental_g2(points, stamp, x)
                        mu, observations = spatial_observations(points, stamp)
                        for h, H in ATMOSPHERES:
                            values[f"chapman_h{h}_H{H}"] = isfai_estimate(mu, observations, x=atmosphere_x(h, H))[0]
                        if minute.strftime("%H:%M") == "12:02":
                            plot_spatial(points, stamp, args.out / f"X9.3_{product}_spatial.png")
                    rows.append(dict(time=minute, **values))
        except (OSError, RuntimeError, KeyError, ValueError) as exc:
            print(f"SKIPPED {source}: {exc}", file=sys.stderr)
            continue
        if not rows:
            continue
        frame = pd.DataFrame(rows).groupby("time").mean()
        solar_dir = args.solar_root / event.parent.name / event.name if args.solar_root and control else event
        frame["xray"] = solar(solar_dir, "goes_xray", "xrsb")
        frame["euv"] = solar(solar_dir, "soho_sem", "flux_26_34")
        frame["event"], frame["product"] = event.name, product
        if control:
            for old, new in (list(VERSIONS)[:2], list(VERSIONS)[2:]):
                frame[f"delta_{new}"] = frame[new] - frame[old]
            frame.to_csv(args.out / f"X9.3_{product}.csv")
            plot_product(frame, args.out / f"X9.3_{product}.png")
        columns = [column for column in frame if column not in ("event", "product", "xray", "euv")
                   and not column.startswith("delta_")]
        pieces.append(frame.reset_index().melt(id_vars=["time", "event", "product", "xray", "euv"],
                                               value_vars=columns, var_name="version", value_name="index_value"))
    if not pieces:
        parser.error("No usable maps")
    data = pd.concat(pieces, ignore_index=True)
    rows = [summary(group, *key) for key, group in data.groupby(["event", "product", "version"])]
    rows.extend(summary(group, "pooled", *key) for key, group in data.groupby(["product", "version"]))
    pd.DataFrame(rows).to_csv(args.out / "statistics.csv", index=False)


if __name__ == "__main__":
    main()
