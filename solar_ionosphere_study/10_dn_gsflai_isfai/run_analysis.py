"""Recompute three indices on identical SIMuRG map epochs."""

from datetime import datetime, timezone
from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parent
sys.path.insert(0, str(ROOT))

from index_functions.chapman import atmosphere_x
from index_functions.day_night_index import compute_day_night_components
from pipeline.map_filters import maybe_filter_roti_points
from pipeline.versioned_indices import estimate_versions
from scripts.calculate_day_night_ratio import NIGHT_OFFSET
from scripts.validate_versioned_indices import array_pairs, minute_numbers, pearson, regression, solar

INDICES = ["dn_ratio", "gsflai_cos_2sigma_v2", "isfai_chapman_v2"]
DRIVERS = ["xray", "euv"]
LAGS = np.arange(-10, 11)
MIN_PAIRS = 20
MIN_DENOMINATOR = 1e-6
PRODUCTS = ["roti", "dtec_2_10", "dtec_10_20", "dtec_20_60"]


def rows_for(source, product):
    is_npz = source.suffix == ".npz"
    with (np.load(source) if is_npz else h5py.File(source, "r")) as store:
        maps = store if is_npz else store["data"]
        for key in sorted(maps):
            stamp = datetime.fromisoformat(key)
            stamp = stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp.astimezone(timezone.utc)
            if stamp.second:
                continue
            raw = maps[key][:]
            dn = maybe_filter_roti_points(raw, f"map_{product}")
            if dn.dtype.names:
                dn = np.column_stack([dn[field] for field in ("lat", "lon", "vals")])
            parts = compute_day_night_components(dn, stamp, variant="distance_weight_cos")
            day, night = (parts["mu_day"], parts["mu_night"]) if parts else (np.nan, np.nan)
            denominator = night + NIGHT_OFFSET
            ratio = day / denominator if abs(denominator) > MIN_DENOMINATOR else np.nan
            versions = dict(estimate_versions(raw, stamp, atmosphere_x()))
            gs, isf = [versions[key] for key in INDICES[1:]]
            yield dict(time=stamp.replace(microsecond=0), dn_ratio=ratio, dn_day=day, dn_night=night,
                       dn_denominator=denominator, gsflai_cos_2sigma_v2=gs["value"],
                       isfai_chapman_v2=isf["value"], gs_n=gs["n_retained"], is_n=isf["n_selected"])


def get_sources():
    for source in sorted((STUDY / "08_spatial_exclusion/data/window_maps").glob("*.npz")):
        event, product = source.stem.split("_", 1)
        yield event, product, source, ROOT / "data/remote_solar_10.0.6.78_23481/X" / event
    for source in sorted((ROOT / "results").glob("*/**/maps/map_*.h5")):
        product = source.stem.removeprefix("map_")
        if product in PRODUCTS:
            event = source.parent.parent
            yield event.name, product, source, event


def correlations(group, idx, driver):
    per_event = [(minute_numbers(f.time), f[idx].to_numpy(), f[driver].to_numpy())
                 for _, f in group.groupby("event")]
    for lag in LAGS:
        pairs = [array_pairs(*part, lag) for part in per_event]
        left, right = map(np.concatenate, zip(*pairs))
        yield dict(lag_min=lag, n=len(left), r=pearson(left, right) if len(left) >= MIN_PAIRS else np.nan)


def figure(event, part):
    fig, axes = plt.subplots(3, 4, figsize=(15, 7), sharex=True, squeeze=False)
    for col, product in enumerate(PRODUCTS):
        data = part[part["product"] == product]
        for row, index in enumerate(INDICES):
            axis = axes[row, col]
            axis.plot(data.time, data[index], color=["#555555", "#2c6085", "#ae593b"][row])
            if row == 0:
                axis.set_title(product)
            if col == 0:
                unit = "безразм." if row == 0 else "ед. продукта"
                axis.set_ylabel(f"{['D/N', 'GSFLAI', 'ISFAI'][row]} ({unit})")
    fig.suptitle(f"{event} · UTC")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(HERE / "figures" / f"{event}.png", dpi=140)
    plt.close(fig)


def main():
    (HERE / "figures").mkdir(exist_ok=True)
    catalog = pd.read_csv(STUDY / "00_data_inventory/source_data/all_flares.csv")
    catalog["event"] = catalog["date"].astype(str) + "_" + catalog["class"].astype(str)
    key_counts = catalog["event"].value_counts()
    catalog = catalog[catalog["event"].map(key_counts) == 1].set_index("event")
    all_frames, inventory = [], []
    for event, product, source, solar_root in get_sources():
        frame = pd.DataFrame(rows_for(source, product))
        if frame.empty:
            continue
        index = frame.set_index("time")
        if not index.index.is_unique:
            raise ValueError(f"Duplicate minutes in {source}")
        index["xray"] = solar(solar_root, "goes_xray", "xrsb")
        index["euv"] = solar(solar_root, "soho_sem", "flux_26_34")
        index["event"], index["product"] = event, product
        all_frames.append(index.reset_index())
        inventory.append(dict(event=event, product=product, source=str(source.relative_to(ROOT)),
                              solar_source=str(solar_root.relative_to(ROOT)), start=index.index.min(),
                              end=index.index.max(), n=len(index),
                              n_xray=index.xray.count(), n_euv=index.euv.count()))
    data = pd.concat(all_frames, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    data.to_csv(HERE / "time_series.csv", index=False)
    pd.DataFrame(inventory).to_csv(HERE / "coverage.csv", index=False)
    stats, peaks, curves = [], [], []
    for event, part in data.groupby("event"):
        figure(event, part)
    for label, grouping in [("event", ["event", "product"]), ("pooled", ["product"])]:
        for key, group in data.groupby(grouping):
            event, product = key if label == "event" else ("pooled", key[0])
            group = group.sort_values("time")
            common = group[INDICES].notna().all(axis=1)
            matched = group.copy()
            matched.loc[~common, INDICES] = np.nan
            for idx in INDICES:
                values = group[idx]
                paired_values = matched[idx]
                row = dict(event=event, product=product, index=idx, n_native=values.count(),
                           n_common=paired_values.count(), events_common=matched.loc[common, "event"].nunique(),
                           maximum=paired_values.max(), mean=paired_values.mean(), median=paired_values.median())
                row.update(regression(matched.rename(columns={idx: "index_value"})))
                if label == "event" and event in catalog.index:
                    cat = catalog.loc[event]
                    start, peak, end = (pd.to_datetime(cat[c], utc=True) for c in ("start_time", "peak_time", "end_time"))
                    before = paired_values[group.time.between(start - pd.Timedelta(minutes=15), start, inclusive="left")].dropna()
                    after = paired_values[group.time.between(peak, end + pd.Timedelta(minutes=15))].dropna()
                    baseline = before.median() if len(before) >= 5 else np.nan
                    maximum = after.max()
                    maximum_time = group.loc[after.idxmax(), "time"] if len(after) else pd.NaT
                    peaks.append(dict(event=event, product=product, index=idx, duration_min=cat.duration_min,
                                      n_background=len(before), n_response=len(after), baseline=baseline,
                                      peak=maximum, time_peak=maximum_time, peak_minus_background=maximum-baseline,
                                      complete_background=bool(group.time.min() <= start - pd.Timedelta(minutes=15)),
                                      complete_response=bool(group.time.max() >= end + pd.Timedelta(minutes=15))))
                for driver in DRIVERS:
                    cc = list(correlations(matched, idx, driver))
                    curves.extend(dict(event=event, product=product, index=idx, driver=driver, **r) for r in cc)
                    best = max((r for r in cc if np.isfinite(r["r"])),
                               key=lambda r: (r["r"], -abs(r["lag_min"])), default={})
                    zero = cc[len(LAGS) // 2]
                    row.update({f"{driver}_r0": zero["r"], f"{driver}_n0": zero["n"],
                                f"{driver}_rmax": best.get("r"), f"{driver}_lag": best.get("lag_min"),
                                f"{driver}_n_at_max": best.get("n")})
                stats.append(row)
    pd.DataFrame(stats).to_csv(HERE / "statistics.csv", index=False)
    pd.DataFrame(peaks).to_csv(HERE / "peak_response.csv", index=False)
    pd.DataFrame(curves).to_csv(HERE / "cross_correlation.csv", index=False)


if __name__ == "__main__":
    main()
