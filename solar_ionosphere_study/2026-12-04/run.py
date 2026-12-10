"""Rebuild the PDF figures using dimensional D−N and the two v2 indices."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import shutil
import sys
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

import h5py
import cartopy.crs as ccrs
from cartopy.feature.nightshade import Nightshade
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parent
OUTPUT = HERE
sys.path.insert(0, str(ROOT))

from index_functions.chapman import atmosphere_x
from index_functions.day_night_index import compute_day_night_components
from index_functions.gsflai import gsflai_regression
from index_functions.isfai import isfai_estimate
from index_functions.solar_geometry import spatial_observations
from pipeline.map_filters import maybe_filter_roti_points
from scripts.validate_versioned_indices import pearson, solar

PRODUCTS = ("roti", "dtec_2_10", "dtec_10_20", "dtec_20_60")
LABELS = ("ROTI", "dTEC 2–10", "dTEC 10–20", "dTEC 20–60")
METHODS = ("D−N", "GSFLAI v2", "ISFAI v2")
DRIVERS = ("GOES XRS-B", "SOHO/SEM 26–34 нм")
CONTROL = "2017-09-06_X9.3"
CONTROL_MAPS = STUDY / "03_complex_event/data/catalog_event/X" / CONTROL
X = atmosphere_x()
MAP_PRODUCT = "dtec_20_60"
FIGURES = {
    "p05_x93": ("Рисунок 1 — Пример пространственного распределения вариаций ПЭС и временных рядов",
                "Рисунок 1 — Пример пространственного распределения вариаций ПЭС и временных рядов ионосферного отклика на солнечную вспышку 6 сентября 2017 года: (A) карта вариаций ПЭС; (B) положение вспышки на солнечном диске; (C) изменение индексов Day/Night, GSFLAI и ISFAI; (D) поток рентгеновского излучения GOES/XRSB; (E) поток ультрафиолетового излучения SEM."),
    "p11_flux_angle": ("Рисунок 1 — Зависимость пикового потока рентгеновского излучения",
                       "Рисунок 1 — Зависимость пикового потока рентгеновского излучения от гелиоцентрического угла солнечных вспышек классов C, M и X."),
    "p12_duration": ("Рисунок 2 — Распределение количества солнечных вспышек классов C, M и X по длительности",
                     "Рисунок 2 — Распределение количества солнечных вспышек классов C, M и X по длительности."),
    "p14_correlations": ("Рисунок 4 — Средние максимальные коэффициенты корреляции различных индексов",
                         "Рисунок 4 — Средние максимальные коэффициенты корреляции различных индексов, рассчитанных по данным ПЭС, с потоками рентгеновского (GOES/XRSB) и ультрафиолетового (SEM 26–34 нм) излучения для солнечных вспышек классов C, M и X."),
    "p16_isfai_angle": ("Рисунок 5 — Зависимость максимального значения индекса ISFAI от гелиоцентрического угла",
                        "Рисунок 5 — Зависимость максимального значения индекса ISFAI от гелиоцентрического угла солнечных вспышек классов C, M и X."),
    "p17_winning_product": ("Рисунок 6 — Распределение солнечных вспышек классов C, M и X по длительности и вариантам обработки",
                            "Рисунок 6 — Распределение солнечных вспышек классов C, M и X по длительности и вариантам обработки данных ПЭС (ROTI, dTEC 2–10, 10–20 и 20–60 минут)."),
    **{f"p{page}_r2_{c}": (
        f"Рисунок {number} — Зависимость коэффициента детерминации R² от длительности вспышек класса {c}",
        f"Рисунок {number} — Зависимость коэффициента детерминации R² от длительности "
        f"солнечных вспышек {'класса' if c == 'C' else 'классов'} {c} для индексов ROTI и dTEC, "
        "рассчитанных в диапазонах 2–10, 10–20 и 20–60 минут.")
       for page, number, c in zip((18, 19, 20), (7, 8, 9), "CMX")},
    **{key: (f"Рисунок 10 — Изменение индекса ISFAI {short}",
             f"Рисунок 10 — Изменение индекса ISFAI при последовательном исключении данных ПЭС {direction}: "
             "(A–C) пространственное распределение вариаций ПЭС при различных значениях граничного "
             "солнечного зенитного угла χ; (нижняя панель) зависимость ISFAI от χ.")
       for key, short, direction in [
           ("p21_center", "от центра к терминатору", "от центра освещённой области Земли к солнечному терминатору"),
           ("p22_terminator", "от терминатора к центру", "от солнечного терминатора к центру освещённой области Земли")]},
}


def points(raw):
    return np.column_stack([raw[k] for k in ("lat", "lon", "vals")]) if raw.dtype.names else raw


def values(raw, stamp, product, direction=None, cut=0):
    stamp = stamp.to_pydatetime()
    grid = points(raw)
    if direction and cut:
        # Obtain geometry for every row, including rows with missing measurements.
        lat, lon = grid[:, :2].T
        grid = grid[(np.abs(lat) <= 90) & (lon >= -180) & (lon <= 360)]
        geom = grid.copy()
        geom[:, 2] = 0
        mu, _ = spatial_observations(geom, stamp)
        chi = np.degrees(np.arccos(np.clip(mu, -1, 1)))
        day = chi < 90
        keep = ~day | ((chi >= cut) if direction == "center" else (chi < 90 - cut))
        grid = grid[keep]
        if not np.any(day & keep):
            return [np.nan] * 3, grid
    if not len(grid):
        return [np.nan] * 3, grid
    dn = compute_day_night_components(points(maybe_filter_roti_points(grid, f"map_{product}")), stamp)
    mu, v = spatial_observations(grid, stamp)
    g = gsflai_regression(mu, v, clip=True)["a1"]
    i, _ = isfai_estimate(mu, v, x=X)
    return [dn["contrast"] if dn else np.nan, g, i], grid


def epochs(path):
    npz = path.suffix == ".npz"
    with (np.load(path) if npz else h5py.File(path)) as handle:
        store = handle if npz else handle["data"]
        for key in sorted(store):
            stamp = pd.to_datetime(key, utc=True)
            if stamp == stamp.floor("min"):
                yield stamp, store[key][:]


def sources(roots):
    result = {}
    for path in (STUDY / "08_spatial_exclusion/data/window_maps").glob("*.npz"):
        for product in PRODUCTS:
            suffix = f"_{product}"
            if path.stem.endswith(suffix):
                event = path.stem[:-len(suffix)]
                result[event, product] = path, ROOT / "data/remote_solar_10.0.6.78_23481/X" / event
    for root in [CONTROL_MAPS, *roots]:
        for path in sorted(root.rglob("maps/map_*.h5")):
            product = path.stem.removeprefix("map_")
            if product in PRODUCTS:
                event = path.parent.parent
                if root == CONTROL_MAPS and (event.name, product) in result:
                    # The bundled example has only one epoch; prefer the NPZ window.
                    previous, _ = result[event.name, product]
                    result[event.name, product] = previous, event
                else:
                    solar_root = CONTROL_MAPS if event.name == CONTROL and not (event / "goes_xray").is_dir() else event
                    result[event.name, product] = path, solar_root
    return result


def fit_r2(group, method):
    rows = group[[method, *DRIVERS]].dropna().to_numpy()
    rows = rows[np.isfinite(rows).all(axis=1)]
    if len(rows) < 5 or not np.ptp(rows[:, 0]):
        return np.nan
    y, x = rows[:, 0], rows[:, 1:]
    if not np.all(x.std(axis=0) > 0):
        return np.nan
    # Fixed reference fluxes, in DRIVERS order (SXR, EUV).
    z = x / np.array([1e-4, 1e10])
    z -= z.mean(axis=0)
    x = np.column_stack([np.ones(len(z)), z, z[:, 0] * z[:, 1]])
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    return 1 - np.sum((y - x @ beta)**2) / np.sum((y - y.mean())**2) if rank == 4 else np.nan


def refresh_regression(data, lookup, metrics):
    data["time"] = pd.to_datetime(data.time, utc=True)
    estimates = {}
    for (event, product), frame in data.groupby(["event", "product"]):
        if event not in lookup.index:
            continue
        row = lookup.loc[event]
        start = row.start_time - pd.Timedelta(minutes=15)
        end = row.end_time + pd.Timedelta(minutes=15)
        shared = frame.loc[frame.time.between(start, end)].replace([np.inf, -np.inf], np.nan)
        shared = shared.dropna(subset=list(METHODS))
        for method in METHODS:
            estimates[event, product, method] = fit_r2(shared, method)
    metrics["r2"] = [estimates.get(key, np.nan) for key in zip(metrics.event, metrics["product"], metrics.method)]
    return metrics


def save(fig, name):
    title, caption = FIGURES[name]
    for ext in ("png", "pdf"):
        kwargs = {"metadata": {"Title": caption}} if ext == "pdf" else {}
        fig.savefig(OUTPUT / "figures" / f"{title}.{ext}", dpi=fig.dpi, bbox_inches="tight", **kwargs)
    notes = {
        "p05_x93": "Вспышка X9.3, dTEC 20–60 мин. Заливка временного интервала отмечает начало и конец вспышки; вертикальный пунктир — пик GOES. Под кривыми индексов залиты отрицательные значения.",
        "p11_flux_angle": "Каждая точка — вспышка. Поток получен из класса GOES и представлен в логарифмической шкале.",
        "p12_duration": "Показаны события длительностью до 60 минут; ширина интервала — 5 минут, шкала числа событий общая.",
        "p14_correlations": "В ячейке — среднее событийных максимумов Pearson r по лагам от −15 до +15 мин. Три метода сравниваются на общих событиях внутри каждого класса, продукта и канала.",
        "p16_isfai_angle": "Одна точка на вспышку: максимум ISFAI v2 для dTEC 20–60 мин в окне от пика до конца вспышки плюс 15 мин.",
        "p17_winning_product": "Точка показывает продукт наибольшего численного максимума среди 12 комбинаций продукта и индекса. Вертикальное смещение точек внутри категории служит только для читаемости.",
    }
    if name.startswith(("p18_", "p19_", "p20_")):
        notes[name] = "Точка — результат синхронной регрессии ISFAI v2 на GOES/XRSB и SEM с членом взаимодействия для отдельной вспышки. Шкала R² общая: от 0 до 1."
        if name == "p18_r2_C":
            notes[name] += " Событие C1.9 от 25.10.2023 (1452 мин) не показано."
    if name in ("p21_center", "p22_terminator"):
        notes[name] = "X9.3, dTEC 20–60 мин, фиксированная эпоха максимума ISFAI v2 полной карты. Кривая рассчитана с шагом 5°; отсутствие оценки не заменяется нулём."
    (OUTPUT / "figures" / f"{title}.txt").write_text(caption + "\n\n" + notes[name] + "\n", encoding="utf-8")
    plt.close(fig)


def spatial(path, catalog, frame):
    product = MAP_PRODUCT
    peak = catalog.peak_time
    maps = list(epochs(path))
    stamp, raw = min(maps, key=lambda item: abs(item[0] - peak))

    def draw_map(ax, data, time, title):
        ax.set_global()
        image = ax.scatter(data[:, 1], data[:, 0], c=data[:, 2], s=1, cmap="RdBu_r",
                           vmin=-.5, vmax=.5, linewidths=0, rasterized=True,
                           transform=ccrs.PlateCarree())
        ax.coastlines(linewidth=.45)
        ax.add_feature(Nightshade(time.to_pydatetime(), alpha=.22))
        ax.set_title(title, loc="left")
        return image

    fig = plt.figure(figsize=(10, 12), layout="constrained")
    fig.get_layout_engine().set(hspace=.10, h_pad=.12)
    layout = fig.add_gridspec(4, 3, height_ratios=[2.0, 1.2, 1, 1])
    ax = fig.add_subplot(layout[0, :2], projection=ccrs.PlateCarree())
    image = draw_map(ax, points(raw), stamp, "A")
    fig.colorbar(image, ax=ax, orientation="horizontal", extend="both", label="dTEC (TECU)", shrink=.95)
    disk = fig.add_subplot(layout[0, 2])
    disk.add_patch(plt.Circle((0, 0), 1, color="#f4c95d"))
    disk.scatter(catalog.hpc_x / 960, catalog.hpc_y / 960, color="black", s=12)
    disk.annotate("flare", (catalog.hpc_x / 960, catalog.hpc_y / 960),
                  xytext=(-6, 3), textcoords="offset points", ha="right")
    disk.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), aspect="equal")
    disk.set_title("B", loc="left")
    disk.set_axis_off()
    axes = [fig.add_subplot(layout[1, :])]
    axes += [fig.add_subplot(layout[i, :], sharex=axes[0]) for i in (2, 3)]
    for method, label, color, style, width in zip(
        METHODS, ("D-N", "GSFLAI", "ISFAI"), ("black", "#b61d2d", "#0057b8"),
        ("-", "--", "-."), (4, 3, 2.5)
    ):
        y = frame[method].to_numpy(dtype=float)
        axes[0].plot(frame.index, y, label=label, color=color, ls=style, lw=width)
        axes[0].fill_between(frame.index, y, 0, where=y < 0, interpolate=True, color=color, alpha=.09)
    axes[0].legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False)
    for ax, driver, color, scale in zip(axes[1:], DRIVERS, ("black", "#d62728"), (1e-3, 1e10)):
        ax.plot(frame.index, frame[driver] / scale, color=color)
    for ax, label, y in zip(axes, "CDE", ("Index (TECU)", "XRSB\n(10⁻³ W m⁻²)", "EUV 26–34 nm\n(10¹⁰ photons\ncm⁻² s⁻¹)")):
        ax.axvspan(catalog.start_time, catalog.end_time, color="#efc9ac", alpha=.35)
        ax.axvline(peak, color=".5", ls=":", lw=.8)
        ax.text(.01, .96, label, transform=ax.transAxes, va="top")
        ax.set_ylabel(y, fontsize=20)
        ax.grid(alpha=.3)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    axes[-1].xaxis.set_major_locator(matplotlib.dates.MinuteLocator(byminute=range(0, 60, 10)))
    axes[-1].set_xlabel("Time on 2017-09-06 (UTC)")
    save(fig, "p05_x93")

    rows = []
    response = [(t, r) for t, r in maps if peak <= t <= catalog.end_time + pd.Timedelta(minutes=15)]
    tmax = frame.loc[peak:catalog.end_time + pd.Timedelta(minutes=15), METHODS[2]].idxmax()
    stamp, raw = min(response, key=lambda item: abs(item[0] - tmax))
    spatial_figures = []
    for direction, title, name in [("center", "От подсолнечной точки", "p21_center"),
                                    ("edge", "От терминатора", "p22_terminator")]:
        fig = plt.figure(figsize=(13, 8), layout="constrained")
        gs = fig.add_gridspec(3, 3, height_ratios=(1.5, .12, 2))
        for col, cut in enumerate((0, 30, 60)):
            _, grid = values(raw, stamp, product, direction, cut)
            boundary = cut if direction == "center" else 90 - cut
            ax = fig.add_subplot(gs[0, col], projection=ccrs.PlateCarree())
            image = draw_map(ax, grid, stamp, f"{'ABC'[col]}: χ = {boundary}°")
        fig.colorbar(image, cax=fig.add_subplot(gs[1, :]), orientation="horizontal",
                     extend="both", label="dTEC (TECU)")
        ax = fig.add_subplot(gs[2, :])
        for cut in range(0, 91, 5):
            result, _ = values(raw, stamp, product, direction, cut)
            rows.extend(dict(direction=direction, cut_deg=cut, time=stamp,
                             boundary_deg=cut if direction == "center" else 90 - cut,
                             method=m, value=v) for m, v in zip(METHODS, result))
        f = pd.DataFrame(rows).query("direction == @direction and method == 'ISFAI v2'")
        ax.plot(f.boundary_deg, f.value, "o-", color="#0057b8", ms=6)
        ax.fill_between(f.boundary_deg, f.value, 0, where=f.value < 0,
                        interpolate=True, color="#0057b8", alpha=.13)
        for label, boundary in zip("ABC", f.boundary_deg.iloc[[0, 6, 12]]):
            ax.axvline(boundary, color=".6", ls=":", lw=.8)
            ax.text(boundary, .97, label, transform=ax.get_xaxis_transform(), ha="center", va="top")
        ax.set(xlabel="Boundary solar zenith angle χ (°)", ylabel="ISFAI (TECU)",
               xlim=(-2, 92) if direction == "center" else (92, -2), xticks=range(0, 91, 15))
        ax.grid(alpha=.3)
        spatial_figures.append((fig, ax, name))
    limits = [ax.get_ylim() for _, ax, _ in spatial_figures]
    for fig, ax, name in spatial_figures:
        ax.set_ylim(min(lo for lo, _ in limits), max(hi for _, hi in limits))
        save(fig, name)
    table(pd.DataFrame(rows), "spatial")


def table(frame, name):
    frame.to_csv(OUTPUT / "tables" / f"{name}.csv", index=False)


def x_lag_table(summary):
    rows = []
    for product, label in zip(PRODUCTS, LABELS):
        for method in METHODS:
            row = {"product": label, "index": method}
            for channel, driver in zip(("SXR", "EUV"), DRIVERS):
                part = summary.query("letter == 'X' and product == @product and method == @method and driver == @driver")
                for col in ("median_lag", "q1_lag", "q3_lag", "n"):
                    row[f"{channel}_{col}"] = part.iloc[0][col] if len(part) else np.nan
            rows.append(row)
    table(pd.DataFrame(rows), "x_class_median_lags")

    lines = [
        "# Медианные задержки максимальной корреляции ионосферных индексов относительно потоков SXR- и EUV-излучения для солнечных вспышек класса X",
        "",
        "Лаг в минутах: медиана [Q1; Q3]. Положительный лаг означает, что индекс запаздывает относительно солнечного потока. n — число вспышек.",
        "",
        "| Продукт | Индекс | SXR (GOES/XRS-B), мин | n | EUV (SOHO/SEM 26–34 нм), мин | n |",
        "|---|---|---:|---:|---:|---:|",
    ]

    def lag(value):
        return f"{value:+g}".replace("-", "−").replace(".", ",") if value else "0"

    def cell(row, channel):
        n = row[f"{channel}_n"]
        if pd.isna(n):
            return "— | 0"
        med, q1, q3 = (lag(row[f"{channel}_{key}"]) for key in ("median_lag", "q1_lag", "q3_lag"))
        return f"{med} [{q1}; {q3}] | {int(n)}"

    lines.extend(f"| {r['product']} | {r['index']} | {cell(r, 'SXR')} | {cell(r, 'EUV')} |" for r in rows)
    lines += ["", "Для каждой вспышки выбран максимум знакового Pearson r при лагах от −15 до +15 мин. "
               "Внутри продукта и канала все три индекса сравниваются на общей выборке событий. "
               "Источник: серверные ряды размерного D−N, GSFLAI v2 и ISFAI v2."]
    (OUTPUT / "tables" / "x_class_median_lags.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

def download_control(url):
    path = OUTPUT / "cache" / f"x93_map_{MAP_PRODUCT}.h5"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        partial = path.with_suffix(".partial")
        with urlopen(url + f"maps/map_{MAP_PRODUCT}.h5", timeout=120) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        partial.replace(path)
    return path


def remote_frames(base, events):
    base = base.rstrip("/")
    with urlopen(base + "/api/events", timeout=60) as response:
        inventory = json.load(response)

    def csv(url, column, floor=False):
        try:
            with urlopen(url, timeout=90) as response:
                f = pd.read_csv(io.BytesIO(response.read()))
        except HTTPError as exc:
            if exc.code == 404:
                return pd.Series(dtype=float)
            raise
        times = pd.to_datetime(f.iloc[:, 0], utc=True, errors="coerce", format="mixed")
        data = pd.to_numeric(f[column], errors="coerce")
        if "xrsb_quality" in f and column == "xrsb":
            data = data.where(pd.to_numeric(f.xrsb_quality, errors="coerce").eq(0))
        if floor:
            return data.groupby(times.dt.floor("min")).mean()
        return data.where(times.eq(times.dt.floor("min"))).groupby(times).mean().dropna()

    def event_frames(row):
        event = row["name"]
        url = base + "/" + quote(row["path"], safe="/") + "/"
        solar_data = [csv(url + "goes_xray/goes_xray.csv", "xrsb", True),
                      csv(url + "soho_sem/soho_sem.csv", "flux_26_34", True)]
        frames = []
        for product in PRODUCTS:
            paths = [f"indices/indices_{product}.csv",
                     f"indices_versions/gsflai_cos_2sigma_v2/{product}.csv",
                     f"indices_versions/isfai_chapman_v2/{product}.csv"]
            series = [csv(url + p, c).rename(m) for p, c, m in
                      zip(paths, ("day_night_index", "value", "value"), METHODS)]
            f = pd.concat(series, axis=1).sort_index()
            if f.empty:
                continue
            for driver, data in zip(DRIVERS, solar_data):
                f[driver] = data
            path = None
            if event == CONTROL and product == MAP_PRODUCT:
                path = download_control(url)
            frames.append((event, product, url, url, path, f))
        return frames

    selected = [row for row in inventory if row["name"] in events and row["indices_ready"]]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for rows in pool.map(event_frames, selected):
            yield from rows


def local_frames(roots):
    for (event, product), (path, solar_root) in sources(roots).items():
        frame = pd.DataFrame([(stamp, *values(raw, stamp, product)[0]) for stamp, raw in epochs(path)],
                             columns=["time", *METHODS]).set_index("time")
        for (folder, col), driver in zip([("goes_xray", "xrsb"), ("soho_sem", "flux_26_34")], DRIVERS):
            frame[driver] = solar(solar_root, folder, col)
        yield event, product, path, solar_root, path, frame


def plot_stats(cat, metrics, summary):
    colors = dict(C="#111111", M="#d62728", X="#0057b8")
    markers = dict(zip(colors, ("o", "s", "^")))
    for name, x, y, xlabel, ylabel, data in [
        ("p11_flux_angle", "theta_deg", "class_flux", "Heliocentric angle (°)", "GOES class-implied peak flux\n(W m⁻²)", cat),
        ("p16_isfai_angle", "theta_deg", "maximum", "Heliocentric angle (°)", "ISFAI maximum (TECU)",
         metrics.query("method == 'ISFAI v2' and product == @MAP_PRODUCT")),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
        for c, color in colors.items():
            f = data[data.letter == c]
            ax.scatter(f[x], f[y], c=color, label=c, marker=markers[c], s=24, alpha=.72)
        ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(0, 90), xticks=range(0, 91, 15))
        if name.startswith("p11"):
            ax.set_yscale("log")
        ax.grid(alpha=.18)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3)
        save(fig, name)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True, layout="constrained")
    fig.get_layout_engine().set(wspace=.10)
    for ax, (c, color) in zip(axes, colors.items()):
        f = cat.loc[cat.letter == c, "duration_min"].dropna()
        f = f[f.between(0, 60)]
        ax.hist(f, bins=np.arange(0, 61, 5), color=color, histtype="step", linewidth=3,
                linestyle=dict(zip(colors, ("-", "--", ":")))[c])
        ax.text(.9, .92, c, transform=ax.transAxes)
        ax.set(xlim=(0, 60), xticks=(0, 20, 40, 60))
        ax.grid(alpha=.12)
    axes[0].set_ylabel("Number of flares (1)")
    fig.supxlabel("Flare duration (min)")
    save(fig, "p12_duration")

    fig, axes = plt.subplots(1, 2, figsize=(13, 8.5), layout="constrained", sharey=True)
    keys = pd.MultiIndex.from_product([colors, PRODUCTS], names=["letter", "product"])
    for ax, driver in zip(axes, DRIVERS):
        f = summary[summary.driver == driver].set_index(["letter", "product", "method"])
        m = f["mean_r"].unstack("method").reindex(index=keys, columns=METHODS)
        image = ax.imshow(m, vmin=0, vmax=1, cmap="Reds", aspect="auto")
        ax.set(title="X-ray · GOES/XRSB" if ax is axes[0] else "EUV · SEM 26–34 nm",
               xticks=range(3), xticklabels=("D-N", "GSFLAI", "ISFAI"),
               yticks=range(len(keys)), yticklabels=[f"{c} · {LABELS[PRODUCTS.index(p)]}" for c, p in keys])
        ax.grid(False)
        for boundary in (3.5, 7.5):
            ax.axhline(boundary, color="white", lw=2)
        for (i, j), val in np.ndenumerate(m.to_numpy()):
            ax.text(j, i, f"{val:.2f}" if np.isfinite(val) else "—", ha="center", va="center",
                    color="white" if abs(val) > .65 else "black", fontsize=20)
    fig.colorbar(image, ax=axes, ticks=np.linspace(0, 1, 6), label="Mean event maximum r (1)")
    save(fig, "p14_correlations")

    complete = metrics.dropna(subset=["maximum"]).groupby("event").filter(lambda g: len(g) == 12)
    winners = complete.loc[complete.groupby("event")["maximum"].idxmax()] if len(complete) else complete
    table(winners, "winning_product")
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
    rng = np.random.default_rng(0)
    for ax, (c, color) in zip(axes, colors.items()):
        for i, p in enumerate(PRODUCTS):
            f = winners[(winners["product"] == p) & (winners.letter == c)]
            ax.scatter(f.duration_min, i + rng.uniform(-.10, .10, len(f)), c=color, s=22, marker=markers[c])
        ax.set(yticks=range(4), yticklabels=LABELS, ylim=(3.5, -.5), xlim=(0, None))
        ax.set_title(c, loc="right", fontsize=20, pad=4)
        ax.grid(alpha=.15)
    axes[-1].set_xlabel("Flare duration (min)")
    save(fig, "p17_winning_product")
    for page, c in enumerate(colors, 18):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True, layout="constrained")
        fig.get_layout_engine().set(wspace=.12, hspace=.08)
        for ax, p, label in zip(axes.flat, PRODUCTS, LABELS):
            f = metrics.query("letter == @c and product == @p and method == 'ISFAI v2'").dropna(subset=["r2"])
            if c == "C":
                # Figure-only exclusion; keep the event in tables and other figures.
                f = f[f.event != "2023-10-25_C1.9"]
            ax.scatter(f.duration_min, f.r2, c=colors[c], marker=markers[c], s=23, alpha=.75)
            ax.set(title=label if p == "roti" else f"{label} min", ylim=(0, 1), xlim=(0, None),
                   yticks=np.linspace(0, 1, 6))
            ax.grid(alpha=.18)
        fig.supxlabel("Flare duration (min)")
        fig.supylabel("Event regression R² (1)")
        save(fig, f"p{page}_r2_{c}")


def set_plt_def_params(dpi=200):
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 24, "axes.titlesize": 24, "axes.labelsize": 26,
        "xtick.labelsize": 22, "ytick.labelsize": 22, "legend.fontsize": 21,
        "xtick.major.pad": 5, "ytick.major.pad": 5,
        "xtick.major.width": 2, "ytick.major.width": 2,
        "axes.linewidth": 1.5, "lines.linewidth": 4, "lines.markersize": 8,
        "grid.linewidth": 1, "grid.alpha": .3, "figure.dpi": dpi,
        "legend.frameon": True, "pdf.fonttype": 42,
    })


def main():
    global OUTPUT
    set_plt_def_params()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps-root", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--server", default="http://10.0.6.78:23481")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--replot", action="store_true", help="Reuse previously computed event tables")
    args = parser.parse_args()
    OUTPUT = args.output
    for folder in ("figures", "tables"):
        (OUTPUT / folder).mkdir(parents=True, exist_ok=True)
    cat = pd.read_csv(STUDY / "00_data_inventory/source_data/all_flares.csv")
    cat["event"] = cat.date + "_" + cat["class"]
    cat["letter"] = cat["class"].str[0]
    cat["class_flux"] = pd.to_numeric(cat["class"].str[1:], errors="coerce") * cat.letter.map({"C":1e-6,"M":1e-5,"X":1e-4})
    cat["theta_deg"] = np.degrees(np.arcsin((np.hypot(cat.hpc_x, cat.hpc_y) / 960).where(lambda s: s <= 1)))
    for k in ("start_time", "peak_time", "end_time"):
        cat[k] = pd.to_datetime(cat[k], utc=True, format="mixed", errors="coerce")
    lookup = cat.drop_duplicates("event", keep=False).set_index("event")
    if args.replot:
        data = pd.read_csv(OUTPUT / "tables" / "time_series.csv")
        control = data.query("event == @CONTROL and product == @MAP_PRODUCT").copy()
        control["time"] = pd.to_datetime(control.time, utc=True)
        path = download_control(f"{args.server.rstrip('/')}/X/{CONTROL}/")
        spatial(path, lookup.loc[CONTROL], control.set_index("time").sort_index())
        summary = pd.read_csv(OUTPUT / "tables" / "correlation_summary.csv")
        x_lag_table(summary)
        metrics = refresh_regression(data, lookup, pd.read_csv(OUTPUT / "tables" / "event_metrics.csv"))
        table(metrics, "event_metrics")
        plot_stats(cat, metrics, summary)
        return
    table(cat, "catalog")
    series, metrics, correlations, coverage = [], [], [], []
    inputs = (local_frames([ROOT / "results", *args.maps_root]) if args.local
              else remote_frames(args.server, set(lookup.index)))
    for event, product, source, solar_root, path, frame in inputs:
        if frame.empty:
            continue
        series.append(frame.assign(event=event, product=product).reset_index())
        coverage.append(dict(event=event, product=product, source=source, solar_source=solar_root,
                             start=frame.index.min(), end=frame.index.max(), n=len(frame),
                             n_goes=frame[DRIVERS[0]].count(), n_sem=frame[DRIVERS[1]].count(),
                             catalog_match=event in lookup.index))
        if event not in lookup.index:
            continue
        row = lookup.loc[event]
        if row[["start_time", "peak_time", "end_time"]].isna().any():
            continue
        if event == CONTROL and product == MAP_PRODUCT and path is not None:
            spatial(path, row, frame)
        start = row.start_time - pd.Timedelta(minutes=15)
        end = row.end_time + pd.Timedelta(minutes=15)
        f = frame.loc[start:end].replace([np.inf, -np.inf], np.nan)
        total = len(pd.date_range(row.peak_time, end, freq="min"))
        response = f.loc[row.peak_time:end]
        shared = f.loc[f[list(METHODS)].notna().all(axis=1)]
        for method in METHODS:
            s = response[method].dropna()
            metrics.append(dict(event=event, product=product, method=method, letter=row.letter,
                                duration_min=row.duration_min, theta_deg=row.theta_deg,
                                n_response=len(s), expected_response=total,
                                maximum=s.max() if total and len(s) == total else np.nan,
                                r2=fit_r2(shared, method)))
        for driver in DRIVERS:
            best = {}
            for lag in range(-15, 16):
                solar_values = f[driver].reindex(shared.index - pd.Timedelta(minutes=lag)).to_numpy()
                valid = np.isfinite(solar_values)
                for method in METHODS:
                    r = pearson(shared[method].to_numpy()[valid], solar_values[valid])
                    if np.isfinite(r) and (method not in best or (r, -abs(lag)) > (best[method][0], -abs(best[method][1]))):
                        best[method] = (r, lag, valid.sum())
            if len(best) == len(METHODS):
                correlations.extend(dict(event=event, letter=row.letter, product=product, driver=driver,
                                         method=m, r=r, lag=lag, n_pairs=n) for m, (r, lag, n) in best.items())
    metrics = pd.DataFrame(metrics)
    corr = pd.DataFrame(correlations, columns=["event","letter","product","driver","method","r","lag","n_pairs"])
    summary = corr.groupby(["letter", "product", "driver", "method"]).agg(
        n=("r", "size"), mean_r=("r", "mean"), median_lag=("lag", "median"),
        q1_lag=("lag", lambda s: s.quantile(.25)), q3_lag=("lag", lambda s: s.quantile(.75))).reset_index()
    for name, data in [("time_series", pd.concat(series)), ("coverage", pd.DataFrame(coverage)),
                       ("event_metrics", metrics), ("event_correlations", corr), ("correlation_summary", summary)]:
        table(data, name)
    x_lag_table(summary)
    plot_stats(cat, metrics, summary)


if __name__ == "__main__":
    main()
