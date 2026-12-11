"""Build separate ±60 min X-flare maps, including dVTEC/dt (TECU/min)."""
import argparse
from collections import Counter, defaultdict
from tempfile import TemporaryDirectory
import runpy
import csv
import json
import logging
import math
import re

from scripts.single_flare_extended import (
    DataManager, PRODUCTS, STEP, datetime, download_simurg_hdf, get_map_chunked,
    get_sites_attrs, h5py, link_samples, np, os, Path, store_maps_time_based,
    time, timedelta, timezone, utc,
)
from simurg_core.plot import DTYPE
from pipeline.IndexCalculator import IndexCalculator, retrieve_data
from pipeline.versioned_indices import write_versioned_indices

PRODUCTS = (*PRODUCTS, "vtec_dt")
ROOT = Path(__file__).resolve().parents[1]
FORMAT = "%Y-%m-%d %H:%M:%S.%f"
LOGGER = logging.getLogger(__name__)


def build_indices(stage, event):
    calc = IndexCalculator()
    dn75 = runpy.run_path(str(ROOT / "solar_ionosphere_study/2026-12-04/dn75.py"))["write_index"]
    (stage / "indices").mkdir()
    for product in PRODUCTS:
        started = time.monotonic()
        LOGGER.info("[%s] Индексы · %s · начало", event, product)
        source = stage / "maps" / f"map_{product}.h5"
        write_versioned_indices(source, stage, product, height_km=calc.height_km, scale_km=calc.scale_km)
        dn75(source, stage / "indices_versions" / "day_night_chi75" / f"{product}.csv")
        epochs = retrieve_data(source)
        if not epochs:
            raise ValueError(f"No whole-minute maps for {product}")
        with (stage / "indices" / f"indices_{product}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["time", *calc.registry.index_functions])
            writer.writeheader()
            for stamp, points in sorted(epochs.items()):
                writer.writerow(dict(time=stamp, **calc.registry.compute_all([tuple(p) for p in points], stamp)))
        LOGGER.info("[%s] Индексы · %s · готово: %d минутных эпох за %.1f с",
                    event, product, len(epochs), time.monotonic()-started)


def rebuild(row, out, manager, args):
    started = time.monotonic()
    event = out.name
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".rebuild-", dir=out) as directory:
        stage = Path(directory)
        complete = process(row, stage, manager, args, event=event)
        audit = json.loads((stage / "coverage.json").read_text())
        try:
            if complete:
                build_indices(stage, event)
                LOGGER.info("[%s] Публикация · замена карт и индексов в %s", event, out)
                for folder in ("maps", "indices", "indices_versions"):
                    for src in sorted((stage / folder).rglob("*")):
                        if src.is_file():
                            dest = out / src.relative_to(stage)
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            src.chmod(0o644)
                            src.replace(dest)
        except Exception as exc:
            complete = False
            audit["errors"].append(f"indices/publication: {exc}")
            LOGGER.exception("[%s] Ошибка расчёта индексов или публикации", event)
        audit.update(complete=complete, published=complete)
        (stage / "coverage.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        (stage / "coverage.json").replace(out / "coverage.json")
        if complete:
            LOGGER.info("[%s] Публикация · готово за %.1f с", event, time.monotonic()-started)
        else:
            LOGGER.warning("[%s] Комплект не завершён · пропуски по продуктам: %s · ошибок: %d · отчёт: %s",
                           event, {p: len(v) for p, v in audit["missing"].items()},
                           len(audit["errors"]), out / "coverage.json")
        return complete


def tec_kind(attrs, fallback):
    """Only explicit metadata determines TEC geometry automatically."""
    detected = set()
    for key in ("tec_type", "tec_kind", "tec_geometry", "long_name", "standard_name", "description"):
        text = str(attrs.get(key, "")).lower()
        if re.search(r"\b(?:stec|slant(?:\s+total\s+electron\s+content|\s+tec)?)\b", text):
            detected.add("slant")
        if re.search(r"\b(?:vtec|vertical(?:\s+total\s+electron\s+content|\s+tec)?)\b", text):
            detected.add("vertical")
    if len(detected) > 1:
        raise ValueError("Ambiguous TEC geometry metadata")
    return next(iter(detected), fallback)


def rate_maps(paths, first, last, fallback, audit):
    links = defaultdict(list)
    start, end = first.timestamp(), last.timestamp()
    for path in paths:
        with h5py.File(path) as f:
            for name, site in f.items():
                if not isinstance(site, h5py.Group) or not {"lat", "lon"} <= set(site.attrs):
                    continue
                for sat, link in site.items():
                    fields = ("timestamp", "tec", "elevation", "azimuth")
                    if not isinstance(link, h5py.Group) or not set(fields) <= set(link):
                        continue
                    try:
                        t = link["timestamp"][:]
                        ids = np.flatnonzero((t >= start-STEP) & (t <= end) & (t % STEP == 0))
                        if not len(ids):
                            continue
                        tags = [tec_kind(a, None) for a in (link["tec"].attrs, link.attrs, f.attrs)]
                        types = set(tags) - {None}
                        if len(types) > 1:
                            raise ValueError("Conflicting TEC geometry metadata")
                        kind = next(iter(types), fallback)
                        if kind is None:
                            raise ValueError("TEC geometry not declared; confirm --unlabelled-tec")
                        lat, lon = float(site.attrs["lat"]), float(site.attrs["lon"])
                        if not (abs(lat) <= np.pi/2 and abs(lon) <= 2*np.pi):
                            raise ValueError("Invalid receiver coordinates in radians")
                        tec, el, az = (link[k][ids] for k in fields[1:])
                        links[name, sat, lat, lon].append((kind, (t[ids], tec, el, az)))
                        audit["tec_geometry"][kind] += 1
                        audit["tec_geometry"]["unlabelled"] += not types
                    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
                        audit["errors"].append(f"{path.name}/{name}/{sat}: {exc}")
    result = defaultdict(list)
    for (name, sat, lat, lon), tagged in links.items():
        kinds, parts = zip(*tagged)
        if len(set(kinds)) != 1:
            audit["errors"].append(f"{name}/{sat}: TEC geometry changes across UTC days")
            continue
        for stamp, el, az, _, _, rate in link_samples(
                *(np.concatenate(a) for a in zip(*parts)), already_vertical=kinds[0] == "vertical"):
            if stamp < start or not np.isfinite(rate):
                continue
            psi = np.pi/2 - el - np.arcsin(6371/6671 * np.cos(el))
            phi = np.arcsin(np.clip(np.sin(lat)*np.cos(psi) + np.cos(lat)*np.sin(psi)*np.cos(az), -1, 1))
            lam = lon + np.arctan2(np.sin(az)*np.sin(psi)*np.cos(lat), np.cos(psi)-np.sin(lat)*np.sin(phi))
            result[datetime.fromtimestamp(stamp, timezone.utc)].append(
                (np.degrees(phi), (np.degrees(lam)+180) % 360-180, rate))
    return {t: np.array(rows, dtype=DTYPE) for t, rows in result.items()}


def retry(action, attempts, *, label):
    for i in range(attempts):
        try:
            return action()
        except Exception as exc:
            if i + 1 == attempts:
                raise
            LOGGER.warning("%s · попытка %d/%d не удалась: %s · повтор через %d с",
                           label, i+1, attempts, exc, 2**i)
            time.sleep(2**i)


def days(first, last):
    while first <= last:
        yield first
        first += timedelta(days=1)


def process(row, out, manager, args, *, event):
    start, end = utc(row["start_time"]), utc(row["end_time"])
    if end < start:
        raise ValueError("End precedes start")
    first = datetime.fromtimestamp(math.ceil((start.timestamp()-3600)/STEP)*STEP, timezone.utc)
    last = datetime.fromtimestamp(math.floor((end.timestamp()+3600)/STEP)*STEP, timezone.utc)
    out.mkdir(parents=True, exist_ok=True)
    audit = dict(start=first.isoformat(), end=last.isoformat(), errors=[], missing={},
                 tec_geometry=dict(slant=0, vertical=0, unlabelled=0))
    times = [first + timedelta(seconds=k) for k in range(0, int((last-first).total_seconds())+1, STEP)]
    LOGGER.info("[%s] Окно UTC · %s — %s · %d эпох с шагом %d с", event, first, last, len(times), STEP)
    paths = {}
    for day in days((first-timedelta(seconds=STEP)).date(), last.date()):
        try:
            LOGGER.info("[%s] SIMuRG · %s · поиск в кэше или загрузка", event, day)
            paths[day] = retry(lambda: download_simurg_hdf(day, manager), args.attempts,
                               label=f"[{event}] SIMuRG {day}")
            LOGGER.info("[%s] SIMuRG · %s · файл готов: %s", event, day, paths[day])
        except Exception as exc:
            audit["errors"].append(f"{day}: {exc}")
            LOGGER.error("[%s] SIMuRG · %s · файл недоступен: %s", event, day, exc)
    maps = out / "maps"
    maps.mkdir(exist_ok=True)
    for product in PRODUCTS:
        started = last_log = time.monotonic()
        LOGGER.info("[%s] Карты · %s · начало", event, product)
        target = maps / f"map_{product}.h5"
        temp = target.with_suffix(".part")
        temp.unlink(missing_ok=True)
        stored = set()

        def write(chunk):
            nonlocal last_log
            valid = {t: a[np.isfinite(a["vals"])] for t, a in chunk.items() if t.strftime(FORMAT) in expected}
            valid = {t: a for t, a in valid.items() if len(a) and t.strftime(FORMAT) not in stored}
            if valid:
                store_maps_time_based({"product": product, "units": "TECU/min" if product == "vtec_dt"
                                       else ("TECU/min" if product == "roti" else "TECU")},
                                      valid, str(temp), lock=False)
                stored.update(t.strftime(FORMAT) for t in valid)
            now = time.monotonic()
            if now-last_log >= 30:
                LOGGER.info("[%s] Карты · %s · записано %d/%d эпох", event, product, len(stored), len(expected))
                last_log = now

        expected = {t.strftime(FORMAT) for t in times}
        try:
            if product == "vtec_dt":
                write(rate_maps(paths.values(), first, last, args.unlabelled_tec, audit))
            else:
                for day, path in paths.items():
                    day_times = [t for t in times if t.date() == day]
                    for i in range(0, len(day_times), 120):
                        block = day_times[i:i+120]
                        try:
                            chunk = retry(lambda: next(get_map_chunked(get_sites_attrs(path), block, file_path=path,
                                                                       product_types=(product,), chunk=120,
                                                                       roti_type="mapping_function")),
                                          args.attempts, label=f"[{event}] Карты {product} {block[0]}")
                            write(chunk)
                        except Exception as exc:
                            audit["errors"].append(f"{product}/{block[0]}: {exc}")
            if stored:
                temp.replace(target)
        except Exception as exc:
            audit["errors"].append(f"{product}: {exc}")
        finally:
            temp.unlink(missing_ok=True)
        audit["missing"][product] = sorted(expected-stored)
        LOGGER.log(logging.INFO if stored == expected else logging.WARNING,
                   "[%s] Карты · %s · записано %d/%d эпох за %.1f с",
                   event, product, len(stored), len(expected), time.monotonic()-started)
    audit["complete"] = not any(audit["missing"].values()) and not audit["errors"]
    (out / "coverage.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit["complete"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, default=ROOT / "solar_ionosphere_study/00_data_inventory/source_data/all_flares.csv")
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--unlabelled-tec", choices=("slant", "vertical"))
    p.add_argument("--attempts", type=int, default=3)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.attempts < 1:
        p.error("--attempts must be positive")
    os.environ["TZ"] = "UTC"
    time.tzset()
    manager = DataManager(str(args.data_root))
    args.output.mkdir(parents=True, exist_ok=True)
    status = {}
    with args.catalog.open(newline="", encoding="utf-8-sig") as stream:
        unique = {}
        for row in csv.DictReader(stream):
            if re.fullmatch(r"X\d+(?:\.\d+)?", row["class"].strip()):
                unique[tuple(row[k] for k in ("class", "start_time", "peak_time", "end_time"))] = row
        counts = Counter((row["start_time"][:10], row["class"].strip()) for row in unique.values())
        for row in unique.values():
            cls = row["class"].strip()
            if not re.fullmatch(r"X\d+(?:\.\d+)?", cls):
                continue
            key = f"{row['start_time']}_{row['peak_time']}_{row['end_time']}_{cls}"
            if key in status:
                continue
            try:
                flare = utc(row["start_time"])
                peak, end = utc(row["peak_time"]), utc(row["end_time"])
                name = f"{flare:%Y-%m-%d}_{cls}"
                if counts[(row["start_time"][:10], cls)] > 1:
                    name += f"_{flare:%H%M%S}_{peak:%H%M%S}_{end:%Y%m%dT%H%M%S}"
                out = args.output / "X" / name
                coverage = out / "coverage.json"
                if args.resume and coverage.is_file() and json.loads(coverage.read_text()).get("published") and all(
                        (out / "maps" / f"map_{product}.h5").is_file()
                        and (out / "indices" / f"indices_{product}.csv").is_file()
                        for product in PRODUCTS):
                    status[key] = "complete"
                else:
                    status[key] = "complete" if rebuild(row, out, manager, args) else "partial"
            except Exception as exc:
                status[key] = f"failed: {exc}"
            (args.output / "batch_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
            print(key, status[key], flush=True)
    if not status or any(v != "complete" for v in status.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
