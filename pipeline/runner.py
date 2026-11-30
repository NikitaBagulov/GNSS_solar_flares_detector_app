from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import shutil
from typing import Dict, List, Optional

from download_functions.DataManager import DataManager
from plotting.PlotDataLoader import PlotDataLoader
from plotting.Plotter import Plotter, CombinedPlotter
from .DataPreprocessor import DataPreprocessor
from .FlareTracker import FlareTracker
from .IndexCalculator import IndexCalculator
from download_functions.euv import download_soho_sem
from download_functions.simurg_hdf import download_simurg_hdf
from download_functions.xray import download_goes_xray
from pipeline.run_config import RunConfig
from .results_layout import event_results_dir, publish_file, source_file_name


PLOT_X_FLARES_FROM = date(2020, 1, 1)


def should_plot_flare(flare_key: str, flare_date: date | None, flare_class: str | None) -> bool:
    """Plot X-class events from 2020 onward."""
    return bool(
        flare_date is not None
        and flare_date >= PLOT_X_FLARES_FROM
        and flare_class
        and flare_class.strip().upper().startswith("X")
    )


@dataclass(frozen=True)
class PipelineConfig:
    start_date: date
    end_date: date
    min_flare_class: str
    state_json_path: Path
    data_download_path: Path
    run_config: RunConfig
    queue_db_path: Path | None = None


@dataclass(frozen=True)
class DiscoveryDownloadResult:
    state_json_path: Path
    all_flares_csv_path: Path
    flare_keys: List[str]


@dataclass(frozen=True)
class PreprocessingResult:
    flare_keys: List[str]
    maps_by_flare: Dict[str, Dict[str, str]]


@dataclass(frozen=True)
class IndexCalculationResult:
    flare_keys: List[str]
    indices_by_flare: Dict[str, Dict[str, str]]


@dataclass(frozen=True)
class PlottingResult:
    plotted_flare_keys: List[str]


def _build_data_manager(config: PipelineConfig) -> DataManager:
    data_manager = DataManager(
        base_download_dir=str(config.data_download_path),
        existing_data_policy=config.run_config.policy_for("download"),
    )
    data_manager.register_download_function("soho_sem", download_func=download_soho_sem)
    data_manager.register_download_function("goes_xray", download_func=download_goes_xray)
    data_manager.register_download_function(
        "simurg_hdf",
        download_func=download_simurg_hdf,
        default_extension=".h5",
    )
    return data_manager


def _load_tracker(config: PipelineConfig) -> FlareTracker:
    return FlareTracker(
        data_manager=_build_data_manager(config),
        start_date=config.start_date,
        end_date=config.end_date,
        min_flare_class=config.min_flare_class,
        state_file_path=str(config.state_json_path),
    )


def _flare_classes_by_key(tracker: FlareTracker) -> Dict[str, str]:
    flares = tracker._load_all_flares()
    if flares.empty or "flare_key" not in flares.columns or "class" not in flares.columns:
        return {}
    return {
        str(row["flare_key"]): str(row["class"])
        for _, row in flares.iterrows()
        if row.get("flare_key") and row.get("class")
    }


def _event_dir(flare_key: str, flare_classes: Optional[Dict[str, str]] = None) -> Path:
    flare_class = (flare_classes or {}).get(flare_key)
    return event_results_dir(flare_key, flare_class=flare_class)


def _publish_source_files(tracker: FlareTracker, overwrite: bool = False) -> None:
    updated = False
    flare_classes = _flare_classes_by_key(tracker)
    for flare_key, files in list(tracker.state.get("files_by_flare", {}).items()):
        for source in ("goes_xray", "soho_sem"):
            source_path = files.get(source)
            if not source_path or not Path(source_path).exists():
                continue

            original = Path(source_path)
            flare_class = flare_classes.get(flare_key)
            target = (
                _event_dir(flare_key, flare_classes)
                / source
                / source_file_name(source, flare_key, original.suffix or ".csv", flare_class=flare_class)
            )
            published = publish_file(original, target, overwrite=overwrite)
            if published.exists() and str(published) != str(source_path):
                tracker.state["files_by_flare"][flare_key][source] = str(published)
                updated = True

    if updated:
        tracker._save_state(message="Исходные GOES/SOHO опубликованы в results")


def _coerce_flare_date(value) -> date:
    if hasattr(value, "date"):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def _flare_keys_from_tracker(
    tracker: FlareTracker,
    start_date: date | None = None,
    end_date: date | None = None,
) -> List[str]:
    flares = tracker._load_all_flares()
    if flares.empty or "flare_key" not in flares.columns:
        return []
    if start_date is not None or end_date is not None:
        if "date" not in flares.columns:
            return []
        selected_indices = []
        for idx, row in flares.iterrows():
            flare_date = _coerce_flare_date(row["date"])
            if start_date is not None and flare_date < start_date:
                continue
            if end_date is not None and flare_date > end_date:
                continue
            selected_indices.append(idx)
        if not selected_indices:
            return []
        flares = flares.loc[selected_indices]
    return [str(key) for key in flares["flare_key"].dropna().tolist()]


def _flare_date_for_key(tracker: FlareTracker, flare_key: str) -> date | None:
    flares = tracker._load_all_flares()
    if flares.empty or "flare_key" not in flares.columns or "date" not in flares.columns:
        return None
    matched = flares[flares["flare_key"] == flare_key]
    if matched.empty:
        return None
    value = matched.iloc[0]["date"]
    return _coerce_flare_date(value)


def _flare_class_for_key(tracker: FlareTracker, flare_key: str) -> str | None:
    return _flare_classes_by_key(tracker).get(flare_key)


def flare_keys_grouped_by_date(config: PipelineConfig, flare_keys: List[str]) -> List[tuple[date, List[str]]]:
    tracker = _load_tracker(config)
    flares = tracker._load_all_flares()
    if flares.empty or "flare_key" not in flares.columns or "date" not in flares.columns:
        return []

    requested_keys = set(flare_keys)
    if requested_keys:
        flares = flares[flares["flare_key"].astype(str).isin(requested_keys)]

    groups: Dict[date, List[str]] = {}
    for _, row in flares.iterrows():
        flare_key = row.get("flare_key")
        if not flare_key:
            continue
        flare_date = row.get("date")
        flare_date = _coerce_flare_date(flare_date)
        groups.setdefault(flare_date, []).append(str(flare_key))

    return sorted(groups.items(), key=lambda item: item[0])


def run_discovery(config: PipelineConfig) -> DiscoveryDownloadResult:
    tracker = _load_tracker(config)

    tracker._update_flares_from_api()
    tracker.sync_state_with_files()

    flare_keys = _flare_keys_from_tracker(
        tracker,
        start_date=config.start_date,
        end_date=config.end_date,
    )
    return DiscoveryDownloadResult(
        state_json_path=tracker.state_file,
        all_flares_csv_path=tracker.all_flares_file,
        flare_keys=flare_keys,
    )


def run_download_for_flare(config: PipelineConfig, flare_key: str) -> bool:
    tracker = _load_tracker(config)
    flare_date = _flare_date_for_key(tracker, flare_key)
    if flare_date is None:
        return False

    return run_download_for_date(config, flare_date)


def run_download_for_date(config: PipelineConfig, flare_date: date) -> bool:
    tracker = _load_tracker(config)
    result = tracker.data_manager.download_by_date(target_date=flare_date, tracker=tracker)
    if not result:
        return False

    available_sources = list(tracker.data_manager.download_functions.keys())
    all_sources_ok = all(
        payload.get("status") in {"success", "skipped"}
        for payload in result.values()
    )
    all_files_exist = all(
        tracker._check_source_has_data(source, flare_date)
        for source in available_sources
    )
    if all_sources_ok and all_files_exist:
        date_str = flare_date.strftime("%Y-%m-%d")
        tracker.state.setdefault("data_downloaded", [])
        if date_str not in tracker.state["data_downloaded"]:
            tracker.state["data_downloaded"].append(date_str)
            tracker.state["data_downloaded"] = sorted(tracker.state["data_downloaded"])
        tracker._save_state()

    _publish_source_files(
        tracker,
        overwrite=config.run_config.policy_for("download") == "overwrite",
    )
    return all_sources_ok and all_files_exist


def run_discovery_and_download(config: PipelineConfig) -> DiscoveryDownloadResult:
    discovery = run_discovery(config)
    for flare_key in discovery.flare_keys:
        run_download_for_flare(config, flare_key)
    return discovery


def list_known_flare_keys(config: PipelineConfig) -> List[str]:
    tracker = _load_tracker(config)
    return _flare_keys_from_tracker(tracker)


def run_preprocessing(config: PipelineConfig) -> PreprocessingResult:
    tracker = _load_tracker(config)
    _publish_source_files(
        tracker,
        overwrite=config.run_config.policy_for("download") == "overwrite",
    )
    preprocessor = DataPreprocessor(
        input_root=str(config.data_download_path),
        existing_data_policy=config.run_config.policy_for("preprocess"),
    )
    preprocessor.process_all(tracker)
    tracker.sync_state_with_files()

    maps_by_flare: Dict[str, Dict[str, str]] = {}
    for flare_key, files in tracker.state.get("files_by_flare", {}).items():
        maps = files.get("maps") or {}
        if maps:
            maps_by_flare[flare_key] = dict(maps)

    return PreprocessingResult(
        flare_keys=sorted(maps_by_flare.keys()),
        maps_by_flare=maps_by_flare,
    )


def run_preprocessing_for_flare(config: PipelineConfig, flare_key: str) -> PreprocessingResult:
    return run_preprocessing_for_flares(config, {flare_key})


def run_preprocessing_for_flares(config: PipelineConfig, flare_keys: set[str]) -> PreprocessingResult:
    tracker = _load_tracker(config)
    _publish_source_files(
        tracker,
        overwrite=config.run_config.policy_for("download") == "overwrite",
    )
    preprocessor = DataPreprocessor(
        input_root=str(config.data_download_path),
        existing_data_policy=config.run_config.policy_for("preprocess"),
    )
    preprocessor.process_all(tracker, target_flare_keys=flare_keys)
    tracker.sync_state_with_files()

    maps_by_flare: Dict[str, Dict[str, str]] = {}
    for flare_key in sorted(flare_keys):
        maps = tracker.state.get("files_by_flare", {}).get(flare_key, {}).get("maps") or {}
        if maps:
            maps_by_flare[flare_key] = dict(maps)

    return PreprocessingResult(
        flare_keys=sorted(maps_by_flare.keys()),
        maps_by_flare=maps_by_flare,
    )


def run_index_calculation(config: PipelineConfig) -> IndexCalculationResult:
    tracker = _load_tracker(config)
    _publish_source_files(
        tracker,
        overwrite=config.run_config.policy_for("download") == "overwrite",
    )
    calculator = IndexCalculator(
        existing_data_policy=config.run_config.policy_for("index"),
    )

    flare_keys = list(tracker.state.get("files_by_flare", {}).keys())
    for flare_key in flare_keys:
        calculator.process_single_flare(flare_key, tracker=tracker)

    tracker.sync_state_with_files()

    indices_by_flare: Dict[str, Dict[str, str]] = {}
    for flare_key, files in tracker.state.get("files_by_flare", {}).items():
        indices = files.get("indices") or {}
        if indices:
            indices_by_flare[flare_key] = dict(indices)

    return IndexCalculationResult(
        flare_keys=sorted(indices_by_flare.keys()),
        indices_by_flare=indices_by_flare,
    )


def run_index_calculation_for_flare(
    config: PipelineConfig,
    flare_key: str,
    *,
    force_recompute: bool = False,
) -> IndexCalculationResult:
    tracker = _load_tracker(config)
    _publish_source_files(
        tracker,
        overwrite=config.run_config.policy_for("download") == "overwrite",
    )
    calculator = IndexCalculator(
        existing_data_policy=(
            "overwrite" if force_recompute else config.run_config.policy_for("index")
        ),
    )

    calculator.process_single_flare(flare_key, tracker=tracker)
    tracker.sync_state_with_files()

    indices = tracker.state.get("files_by_flare", {}).get(flare_key, {}).get("indices") or {}
    indices_by_flare = {flare_key: dict(indices)} if indices else {}
    return IndexCalculationResult(
        flare_keys=sorted(indices_by_flare.keys()),
        indices_by_flare=indices_by_flare,
    )


def _plot_single_flare(
    tracker: FlareTracker,
    loader: PlotDataLoader,
    flare_key: str,
    plot_policy: str,
    flare_classes: Dict[str, str],
) -> bool:
    flare_plot_dir = _event_dir(flare_key, flare_classes) / "graphs"
    if plot_policy == "skip" and flare_plot_dir.exists():
        tracker.set_files_for_flare_section(flare_key, "plots", {"root": flare_plot_dir})
        return True
    if plot_policy == "overwrite" and flare_plot_dir.exists():
        shutil.rmtree(flare_plot_dir)
    if plot_policy == "validate" and flare_plot_dir.exists():
        has_valid_plots = any(
            path.is_file() and path.suffix.lower() == ".png" and path.stat().st_size > 0
            for path in flare_plot_dir.rglob("*.png")
        )
        if has_valid_plots:
            tracker.set_files_for_flare_section(flare_key, "plots", {"root": flare_plot_dir})
            return True

    plot_data = loader.load_flare(flare_key)
    if not plot_data:
        return False
    plotter = Plotter(
        plot_data,
        products_to_plot=["roti", "dtec_2_10", "dtec_10_20", "dtec_20_60"],
        output_dir=flare_plot_dir,
    )
    plotter.plot_all()

    combined_plotter = CombinedPlotter(
        plot_data,
        products_to_plot=["roti", "dtec_2_10", "dtec_10_20", "dtec_20_60"],
        output_dir=flare_plot_dir,
    )
    combined_plotter.plot_all()
    tracker.set_files_for_flare_section(flare_key, "plots", {"root": flare_plot_dir})
    return True


def run_plotting(config: PipelineConfig) -> PlottingResult:
    tracker = _load_tracker(config)
    _publish_source_files(
        tracker,
        overwrite=config.run_config.policy_for("download") == "overwrite",
    )
    flare_keys = list(tracker.state.get("files_by_flare", {}).keys())

    loader = PlotDataLoader(tracker.all_flares_file, tracker.state_file)
    plotted_flare_keys: List[str] = []
    plot_policy = config.run_config.policy_for("plot")
    flare_classes = _flare_classes_by_key(tracker)

    for flare_key in flare_keys:
        flare_date = _flare_date_for_key(tracker, flare_key)
        if not should_plot_flare(flare_key, flare_date, flare_classes.get(flare_key)):
            continue
        if _plot_single_flare(tracker, loader, flare_key, plot_policy, flare_classes):
            plotted_flare_keys.append(flare_key)

    return PlottingResult(plotted_flare_keys=plotted_flare_keys)


def run_plotting_for_flare(config: PipelineConfig, flare_key: str) -> PlottingResult:
    tracker = _load_tracker(config)
    _publish_source_files(
        tracker,
        overwrite=config.run_config.policy_for("download") == "overwrite",
    )
    loader = PlotDataLoader(tracker.all_flares_file, tracker.state_file)
    plot_policy = config.run_config.policy_for("plot")
    flare_classes = _flare_classes_by_key(tracker)
    flare_date = _flare_date_for_key(tracker, flare_key)
    if not should_plot_flare(flare_key, flare_date, flare_classes.get(flare_key)):
        return PlottingResult(plotted_flare_keys=[])
    plotted = _plot_single_flare(tracker, loader, flare_key, plot_policy, flare_classes)
    return PlottingResult(plotted_flare_keys=[flare_key] if plotted else [])
