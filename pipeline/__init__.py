"""Pipeline exports, loaded lazily so standalone queue/index tools stay lightweight."""


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from . import runner
    return getattr(runner, name)

__all__ = [
    "PipelineConfig",
    "flare_keys_grouped_by_date",
    "list_known_flare_keys",
    "run_discovery",
    "run_discovery_and_download",
    "run_download_for_date",
    "run_download_for_flare",
    "run_preprocessing",
    "run_preprocessing_for_flares",
    "run_preprocessing_for_flare",
    "run_index_calculation",
    "run_index_calculation_for_flare",
    "run_plotting",
    "run_plotting_for_flare",
    "should_plot_flare",
]
