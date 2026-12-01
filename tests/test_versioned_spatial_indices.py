from datetime import datetime, timedelta, timezone
import csv
import json

import h5py
import numpy as np
import pytest

from index_functions.chapman import COS70, atmosphere_x, chapman, chapman_reference
from index_functions.gsflai import compute_gsflai_index, gsflai_regression
from index_functions.isfai import compute_isfai_index, isfai_estimate
from index_functions.solar_geometry import spatial_observations
from pipeline.versioned_indices import experimental_g2, write_versioned_indices
from results_web.plot_requests import event_series, index_csv_path


@pytest.mark.parametrize("height,scale", [(200, 50), (150, 25), (300, 75), (150, 75), (300, 25)])
def test_chapman(height, scale):
    x = atmosphere_x(height, scale)
    mu = np.cos(np.deg2rad(np.linspace(0, 70, 521)))
    actual = chapman(x, mu)
    expected = np.array([chapman_reference(x, m) for m in mu])
    assert actual[0] == 1
    assert np.all(actual >= 1)
    assert np.all(1 / actual > 0)
    assert np.all(np.diff(actual) > 0)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=0)
    assert chapman_reference(1e7, COS70) == pytest.approx(1 / COS70, rel=1e-6)


def test_gsflai_one_clip_and_signed_data():
    mu = np.linspace(-0.1, 1, 101)
    y = -3 * mu - 2
    exact = gsflai_regression(mu, y)
    assert exact["a1"] == pytest.approx(-3)
    assert exact["n_retained"] == len(mu)
    y[-1] += 1000
    fit = gsflai_regression(np.r_[mu, np.nan, .9, -.21], np.r_[y, 5, np.inf, 1e4])
    assert fit["a0"] != pytest.approx(-3)
    assert fit["a1"] == pytest.approx(-3)
    assert fit["n_selected"] == 101 and fit["n_retained"] == 100
    assert fit["r2"] == pytest.approx(1)
    assert gsflai_regression(mu, np.ones(len(mu)))["a1"] == 0
    assert np.isnan(gsflai_regression([.5, .5], [1, 2])["a1"])
    assert gsflai_regression([0, .5], [1, 2])["n_selected"] == 2  # includes 90°


def test_isfai_inversion_and_cutoff():
    x = atmosphere_x()
    mu = np.array([1, .8, COS70])
    for a in (-5, 0, 8):
        y = a / chapman(x, mu)
        value, count = isfai_estimate(np.r_[mu, 0, COS70 - 1e-5, np.nan, 1],
                                      np.r_[y, 100, 100, 100, np.inf], x=x)
        assert value == pytest.approx(a)
        assert count == 3


def test_geometry_utc_and_missing():
    stamp = datetime(2017, 9, 6, 12, tzinfo=timezone.utc)
    shifted = stamp.astimezone(timezone(timedelta(hours=3)))
    points = [[0, 0, -1], [91, 0, 2], [0, np.nan, 3], [0, 720, 4]]
    assert spatial_observations(points, stamp)[0] == spatial_observations(points, shifted)[0]
    assert spatial_observations(points, stamp)[1].tolist() == [-1]
    for empty in ([], [[0, 180, 1], [0, 179, 5]], [[0, 0, np.inf]]):
        assert np.isnan(compute_gsflai_index(empty, stamp))
        assert np.isnan(compute_isfai_index(empty, stamp))
    daylight = np.array([[0., 0., 0.], [0., 45., 0.]])
    mu, _ = spatial_observations(daylight, stamp)
    daylight[:, 2] = 3 / chapman(atmosphere_x(), mu) + 2
    assert experimental_g2(daylight, stamp, atmosphere_x()) == pytest.approx(5)


def test_versioned_files_are_disjoint_and_match_ui(tmp_path):
    source = tmp_path / "map_roti.h5"
    with h5py.File(source, "w") as maps:
        maps.create_group("data").create_dataset("2017-09-06 12:00:00.000000",
                                                data=[[0, 180, 3]])
    archive = tmp_path / "indices"
    archive.mkdir()
    old = archive / "indices_roti.csv"
    old.write_text("original")
    paths = write_versioned_indices(source, tmp_path, "roti")
    assert len(set(paths.values())) == 4
    for version, path in paths.items():
        key = f"{version}/roti"
        assert index_csv_path(tmp_path, key) == path
        assert key + ":value" in event_series(tmp_path)
        with path.open() as file:
            assert next(csv.DictReader(file))["value"] == ""
        assert json.loads(path.with_suffix(".json").read_text())["version"] == version
    assert write_versioned_indices(source, tmp_path, "roti", scale_km=75) == paths
    assert json.loads(paths["isfai_chapman_v2"].with_suffix(".json").read_text())["scale_km"] == 75
    assert old.read_text() == "original"
