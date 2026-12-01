"""Shared solar geometry for the modified spatial estimators."""

from datetime import timezone

import numpy as np


def spatial_observations(points, timestamp):
    from .gsflai import solar_time_params

    data = np.asarray(points)
    if data.dtype.names:
        data = np.column_stack([data[name] for name in ("lat", "lon", "vals")])
    if not len(data):
        return np.empty(0), np.empty(0)
    lat, lon, values = np.asarray(data, dtype=float)[:, :3].T
    valid = (np.isfinite(lat) & (np.abs(lat) <= 90) & np.isfinite(lon)
             & (lon >= -180) & (lon <= 360) & np.isfinite(values))
    lat = np.deg2rad(lat[valid])
    lon = (lon[valid] + 180) % 360 - 180
    if timestamp.utcoffset() is not None:
        timestamp = timestamp.astimezone(timezone.utc)
    decl, equation = solar_time_params(timestamp)
    minutes = (timestamp.hour * 60 + timestamp.minute
               + (timestamp.second + timestamp.microsecond / 1e6) / 60)
    hour = np.deg2rad((minutes + equation) / 4 + lon - 180)
    mu = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(hour)
    return np.clip(mu, -1, 1), values[valid]
