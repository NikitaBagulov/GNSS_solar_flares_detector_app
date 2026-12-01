"""Spherical exponential-atmosphere Chapman integral on 0–70 degrees."""

from functools import lru_cache
from math import exp, sqrt

import numpy as np
from scipy.integrate import quad

COS70 = float(np.cos(np.deg2rad(70)))
EARTH_RADIUS_KM = 6371.0
DEFAULT_HEIGHT_KM = 200.0
DEFAULT_SCALE_KM = 50.0


def atmosphere_x(height_km=DEFAULT_HEIGHT_KM, scale_km=DEFAULT_SCALE_KM):
    if not np.isfinite(height_km) or height_km < 0 or not np.isfinite(scale_km) or scale_km <= 0:
        raise ValueError("Expected finite height >= 0 and scale > 0 in km")
    return (EARTH_RADIUS_KM + height_km) / scale_km


def chapman_reference(x, mu):
    if not np.isfinite(x) or x <= 0 or not COS70 - 1e-15 <= mu <= 1:
        raise ValueError("Expected X > 0 and cos(70°) <= mu <= 1")
    if mu == 1:
        return 1.0

    def integrand(u):
        # Rationalize the difference and scale by X before taking the root.
        q = u / x
        return exp(-u * (q + 2 * mu) / (1 + sqrt(1 + q * (q + 2 * mu))))

    return quad(integrand, 0, np.inf, epsabs=1e-11, epsrel=1e-11)[0]


@lru_cache(maxsize=16)
def _table(x):
    mu = np.linspace(COS70, 1, 1025)
    return mu, np.array([chapman_reference(x, m) for m in mu])


def chapman(x, mu):
    mu = np.asarray(mu, dtype=float)
    if np.any(~np.isfinite(mu) | (mu < COS70 - 1e-15) | (mu > 1)):
        raise ValueError("Expected cos(70°) <= mu <= 1")
    return np.interp(mu, *_table(float(x)))
