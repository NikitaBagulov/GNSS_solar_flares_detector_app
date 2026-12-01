import math
import numpy as np


def solar_time_params(timestamp):
    y = timestamp.year
    m = timestamp.month
    d = timestamp.day
    hh = timestamp.hour
    mm = timestamp.minute
    ss = timestamp.second + timestamp.microsecond / 1_000_000

    jd = julian_day(y, m, d, hh, mm, ss)
    T = (jd - 2451545.0) / 36525.0

    decl = sun_position(jd)

    L0 = math.radians((280.46646 + 36000.76983*T) % 360)
    M = math.radians(357.52911 + 35999.05029*T)
    e = 0.016708634 - 0.000042037*T
    y_ = math.tan(math.radians(23.439291 - 0.0130042*T) / 2)**2

    eq_time = 4 * math.degrees(
        y_*math.sin(2*L0)
        - 2*e*math.sin(M)
        + 4*e*y_*math.sin(M)*math.cos(2*L0)
        - 0.5*y_*y_*math.sin(4*L0)
        - 1.25*e*e*math.sin(2*M)
    )

    return decl, eq_time

# -----------------------------------------------------------
# 1) Julian day
# -----------------------------------------------------------

def julian_day(year, month, day, hour, minute, second):
    if month <= 2:
        year -= 1
        month += 12
    A = year // 100
    B = 2 - A + A // 4
    JD = int(365.25 * (year + 4716)) \
         + int(30.6001 * (month + 1)) \
         + day + B - 1524.5
    JD += (hour + minute/60 + second/3600) / 24
    return JD

# -----------------------------------------------------------
# 2) Solar declination
# -----------------------------------------------------------

def sun_position(jd):
    T = (jd - 2451545.0) / 36525.0

    L0 = 280.46646 + 36000.76983*T + 0.0003032*T*T
    L0 %= 360.0

    M = 357.52911 + 35999.05029*T - 0.0001537*T*T
    M = math.radians(M)

    C = (1.914602 - 0.004817*T - 0.000014*T*T)*math.sin(M)
    C += (0.019993 - 0.000101*T)*math.sin(2*M)
    C += 0.000289*math.sin(3*M)

    true_long = math.radians(L0 + C)

    epsilon = math.radians(23.439291 - 0.0130042*T)

    decl = math.asin(math.sin(epsilon) * math.sin(true_long))
    return decl

# -----------------------------------------------------------
# 3) Solar zenith angle
# -----------------------------------------------------------

def solar_zenith(lat_deg, lon_deg, timestamp):
    y = timestamp.year
    m = timestamp.month
    d = timestamp.day
    hh = timestamp.hour
    mm = timestamp.minute
    ss = timestamp.second + timestamp.microsecond / 1_000_000

    jd = julian_day(y, m, d, hh, mm, ss)
    T = (jd - 2451545.0) / 36525.0

    # declination
    decl = sun_position(jd)

    # equation of time (minutes)
    L0 = math.radians((280.46646 + 36000.76983*T) % 360)
    M = math.radians(357.52911 + 35999.05029*T)
    e = 0.016708634 - 0.000042037*T
    y_ = math.tan(math.radians(23.439291 - 0.0130042*T) / 2)**2

    eq_time = 4 * math.degrees(
        y_*math.sin(2*L0)
        - 2*e*math.sin(M)
        + 4*e*y_*math.sin(M)*math.cos(2*L0)
        - 0.5*y_*y_*math.sin(4*L0)
        - 1.25*e*e*math.sin(2*M)
    )

    # true solar time
    time_offset = eq_time + 4 * lon_deg
    tst = hh*60 + mm + ss/60 + time_offset

    # hour angle
    H = math.radians((tst / 4) - 180)

    lat = math.radians(lat_deg)

    cos_chi = (
        math.sin(lat)*math.sin(decl)
        + math.cos(lat)*math.cos(decl)*math.cos(H)
    )

    cos_chi = max(-1.0, min(1.0, cos_chi))
    chi_deg = math.degrees(math.acos(cos_chi))
    return chi_deg, cos_chi

def compute_archived_gsflai_index(dates, time_key):
    if len(dates) < 2:
        return 0.0

    data = np.array(dates, dtype=float)
    lat = np.radians(data[:, 0])
    lon = data[:, 1]
    vals = data[:, 2]

    decl, eq_time = solar_time_params(time_key)

    hh = time_key.hour
    mm = time_key.minute
    ss = time_key.second + time_key.microsecond / 1_000_000

    tst = hh * 60 + mm + ss / 60 + eq_time + 4 * lon
    H = np.radians((tst / 4) - 180)

    cos_chi = (
        np.sin(lat) * np.sin(decl)
        + np.cos(lat) * np.cos(decl) * np.cos(H)
    )

    # 🔒 численная защита
    cos_chi = np.clip(cos_chi, -1.0, 1.0)

    valid = np.isfinite(vals) & np.isfinite(cos_chi)
    mask = (cos_chi > -0.2) & valid

    if np.sum(mask) < 2:
        return 0.0

    x = cos_chi[mask]
    y = vals[mask]

    x_mean = x.mean()
    y_mean = y.mean()

    denom = np.sum((x - x_mean)**2)
    if denom < 1e-12:
        return 0.0

    a1 = np.sum((x - x_mean) * (y - y_mean)) / denom
    return float(a1)


MIN_SPREAD = 1e-12
SIGMA_LIMIT = 2.0


def fit_spatial(x, y):
    if len(x) < 2:
        return np.nan, np.nan
    centered = x - x.mean()
    spread = np.sum(centered ** 2)
    if spread < MIN_SPREAD:
        return np.nan, np.nan
    slope = np.sum(centered * (y - y.mean())) / spread
    return float(slope), float(y.mean() - slope * x.mean())


def gsflai_regression(mu, values, *, clip=True, common_region=False):
    from .chapman import COS70

    mu, values = np.asarray(mu, dtype=float), np.asarray(values, dtype=float)
    mask = (mu >= COS70 - 1e-15 if common_region else mu > -0.2)
    mask &= np.isfinite(mu) & np.isfinite(values)
    x, y = mu[mask], values[mask]
    a0, b0 = fit_spatial(x, y)
    result = dict(n_selected=len(x), n_retained=None, rejected_fraction=np.nan,
                  a0=a0, b0=b0, a1=np.nan, b1=np.nan, sigma_e=np.nan, r2=np.nan)
    if not np.isfinite(a0):
        return result
    residuals = y - (a0 * x + b0)
    sigma = float(np.std(residuals, ddof=0))
    tolerance = 16 * np.finfo(float).eps * max(np.max(np.abs(y)), abs(a0), abs(b0))
    keep = np.abs(residuals) <= SIGMA_LIMIT * sigma + tolerance
    if not clip or sigma <= tolerance:
        keep[:] = True
    x, y = x[keep], y[keep]
    a1, b1 = fit_spatial(x, y)
    total = np.sum((y - y.mean()) ** 2) if len(y) else 0
    r2 = 1 - np.sum((y - (a1 * x + b1)) ** 2) / total if total > 0 else np.nan
    return dict(result, n_retained=len(x), rejected_fraction=1 - len(x) / len(keep),
                a1=a1, b1=b1, sigma_e=sigma, r2=r2)


def compute_gsflai_index(dates, time_key, *, diagnostics=False, legacy=False,
                         common_region=False):
    from .solar_geometry import spatial_observations

    mu, values = spatial_observations(dates, time_key)
    result = gsflai_regression(mu, values, clip=not legacy, common_region=common_region)
    return dict(result, n_input=len(dates)) if diagnostics else result["a1"]

