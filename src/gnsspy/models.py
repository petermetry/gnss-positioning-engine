"""GNSS measurement models: broadcast orbits and clocks, atmosphere, coordinates.

References: IS-GPS-200 (orbit/clock algorithm, Klobuchar model), Saastamoinen (1972) troposphere.
"""
from __future__ import annotations

import numpy as np

from .rinex import Ephemeris

C = 299_792_458.0
GM = 3.986005e14                 # WGS84 value used by the GPS broadcast algorithm
OMEGA_E = 7.2921151467e-5        # Earth rotation rate (rad/s)
F_REL = -4.442807633e-10         # relativistic clock constant (s / sqrt(m))
F1, F2 = 1575.42e6, 1227.60e6
LAM1, LAM2 = C / F1, C / F2
WGS84_A, WGS84_F = 6378137.0, 1 / 298.257223563


def _dt_week(t: float, ref: float) -> float:
    d = t - ref
    if d > 302400:
        d -= 604800
    elif d < -302400:
        d += 604800
    return d


def sat_clock(eph: Ephemeris, t: float) -> float:
    """Satellite clock offset (s) at GPS time t (seconds of week), without the relativistic term."""
    d = _dt_week(t, eph.toc)
    return eph.af0 + eph.af1 * d + eph.af2 * d * d


def sat_position(eph: Ephemeris, t: float) -> tuple[np.ndarray, float]:
    """ECEF position (m) at transmit time t and the relativistic clock correction (s)."""
    a = eph.sqrt_a ** 2
    tk = _dt_week(t, eph.toe)
    n = np.sqrt(GM / a ** 3) + eph.dn
    M = eph.m0 + n * tk
    E = M
    for _ in range(30):                               # Kepler's equation
        E_new = M + eph.e * np.sin(E)
        if abs(E_new - E) < 1e-13:
            E = E_new
            break
        E = E_new
    v = np.arctan2(np.sqrt(1 - eph.e ** 2) * np.sin(E), np.cos(E) - eph.e)
    phi = v + eph.omega
    du = eph.cus * np.sin(2 * phi) + eph.cuc * np.cos(2 * phi)
    dr = eph.crs * np.sin(2 * phi) + eph.crc * np.cos(2 * phi)
    di = eph.cis * np.sin(2 * phi) + eph.cic * np.cos(2 * phi)
    u = phi + du
    r = a * (1 - eph.e * np.cos(E)) + dr
    i = eph.i0 + di + eph.idot * tk
    x, y = r * np.cos(u), r * np.sin(u)
    om = eph.omega0 + (eph.omega_dot - OMEGA_E) * tk - OMEGA_E * eph.toe
    pos = np.array([x * np.cos(om) - y * np.cos(i) * np.sin(om),
                    x * np.sin(om) + y * np.cos(i) * np.cos(om),
                    y * np.sin(i)])
    rel = F_REL * eph.e * eph.sqrt_a * np.sin(E)
    return pos, rel


def sagnac(pos: np.ndarray, tau: float) -> np.ndarray:
    """Rotate a satellite position by the Earth rotation during the signal travel time tau."""
    th = OMEGA_E * tau
    c, s = np.cos(th), np.sin(th)
    return np.array([c * pos[0] + s * pos[1], -s * pos[0] + c * pos[1], pos[2]])


def ecef_to_geodetic(xyz: np.ndarray) -> tuple[float, float, float]:
    x, y, z = xyz
    e2 = WGS84_F * (2 - WGS84_F)
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1 - e2))
    for _ in range(10):
        N = WGS84_A / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - N
        lat = np.arctan2(z, p * (1 - e2 * N / (N + h)))
    return lat, lon, h


def enu_matrix(lat: float, lon: float) -> np.ndarray:
    sl, cl, sp, cp = np.sin(lon), np.cos(lon), np.sin(lat), np.cos(lat)
    return np.array([[-sl, cl, 0], [-sp * cl, -sp * sl, cp], [cp * cl, cp * sl, sp]])


def az_el(rx: np.ndarray, sat: np.ndarray) -> tuple[float, float]:
    lat, lon, _ = ecef_to_geodetic(rx)
    e, n, u = enu_matrix(lat, lon) @ (sat - rx)
    return np.arctan2(e, n), np.arctan2(u, np.hypot(e, n))


def klobuchar(t_sow: float, lat: float, lon: float, az: float, el: float, alpha, beta) -> float:
    """Klobuchar L1 ionospheric delay (m), IS-GPS-200 algorithm (semicircle units)."""
    phi_u, lam_u = lat / np.pi, lon / np.pi
    E = el / np.pi
    psi = 0.0137 / (E + 0.11) - 0.022
    phi_i = np.clip(phi_u + psi * np.cos(az), -0.416, 0.416)
    lam_i = lam_u + psi * np.sin(az) / np.cos(phi_i * np.pi)
    phi_m = phi_i + 0.064 * np.cos((lam_i - 1.617) * np.pi)
    t = (43200 * lam_i + t_sow) % 86400
    F = 1.0 + 16.0 * (0.53 - E) ** 3
    amp = max(sum(alpha[k] * phi_m ** k for k in range(4)), 0.0)
    per = max(sum(beta[k] * phi_m ** k for k in range(4)), 72000.0)
    x = 2 * np.pi * (t - 50400) / per
    delay = F * (5e-9 + amp * (1 - x * x / 2 + x ** 4 / 24)) if abs(x) < 1.57 else F * 5e-9
    return C * delay


def saastamoinen(lat: float, h: float, el: float, rh: float = 0.7) -> float:
    """Tropospheric slant delay (m) from a standard atmosphere and the Saastamoinen model."""
    if h < -100 or h > 1e4 or el <= 0:
        return 0.0
    hgt = max(h, 0.0)
    p = 1013.25 * (1 - 2.2557e-5 * hgt) ** 5.2568
    T = 15.0 - 6.5e-3 * hgt + 273.16
    e = 6.108 * rh * np.exp((17.15 * T - 4684.0) / (T - 38.45))
    z = np.pi / 2 - el
    trph = 0.0022768 * p / (1 - 0.00266 * np.cos(2 * lat) - 0.00028 * hgt / 1e3) / np.cos(z)
    trpw = 0.002277 * (1255.0 / T + 0.05) * e / np.cos(z)
    return trph + trpw


def geometry(eph: Ephemeris, t_rx: float, pseudorange: float, rx: np.ndarray):
    """Satellite position at transmit time (Earth-rotation corrected), clock (s) and range (m)."""
    tau = pseudorange / C
    for _ in range(3):
        t_tx = t_rx - tau
        dts = sat_clock(eph, t_tx)
        pos, rel = sat_position(eph, t_tx - dts)
        pos = sagnac(pos, tau)
        rng = np.linalg.norm(pos - rx)
        tau = rng / C
    return pos, dts + rel, rng
