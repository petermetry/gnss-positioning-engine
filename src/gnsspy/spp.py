"""Single-point positioning (SPP): epoch-wise weighted least squares and an extended Kalman filter.

Observation model for satellite s at receiver r (code, metres):

    P = |x_s - x_r| + c dt_r - c dt_s + I + T + e

* ``L1`` mode: C/A code on L1, Klobuchar ionosphere, broadcast TGD applied.
* ``IF`` mode: ionosphere-free combination (f1^2 C1 - f2^2 P2) / (f1^2 - f2^2), which removes
  ~99.9% of the ionospheric delay at the cost of ~3x the code noise.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import models as m
from .rinex import NavFile, ObsFile, gps_seconds

ELEV_MASK = np.radians(10.0)


def pseudoranges(rec: dict, mode: str) -> dict:
    out = {}
    for s, v in rec.items():
        c1 = v.get("C1", (np.nan,))[0]
        if mode == "L1":
            if np.isfinite(c1):
                out[s] = c1
        else:
            p2 = v.get("P2", (np.nan,))[0]
            if np.isfinite(c1) and np.isfinite(p2):
                out[s] = (m.F1 ** 2 * c1 - m.F2 ** 2 * p2) / (m.F1 ** 2 - m.F2 ** 2)
    return out


def corrected_rows(nav: NavFile, t_sow: float, prs: dict, x: np.ndarray, mode: str, mask=ELEV_MASK):
    """Linearised observation rows at position x: returns H (n,4), residuals (n,), weights, sats, elevations."""
    lat, lon, h = m.ecef_to_geodetic(x) if np.linalg.norm(x) > 1e6 else (0.0, 0.0, -1e9)
    H, v, w, used, els = [], [], [], [], []
    for s, P in prs.items():
        eph = nav.select(s, t_sow)
        if eph is None:
            continue
        pos, dts, rng = m.geometry(eph, t_sow, P, x)
        if np.linalg.norm(x) > 1e6:
            az, el = m.az_el(x, pos)
            if el < mask:
                continue
            trop = m.saastamoinen(lat, h, el)
            ion = m.klobuchar(t_sow, lat, lon, az, el, nav.ion_alpha, nav.ion_beta) if mode == "L1" else 0.0
            tgd = m.C * eph.tgd if mode == "L1" else 0.0
        else:
            el, trop, ion, tgd = np.pi / 2, 0.0, 0.0, 0.0
        u = (x - pos) / rng
        H.append([*u, 1.0])
        v.append(P - (rng - m.C * dts + tgd + ion + trop))
        sig = 0.3 / max(np.sin(el), 0.1) * (3.0 if mode == "IF" else 1.0)   # elevation-dependent noise (m)
        w.append(1.0 / sig ** 2)
        used.append(s)
        els.append(el)
    return np.array(H), np.array(v), np.array(w), used, np.array(els)


@dataclass
class Solution:
    t: np.ndarray            # seconds since first epoch
    xyz: np.ndarray          # (n, 3)
    clock: np.ndarray        # receiver clock (m)
    nsat: np.ndarray
    pdop: np.ndarray
    hdop: np.ndarray
    vdop: np.ndarray


def dops(H: np.ndarray, x: np.ndarray) -> tuple[float, float, float]:
    Q = np.linalg.inv(H.T @ H)
    lat, lon, _ = m.ecef_to_geodetic(x)
    R = m.enu_matrix(lat, lon)
    Qenu = R @ Q[:3, :3] @ R.T
    return float(np.sqrt(np.trace(Q[:3, :3]))), float(np.sqrt(Qenu[0, 0] + Qenu[1, 1])), float(np.sqrt(Qenu[2, 2]))


def solve_ls(obs: ObsFile, nav: NavFile, mode: str = "IF", x0=None) -> Solution:
    """Iterative weighted least squares, independently at every epoch."""
    x = np.zeros(4) if x0 is None else np.r_[x0, 0.0]
    out = {k: [] for k in ("t", "xyz", "clock", "nsat", "pdop", "hdop", "vdop")}
    t0 = obs.epochs[0]
    for t, rec in zip(obs.epochs, obs.data):
        _, sow = gps_seconds(t)
        prs = pseudoranges(rec, mode)
        if len(prs) < 4:
            continue
        for _ in range(10):
            H, v, w, used, _ = corrected_rows(nav, sow, prs, x[:3], mode)
            if len(v) < 4:
                break
            v = v - x[3]
            dx = np.linalg.solve(H.T @ (H * w[:, None]), H.T @ (w * v))
            x += dx
            if np.linalg.norm(dx) < 1e-4:
                break
        if len(v) < 4:
            continue
        p, hd, vd = dops(H, x[:3])
        for k, val in zip(out, ((t - t0).total_seconds(), x[:3].copy(), x[3], len(used), p, hd, vd)):
            out[k].append(val)
    return Solution(*(np.array(out[k]) for k in out))


def solve_ekf(obs: ObsFile, nav: NavFile, mode: str = "IF", static: bool = True, x0=None) -> Solution:
    """Extended Kalman filter: state [x, y, z, c*dt, c*dt_dot].

    static=True models the antenna as fixed (tiny position process noise), which is
    what a reference station is; static=False allows 1 m/sqrt(s) random walk (kinematic).
    """
    ls = solve_ls(obs, nav, mode, x0=x0)
    x = np.r_[ls.xyz[0], ls.clock[0], 0.0]
    P = np.diag([100.0] * 3 + [1e4, 100.0])
    q_pos = 1e-8 if static else 1.0
    out = {k: [] for k in ("t", "xyz", "clock", "nsat", "pdop", "hdop", "vdop")}
    t0 = obs.epochs[0]
    t_prev = None
    for t, rec in zip(obs.epochs, obs.data):
        _, sow = gps_seconds(t)
        tt = (t - t0).total_seconds()
        dt_ = 0.0 if t_prev is None else tt - t_prev
        t_prev = tt
        # predict
        F = np.eye(5)
        F[3, 4] = dt_
        Q = np.diag([q_pos * dt_] * 3 + [100.0 * dt_, 1.0 * dt_])
        x = F @ x
        P = F @ P @ F.T + Q
        prs = pseudoranges(rec, mode)
        H4, v, w, used, _ = corrected_rows(nav, sow, prs, x[:3], mode)
        if len(v) < 4:
            continue
        H = np.hstack([H4, np.zeros((len(v), 1))])
        y = v - x[3]
        R = np.diag(1.0 / w)
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ y
        P = (np.eye(5) - K @ H) @ P
        p, hd, vd = dops(H4, x[:3])
        for k, val in zip(out, (tt, x[:3].copy(), x[3], len(used), p, hd, vd)):
            out[k].append(val)
    return Solution(*(np.array(out[k]) for k in out))


def nominal_epoch(t) -> int:
    """Epoch key rounded to the nearest second (time tags differ by receiver clock steering)."""
    return int(round((t - t.replace(hour=0, minute=0, second=0, microsecond=0)).total_seconds()))


def receiver_clocks(obs: ObsFile, nav: NavFile, mode: str = "IF") -> dict:
    """Receiver clock offset (s) per epoch index from a least-squares SPP."""
    out = {}
    x = np.r_[obs.approx_xyz, 0.0]
    for i, (t, rec) in enumerate(zip(obs.epochs, obs.data)):
        _, sow = gps_seconds(t)
        prs = pseudoranges(rec, mode)
        if len(prs) < 4:
            continue
        for _ in range(6):
            H, v, w, _, _ = corrected_rows(nav, sow, prs, x[:3], mode)
            if len(v) < 4:
                break
            dx = np.linalg.solve(H.T @ (H * w[:, None]), H.T @ (w * (v - x[3])))
            x += dx
            if np.linalg.norm(dx) < 1e-3:
                break
        if len(v) >= 4:
            out[i] = x[3] / m.C
    return out


def enu_errors(sol_xyz: np.ndarray, ref_xyz: np.ndarray) -> np.ndarray:
    lat, lon, _ = m.ecef_to_geodetic(ref_xyz)
    return (m.enu_matrix(lat, lon) @ (sol_xyz - ref_xyz).T).T


def solve_dgnss(rover: ObsFile, base: ObsFile, nav: NavFile, base_xyz: np.ndarray, mode: str = "L1") -> Solution:
    """Code-differential positioning: between-receiver single differences cancel satellite clock and
    orbit errors and (over a short baseline) almost all atmospheric delay. State: rover xyz + relative clock."""
    x = np.r_[rover.approx_xyz + 50.0, 0.0]          # deliberately perturbed start
    out = {k: [] for k in ("t", "xyz", "clock", "nsat", "pdop", "hdop", "vdop")}
    clk_r, clk_b = receiver_clocks(rover, nav), receiver_clocks(base, nav)
    bidx = {nominal_epoch(t): i for i, t in enumerate(base.epochs)}
    t0 = rover.epochs[0]
    for ir, (t, rec) in enumerate(zip(rover.epochs, rover.data)):
        ib = bidx.get(nominal_epoch(t))
        if ib is None or ir not in clk_r or ib not in clk_b:
            continue
        sow = gps_seconds(t)[1] - clk_r[ir]
        sow_b = gps_seconds(base.epochs[ib])[1] - clk_b[ib]
        pr_r = pseudoranges(rec, mode)
        pr_b = pseudoranges(base.data[ib], mode)
        common = sorted(set(pr_r) & set(pr_b))
        for _ in range(8):
            H, v, used = [], [], []
            for s in common:
                eph = nav.select(s, sow)
                if eph is None:
                    continue
                pos_r, _, rng_r = m.geometry(eph, sow, pr_r[s], x[:3])
                pos_b, _, rng_b = m.geometry(eph, sow_b, pr_b[s], base_xyz)
                if m.az_el(x[:3], pos_r)[1] < ELEV_MASK:
                    continue
                H.append([*((x[:3] - pos_r) / rng_r), 1.0])
                v.append((pr_r[s] - pr_b[s]) - (rng_r - rng_b) - x[3])
                used.append(s)
            if len(v) < 4:
                break
            H, v = np.array(H), np.array(v)
            dx = np.linalg.lstsq(H, v, rcond=None)[0]
            x += dx
            if np.linalg.norm(dx) < 1e-4:
                break
        if len(v) < 4:
            continue
        p, hd, vd = dops(H, x[:3])
        for k, val in zip(out, ((t - t0).total_seconds(), x[:3].copy(), x[3], len(used), p, hd, vd)):
            out[k].append(val)
    return Solution(*(np.array(out[k]) for k in out))
