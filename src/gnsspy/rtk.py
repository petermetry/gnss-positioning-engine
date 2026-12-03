"""Relative carrier-phase positioning (RTK) with double differences, an EKF and LAMBDA.

Double differences (rover r, base b, satellite j, reference satellite k):

    DD L = (rho_r^j - rho_b^j) - (rho_r^k - rho_b^k) + lambda (N^j - N^k) + e

Receiver and satellite clocks cancel. Over a 3 km baseline, orbit errors and ionospheric and
tropospheric delays cancel to the millimetre level. The filter keeps *single-difference* ambiguities
per satellite and frequency as states (as RTKLIB does), so changing the reference satellite does
not reset anything. After each update the double-difference float ambiguities go to LAMBDA. With
a ratio test above the threshold the integer solution is accepted, and the position is
conditioned on it:

    x_fixed = x_float - Q_xN Q_NN^-1 (N_float - N_fixed)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import models as m
from .lambda_ import lambda_fix
from .rinex import NavFile, ObsFile, gps_seconds
from .spp import receiver_clocks, nominal_epoch

LAMS = {"L1": m.LAM1, "L2": m.LAM2}
CODES = {"L1": "C1", "L2": "P2"}


@dataclass
class RTKConfig:
    elev_mask_deg: float = 15.0
    sigma_phase: float = 0.003          # m, zenith
    sigma_code: float = 0.3             # m, zenith
    ratio_threshold: float = 3.0
    kinematic: bool = False
    amb_init_sigma: float = 30.0        # cycles
    slip_gf_threshold: float = 0.05     # m jump of the geometry-free phase combination


@dataclass
class RTKResult:
    t: list = field(default_factory=list)
    float_xyz: list = field(default_factory=list)
    fixed_xyz: list = field(default_factory=list)
    ratio: list = field(default_factory=list)
    fixed: list = field(default_factory=list)
    nsat: list = field(default_factory=list)


def _sigma(el, s0):
    return s0 * (1 + 1 / np.sin(el))


def run_rtk(rover: ObsFile, base: ObsFile, nav: NavFile, base_xyz: np.ndarray, cfg: RTKConfig,
            x0: np.ndarray | None = None) -> RTKResult:
    sats_all = sorted(set(rover.satellites) | set(base.satellites))
    freqs = ("L1", "L2")
    # state layout: 0..2 rover position, then one SD ambiguity (cycles) per (sat, freq)
    amb_index = {(s, f): 3 + i * 2 + j for i, s in enumerate(sats_all) for j, f in enumerate(freqs)}
    nx = 3 + 2 * len(sats_all)
    x = np.zeros(nx)
    P = np.zeros((nx, nx))
    x[:3] = rover.approx_xyz + 2.0 if x0 is None else x0      # start ~3.5 m off
    P[:3, :3] = np.eye(3) * 100.0
    active = set()
    last_gf = {}
    res = RTKResult()
    # Time tags are receiver time: true reception time = tag - receiver clock offset. The receivers
    # here steer their clocks only to within a few ms, and the satellites move ~3 km/s, so the
    # geometry must be computed at each receiver's true reception time (clocks from SPP).
    clk_r, clk_b = receiver_clocks(rover, nav), receiver_clocks(base, nav)
    bidx = {nominal_epoch(t): i for i, t in enumerate(base.epochs)}
    t0 = rover.epochs[0]
    mask = np.radians(cfg.elev_mask_deg)

    for ir, (t, rr) in enumerate(zip(rover.epochs, rover.data)):
        ib = bidx.get(nominal_epoch(t))
        if ib is None or ir not in clk_r or ib not in clk_b:
            continue
        rb = base.data[ib]
        sow_r = gps_seconds(t)[1] - clk_r[ir]
        sow_b = gps_seconds(base.epochs[ib])[1] - clk_b[ib]
        sow = sow_r
        if cfg.kinematic:
            P[:3, :3] += np.eye(3) * 1e2          # position re-estimated every epoch
            P[:3, 3:] = 0
            P[3:, :3] = 0

        # ---- collect single differences ------------------------------------
        rows = {}
        for s in sorted(set(rr) & set(rb)):
            need = ("L1", "L2", "C1", "P2")
            if not all(k in rr[s] and k in rb[s] for k in need):
                continue
            eph = nav.select(s, sow)
            if eph is None:
                continue
            pos_b, _, rng_b = m.geometry(eph, sow_b, rb[s]["C1"][0], base_xyz)
            pos_r, _, rng_r = m.geometry(eph, sow_r, rr[s]["C1"][0], x[:3])
            el = m.az_el(base_xyz, pos_b)[1]
            if el < mask:
                continue
            sd = {f: LAMS[f] * (rr[s][f][0] - rb[s][f][0]) for f in freqs}
            sd |= {CODES[f]: rr[s][CODES[f]][0] - rb[s][CODES[f]][0] for f in freqs}
            slip = rr[s]["L1"][1] & 1 or rb[s]["L1"][1] & 1 or rr[s]["L2"][1] & 1 or rb[s]["L2"][1] & 1
            gf = sd["L1"] - sd["L2"]
            if s in last_gf and abs(gf - last_gf[s]) > cfg.slip_gf_threshold:
                slip = True
            last_gf[s] = gf
            rows[s] = {"sd": sd, "el": el, "rng_r": rng_r, "rng_b": rng_b, "e": (x[:3] - pos_r) / rng_r,
                       "slip": slip}
        if len(rows) < 5:
            continue

        # ---- ambiguity bookkeeping (new satellites, cycle slips) -------------
        for s, r in rows.items():
            for f in freqs:
                k = amb_index[(s, f)]
                if s not in active or r["slip"]:
                    x[k] = (r["sd"][f] - r["sd"][CODES[f]]) / LAMS[f]
                    P[k, :] = 0
                    P[:, k] = 0
                    P[k, k] = cfg.amb_init_sigma ** 2
        for s in active - set(rows):                # satellites that disappeared
            for f in freqs:
                k = amb_index[(s, f)]
                P[k, :] = 0
                P[:, k] = 0
        active = set(rows)

        # ---- double-difference measurement update (two passes, nonlinear) -----
        ref = max(rows, key=lambda s: rows[s]["el"])
        others = [s for s in rows if s != ref]
        for _ in range(2):
            for s, r in rows.items():               # refresh rover geometry
                eph = nav.select(s, sow)
                pos_r, _, rng_r = m.geometry(eph, sow_r, rr[s]["C1"][0], x[:3])
                r["rng_r"], r["e"] = rng_r, (x[:3] - pos_r) / rng_r
            y, H, sig_sd = [], [], []
            for f in freqs:
                for kind in ("phase", "code"):
                    for s in others:
                        rj, rk = rows[s], rows[ref]
                        key = f if kind == "phase" else CODES[f]
                        obs = rj["sd"][key] - rk["sd"][key]
                        pred = (rj["rng_r"] - rj["rng_b"]) - (rk["rng_r"] - rk["rng_b"])
                        h = np.zeros(nx)
                        h[:3] = rj["e"] - rk["e"]
                        if kind == "phase":
                            kj, kk = amb_index[(s, f)], amb_index[(ref, f)]
                            pred += LAMS[f] * (x[kj] - x[kk])
                            h[kj], h[kk] = LAMS[f], -LAMS[f]
                        y.append(obs - pred)
                        H.append(h)
            y, H = np.array(y), np.array(H)
            # covariance of DD = D diag(SD variances) D^T, block per (freq, kind)
            n_o = len(others)
            R = np.zeros((len(y), len(y)))
            for b, (f, kind) in enumerate([(f, kd) for f in freqs for kd in ("phase", "code")]):
                s0 = cfg.sigma_phase if kind == "phase" else cfg.sigma_code
                var = {s: 2 * _sigma(rows[s]["el"], s0) ** 2 for s in rows}
                blk = np.full((n_o, n_o), var[ref]) + np.diag([var[s] for s in others])
                R[b * n_o:(b + 1) * n_o, b * n_o:(b + 1) * n_o] = blk
            S = H @ P @ H.T + R
            K = P @ H.T @ np.linalg.inv(S)
            x = x + K @ y
            P = (np.eye(nx) - K @ H) @ P
            P = (P + P.T) / 2

        # ---- LAMBDA on double-difference ambiguities --------------------------
        idx_ref = {f: amb_index[(ref, f)] for f in freqs}
        D = np.zeros((2 * n_o, nx))
        for b, f in enumerate(freqs):
            for i, s in enumerate(others):
                D[b * n_o + i, amb_index[(s, f)]] = 1
                D[b * n_o + i, idx_ref[f]] = -1
        a = D @ x
        Qa = D @ P @ D.T
        Qxa = P[:3] @ D.T
        fixed_xyz, ratio, ok = x[:3].copy(), 0.0, False
        try:
            Nfix, s2 = lambda_fix(a, Qa)
            ratio = float(s2[1] / s2[0]) if s2[0] > 0 else 999.0
            if ratio >= cfg.ratio_threshold:
                fixed_xyz = x[:3] - Qxa @ np.linalg.solve(Qa, a - Nfix[0])
                ok = True
        except np.linalg.LinAlgError:
            pass
        res.t.append((t - t0).total_seconds())
        res.float_xyz.append(x[:3].copy())
        res.fixed_xyz.append(fixed_xyz)
        res.ratio.append(ratio)
        res.fixed.append(ok)
        res.nsat.append(len(rows))
    for k in ("t", "float_xyz", "fixed_xyz", "ratio", "fixed", "nsat"):
        setattr(res, k, np.array(getattr(res, k)))
    return res
