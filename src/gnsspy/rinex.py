"""Minimal RINEX 2.10 readers (GPS observation and navigation files), written from the format spec."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

GPS_EPOCH = dt.datetime(1980, 1, 6)


def gps_seconds(t: dt.datetime) -> tuple[int, float]:
    """GPS week and seconds of week for a GPS-time datetime."""
    d = (t - GPS_EPOCH).total_seconds()
    week = int(d // 604800)
    return week, d - week * 604800


def _f(s: str) -> float:
    s = s.strip().replace("D", "E").replace("d", "E")
    return float(s) if s else 0.0


@dataclass
class ObsFile:
    marker: str
    approx_xyz: np.ndarray
    obs_types: list[str]
    interval: float
    epochs: list[dt.datetime] = field(default_factory=list)
    # data[epoch_index][sat] = {obs_type: (value, lli)}
    data: list[dict] = field(default_factory=list)

    def series(self, sat: str, obs: str) -> np.ndarray:
        return np.array([d.get(sat, {}).get(obs, (np.nan, 0))[0] for d in self.data])

    @property
    def satellites(self) -> list[str]:
        return sorted({s for d in self.data for s in d})


def read_obs(path: Path) -> ObsFile:
    lines = Path(path).read_text().splitlines()
    marker, xyz, types, interval = "", np.zeros(3), [], 30.0
    i = 0
    while i < len(lines):
        label = lines[i][60:].strip()
        if label == "MARKER NAME":
            marker = lines[i][:60].strip()
        elif label == "APPROX POSITION XYZ":
            xyz = np.array([float(v) for v in lines[i][:60].split()])
        elif label == "# / TYPES OF OBSERV":
            n = int(lines[i][:6])
            types += lines[i][6:60].split()
            while len(types) < n:
                i += 1
                types += lines[i][6:60].split()
        elif label == "INTERVAL":
            interval = float(lines[i][:60])
        elif label == "END OF HEADER":
            i += 1
            break
        i += 1
    out = ObsFile(marker, xyz, types, interval)
    n_lines_per_sat = int(np.ceil(len(types) / 5))
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        flag = int(ln[28]) if ln[28:29].strip() else 0
        nsat = int(ln[29:32]) if ln[29:32].strip() else 0
        if flag > 1:                      # event record (e.g. 4 = header lines follow): skip it
            i += 1 + nsat
            continue
        yy, mo, dd, hh, mi = (int(ln[k:k + 3]) for k in (0, 3, 6, 9, 12))
        sec = float(ln[15:26])
        sats = []
        txt = ln[32:68]
        while len(sats) < nsat:
            for k in range(0, len(txt), 3):
                if len(sats) < nsat and txt[k:k + 3].strip():
                    sats.append(txt[k:k + 3].replace(" ", "0"))
            if len(sats) < nsat:
                i += 1
                txt = lines[i][32:68]
        i += 1
        year = 2000 + yy if yy < 80 else 1900 + yy
        t = dt.datetime(year, mo, dd, hh, mi) + dt.timedelta(seconds=sec)
        rec = {}
        for s in sats:
            raw = "".join(lines[i + k].ljust(80) for k in range(n_lines_per_sat))
            i += n_lines_per_sat
            vals = {}
            for j, ty in enumerate(types):
                fld = raw[j * 16:(j + 1) * 16]
                v = fld[:14].strip()
                lli = fld[14:15].strip()
                if v:
                    vals[ty] = (float(v), int(lli) if lli else 0)
            if s.startswith("G"):
                rec[s] = vals
        out.epochs.append(t)
        out.data.append(rec)
    return out


@dataclass
class Ephemeris:
    prn: str
    toc: float      # seconds of week of the clock reference
    week: int
    af0: float
    af1: float
    af2: float
    iode: float
    crs: float
    dn: float
    m0: float
    cuc: float
    e: float
    cus: float
    sqrt_a: float
    toe: float
    cic: float
    omega0: float
    cis: float
    i0: float
    crc: float
    omega: float
    omega_dot: float
    idot: float
    health: float
    tgd: float


@dataclass
class NavFile:
    ion_alpha: np.ndarray
    ion_beta: np.ndarray
    ephemerides: dict[str, list[Ephemeris]]

    def select(self, prn: str, t_sow: float) -> Ephemeris | None:
        """Healthy ephemeris with toe closest to t (within 2 h)."""
        best = None
        for e in self.ephemerides.get(prn, []):
            if e.health != 0:
                continue
            d = abs(t_sow - e.toe)
            if d <= 7200 + 1 and (best is None or d < abs(t_sow - best.toe)):
                best = e
        return best


def read_nav(path: Path) -> NavFile:
    lines = Path(path).read_text().splitlines()
    alpha, beta = np.zeros(4), np.zeros(4)
    i = 0
    while True:
        label = lines[i][60:].strip()
        if label == "ION ALPHA":
            alpha = np.array([_f(lines[i][2 + 12 * k:14 + 12 * k]) for k in range(4)])
        elif label == "ION BETA":
            beta = np.array([_f(lines[i][2 + 12 * k:14 + 12 * k]) for k in range(4)])
        elif label == "END OF HEADER":
            i += 1
            break
        i += 1
    ephs: dict[str, list[Ephemeris]] = {}
    while i + 7 < len(lines):
        rec = lines[i:i + 8]
        i += 8
        l0 = rec[0]
        prn = f"G{int(l0[:2]):02d}"
        yy, mo, dd, hh, mi = (int(l0[k:k + 3]) for k in (2, 5, 8, 11, 14))
        sec = float(l0[17:22])
        year = 2000 + yy if yy < 80 else 1900 + yy
        week, toc = gps_seconds(dt.datetime(year, mo, dd, hh, mi) + dt.timedelta(seconds=sec))
        af = [_f(l0[22 + 19 * k:41 + 19 * k]) for k in range(3)]
        v = [_f(ln.ljust(80)[3 + 19 * k:22 + 19 * k]) for ln in rec[1:] for k in range(4)]
        e = Ephemeris(prn, toc, week, *af, iode=v[0], crs=v[1], dn=v[2], m0=v[3], cuc=v[4], e=v[5], cus=v[6],
                      sqrt_a=v[7], toe=v[8], cic=v[9], omega0=v[10], cis=v[11], i0=v[12], crc=v[13], omega=v[14],
                      omega_dot=v[15], idot=v[16], health=v[21], tgd=v[22])
        ephs.setdefault(prn, []).append(e)
    return NavFile(alpha, beta, ephs)
