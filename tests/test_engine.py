import itertools
from pathlib import Path

import numpy as np
import pytest

from gnsspy import lambda_, models, rinex, rtk, spp

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def files():
    return (rinex.read_obs(DATA / "07590920.05o"), rinex.read_obs(DATA / "30400920.05o"),
            rinex.read_nav(DATA / "07590920.05n"))


def test_rinex_parsing(files):
    rover, base, nav = files
    assert rover.marker == "0759" and len(rover.epochs) == 120      # event record skipped
    assert rover.obs_types == ["L1", "C1", "L2", "P2"]
    assert len(nav.ephemerides) > 20 and nav.ion_alpha[0] == pytest.approx(1.118e-8)


def test_broadcast_orbit_radius_and_clock(files):
    rover, _, nav = files
    t = rinex.gps_seconds(rover.epochs[0])[1]
    for prn in ("G03", "G08", "G28"):
        eph = nav.select(prn, t)
        pos, rel = models.sat_position(eph, t)
        assert 26.0e6 < np.linalg.norm(pos) < 27.2e6                  # GPS orbit radius ~26 560 km
        assert abs(rel) < 5e-8 and abs(models.sat_clock(eph, t)) < 1e-3


def test_klobuchar_magnitude(files):
    _, _, nav = files
    d = models.klobuchar(50400.0, np.radians(35), np.radians(139), 0.0, np.radians(30), nav.ion_alpha, nav.ion_beta)
    assert 1.0 < d < 30.0                                             # metres on L1


def _brute_force(a, Q, span=3):
    Qi = np.linalg.inv(Q)
    base = np.round(a).astype(int)
    best = []
    for d in itertools.product(range(-span, span + 1), repeat=len(a)):
        z = base + np.array(d)
        r = a - z
        best.append((float(r @ Qi @ r), tuple(z)))
    best.sort()
    return np.array(best[0][1]), best[0][0], best[1][0]


@pytest.mark.parametrize("seed", range(5))
def test_lambda_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    n = 4
    A = rng.normal(size=(n, n))
    Q = A @ A.T * 0.05 + np.eye(n) * 0.01            # strongly correlated, like GNSS ambiguities
    a = rng.normal(0, 3, n)
    z_bf, s1, s2 = _brute_force(a, Q)
    z, s = lambda_.lambda_fix(a, Q)
    assert np.array_equal(z[0], z_bf)
    assert s[0] == pytest.approx(s1, rel=1e-6) and s[1] == pytest.approx(s2, rel=1e-6)


def test_spp_metre_level(files):
    rover, _, nav = files
    s = spp.solve_ls(rover, nav, "L1")
    e = spp.enu_errors(s.xyz, rover.approx_xyz)
    assert np.sqrt(np.mean(e[:, 0] ** 2 + e[:, 1] ** 2)) < 3.0


def test_rtk_fixes_and_is_reversible(files):
    rover, base, nav = files
    fwd = rtk.run_rtk(rover, base, nav, base.approx_xyz, rtk.RTKConfig(kinematic=True))
    rev = rtk.run_rtk(base, rover, nav, rover.approx_xyz, rtk.RTKConfig())
    assert fwd.fixed.mean() > 0.95
    bl_f = fwd.fixed_xyz[-20:].mean(axis=0) - base.approx_xyz
    bl_r = rover.approx_xyz - rev.fixed_xyz[-1]
    assert np.linalg.norm(bl_f - bl_r) < 0.03
    scatter = spp.enu_errors(fwd.fixed_xyz, fwd.fixed_xyz.mean(axis=0))
    assert np.sqrt(np.mean(scatter[:, :2] ** 2)) < 0.02                 # centimetre-level kinematic RTK
