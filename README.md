# GNSS positioning from scratch: from metres to millimetres

A small, readable GNSS positioning engine in pure Python/NumPy, with no RTKLIB, georinex or GNSS
libraries. It goes from raw RINEX files to every major positioning mode and shows, with real data, what
each modelling step buys:

| Solution | RMS horizontal | RMS vertical |
|---|---:|---:|
| Single-point, L1 code, least squares | 1.36 m | 0.98 m |
| Single-point, iono-free code | 1.87 m | 3.07 m |
| Single-point, L1 code, Kalman filter (static) | 0.57 m | 0.95 m |
| Code-differential (DGNSS), 3.3 km baseline | 0.44 m | 0.68 m |
| RTK, carrier phase, float ambiguities (kinematic) | 8.1 cm | 8.4 cm |
| **RTK, carrier phase, integer ambiguities via LAMBDA (kinematic)** | **0.7 cm** | **1.5 cm** |

Data: one hour of 30 s dual-frequency GPS observations from two GSI GEONET stations in Japan, 3.3 km apart
(RTKLIB's public sample data, 2 April 2005). Code solutions are compared with the station coordinates in
the RINEX headers. RTK is compared with the static fixed solution (see *Validation* for why).

![Accuracy ladder](results/figures/fig4_accuracy_ladder.png)

## What's implemented ([`src/gnsspy`](src/gnsspy))

| Module | Contents |
|---|---|
| `rinex.py` | RINEX 2.10 observation and navigation parsers (event records, continuation lines, LLI flags) |
| `models.py` | Broadcast ephemeris → satellite position (Kepler, harmonic corrections, IS-GPS-200); satellite clock + relativistic term; signal travel time and Earth rotation (Sagnac); Klobuchar ionosphere; Saastamoinen troposphere; ECEF ↔ geodetic ↔ ENU |
| `spp.py` | Weighted least squares SPP (L1 or iono-free), elevation-dependent weights, DOPs; extended Kalman filter (position, clock, clock drift); code-differential DGNSS |
| `rtk.py` | Double-difference carrier phase + code EKF on L1/L2, single-difference ambiguity states (RTKLIB-style), cycle-slip detection (LLI + geometry-free jumps), correlated DD covariance, fixed-solution conditioning |
| `lambda_.py` | LAMBDA integer least squares: LtDL factorisation, Z-transform decorrelation, shrinking-ellipsoid search, ratio test |

## Things that only show up with real data

* **Receiver clock steering.** The two receivers time-tag the "same" epoch a few milliseconds apart
  (e.g. 59:30.005 vs 59:29.996). Satellites move at about 3 km/s, so computing both receivers' geometry at
  the nominal epoch puts metre-level errors into the double differences, and RTK never fixes. The engine
  estimates each receiver's clock by SPP and computes geometry at the true reception time.
* **Event records.** The file contains a mid-stream RINEX event (flag 4, header lines follow). A naive
  parser loses sync there.
* **Iono-free is not always better.** It removes the ionosphere but triples code noise. For a 1-hour
  single-epoch solution the L1 + Klobuchar solution is more accurate here. The trade-off flips for
  long averaging or high solar activity.

![RTK](results/figures/fig3_rtk_kinematic.png)

## Validation

* **LAMBDA** is tested against brute-force integer search on random, strongly correlated covariances
  (identical best and second-best candidates).
* **RTK internal consistency:** processing with the bases swapped gives the same baseline to 0.02 mm. The
  static float solution converges to within 1 cm of the fixed one without any integer constraint.
  Kinematic fixed positions scatter by 7 mm horizontal and 15 mm vertical, with a 100% fix rate and a
  median ratio of 122.
* **Against the header coordinates** the RTK baseline differs by 11.9 cm East and 12.4 cm Up (0.2 cm
  North). The RINEX format defines that header field as *approximate*. Since the float and fixed solutions
  agree, and reversing the stations changes nothing, the discrepancy sits in the header coordinates, not
  the processing. That's why RTK precision is reported against the static solution. Survey-grade
  station coordinates (GSI F3 solution) would settle it.
* The metre-level code results compare against the header coordinates directly, because a 12 cm
  reference error is negligible at that scale.

![Code solutions](results/figures/fig2_code_solutions.png)

## Limitations and next steps

* GPS only, broadcast orbits, RINEX 2. Next: RINEX 3 and Galileo, precise orbits and clocks (SP3/CLK) for
  PPP, antenna phase-centre models (ANTEX), solid-earth tides.
* A 3.3 km baseline makes the atmosphere cancel. Longer baselines need ionosphere-weighted or
  ionosphere-free ambiguity resolution, and a residual zenith tropospheric delay state.
* The last minutes show more scatter as one satellite sets (5 left) and geometry weakens (see the DOP
  plot): a real-world reminder that geometry limits RTK.

## Reproduce

```bash
pip install -e ".[test]"     # numpy, pandas, matplotlib only
python -m gnsspy             # ~5 s, writes results/
pytest                       # 10 tests
```

## References

IS-GPS-200 · Teunissen (1995) *J. Geodesy* 70 (LAMBDA) · de Jonge & Tiberius (1996) LAMBDA implementation ·
Takasu & Yasuda (2009) RTKLIB · Saastamoinen (1972) · Klobuchar (1987) · Misra & Enge, *Global Positioning System*.
