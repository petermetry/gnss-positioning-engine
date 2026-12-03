"""Figures for the positioning engine."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import models as m  # noqa: E402
from .rinex import gps_seconds  # noqa: E402

INK, MUTED = "#1f2328", "#6e7781"
COLORS = ["#8c959f", "#bf8700", "#0969da", "#1a7f37", "#8250df", "#cf222e", "#e16f24"]
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False,
})


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def skyplot_dop(obs, nav, sol, path):
    fig = plt.figure(figsize=(11, 4.6))
    ax = fig.add_subplot(1, 2, 1, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    tracks = {}
    for t, rec in zip(obs.epochs, obs.data):
        _, sow = gps_seconds(t)
        for s, v in rec.items():
            eph = nav.select(s, sow)
            if eph is None or "C1" not in v:
                continue
            pos, _, _ = m.geometry(eph, sow, v["C1"][0], obs.approx_xyz)
            az, el = m.az_el(obs.approx_xyz, pos)
            tracks.setdefault(s, []).append((az, 90 - np.degrees(el)))
    for i, (s, tr) in enumerate(sorted(tracks.items())):
        a = np.array(tr)
        ax.plot(a[:, 0], a[:, 1], lw=2, color=COLORS[i % len(COLORS)])
        ax.text(a[-1, 0], a[-1, 1], s, fontsize=7.5)
    ax.set_rlim(0, 90)
    ax.set_yticks([0, 30, 60, 90])
    ax.set_yticklabels(["90°", "60°", "30°", "0°"], fontsize=7)
    ax.set_title("Sky plot, station 0759 (1 h)", loc="left", pad=14)
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(sol.t / 60, sol.hdop, label="HDOP", color="#0969da")
    ax2.plot(sol.t / 60, sol.vdop, label="VDOP", color="#cf222e")
    ax2.step(sol.t / 60, sol.nsat, where="post", color=MUTED, label="satellites used")
    ax2.set_xlabel("Minutes")
    ax2.set_title("Geometry: dilution of precision and satellites", loc="left")
    ax2.legend()
    ax2.grid(alpha=0.25, lw=0.5)
    _save(fig, path)


def error_series(series: dict, path):
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.2), sharex=True)
    for i, (name, (t, e)) in enumerate(series.items()):
        for k, lab in enumerate(("East", "North", "Up")):
            axes[k].plot(t / 60, e[:, k], color=COLORS[(i + 1) % len(COLORS)], lw=1.2, label=name if k == 0 else None)
            axes[k].set_ylabel(f"{lab} error (m)")
    for ax in axes:
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].legend(ncol=2, fontsize=8)
    axes[-1].set_xlabel("Minutes")
    axes[0].set_title("Code-based solutions vs station coordinates", loc="left")
    _save(fig, path)


def rtk_series(t, e_float, e_fix, ratio, path):
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1, 0.7]})
    for k, lab in enumerate(("East", "North", "Up")):
        axes[k].plot(t / 60, e_float[:, k] * 100, color="#8c959f", lw=1.1, label="float")
        axes[k].plot(t / 60, e_fix[:, k] * 100, color="#0969da", lw=1.3, label="fixed (LAMBDA)")
        axes[k].set_ylabel(f"{lab} (cm)")
        axes[k].set_ylim(-10, 10)
        axes[k].grid(alpha=0.25, lw=0.5)
    axes[0].legend(ncol=2)
    axes[3].semilogy(t / 60, ratio, color=INK, lw=1)
    axes[3].axhline(3, color="#cf222e", ls="--", lw=0.8)
    axes[3].set_ylabel("ratio test")
    axes[3].set_xlabel("Minutes")
    axes[0].set_title("Kinematic RTK, epoch-by-epoch position of 0759 relative to the static fixed solution", loc="left")
    _save(fig, path)


def accuracy_ladder(df, path):
    d = df.drop_duplicates("solution", keep="first")
    fig, ax = plt.subplots(figsize=(9, 3.8))
    y = np.arange(len(d))
    ax.barh(y - 0.18, d["rms_h_m"], height=0.36, color="#0969da", label="horizontal RMS")
    ax.barh(y + 0.18, d["rms_v_m"], height=0.36, color="#cf222e", label="vertical RMS")
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(d["solution"])
    ax.invert_yaxis()
    ax.set_xlabel("RMS error (m, log scale)")
    ax.set_title("From metres to millimetres: what each modelling step buys", loc="left")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25, lw=0.5, axis="x")
    _save(fig, path)
