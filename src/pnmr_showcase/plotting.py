from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .models import t1_magnitude_model, t2_envelope_model

BLUE = "#116398"
ORANGE = "#b14b12"
GRAY = "#475462"


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 12.5,
        "axes.titlesize": 14, "axes.titlepad": 9, "axes.labelsize": 13,
        "axes.edgecolor": "#34393f", "axes.linewidth": .7, "axes.axisbelow": True,
        "axes.grid": True, "grid.color": "#dce0e5", "grid.linewidth": .55,
        "grid.linestyle": "--", "xtick.color": "#34393f", "ytick.color": "#34393f",
        "legend.frameon": False, "legend.fontsize": 11.5, "savefig.dpi": 240,
        "svg.hashsalt": "physics",
    })


def save_figure(fig: plt.Figure, path: Path) -> None:
    """Retain PNGs for notebooks and use a vector copy in the README."""
    fig.savefig(path, facecolor="white")
    svg = path.with_suffix(".svg")
    fig.savefig(svg, facecolor="white", metadata={"Date": None})
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")
    plt.close(fig)


def draw_fit(axes, x, y, sigma, params, *, inversion):
    """Show the same measurement weights in the fit and the residual panel."""
    ax, residual = axes
    model = t1_magnitude_model if inversion else t2_envelope_model
    grid = np.linspace(np.min(x), np.max(x), 800)
    ax.plot(grid, model(grid, *params), color=ORANGE, lw=1.8)
    ax.errorbar(x, y, yerr=sigma, fmt="o", color=BLUE, ms=4.6,
                capsize=2, elinewidth=1, markerfacecolor="white", zorder=3)
    ax.set_ylabel("Amplitude (mV)")
    ax.set_title("(a)  Inversion recovery" if inversion else "(b)  Echo decay")
    index = 1 if inversion else 2
    ax.text(.50 if inversion else .60, .89,
            rf"$T_{index} = {params[-1]:.1f}$ ms", transform=ax.transAxes,
            ha="center" if inversion else "left", va="center", color=GRAY)
    residual.axhline(0, color=GRAY, lw=.8)
    scaled = (y - model(x, *params)) / sigma
    residual.plot(x, scaled, "o", ms=3.8, color=BLUE)
    limit = max(4, np.ceil(np.max(np.abs(scaled)) + .25))
    residual.set_ylim(-limit, limit)
    residual.set_yticks([-3, 0, 3])
    residual.set_ylabel(r"$r\,/\,\sigma$")
    residual.set_xlabel(r"Delay $\tau$ (ms)" if inversion else "Echo time (ms)")


def single_fit(x, y, sigma, params, save_path, *, inversion):
    set_style()
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 4.45), sharex=True,
                             gridspec_kw={"height_ratios": [3.2, 1]})
    fig.subplots_adjust(left=.155, right=.97, bottom=.15, top=.88, hspace=.1)
    draw_fit(axes, x, y, sigma, params, inversion=inversion)
    save_figure(fig, Path(save_path))


def plot_t1_fit(
    delays_ms: np.ndarray,
    amplitudes_mV: np.ndarray,
    sigma_mV: np.ndarray,
    fit_params: tuple[float, float, float],
    save_path: str | Path,
) -> None:
    single_fit(delays_ms, amplitudes_mV, sigma_mV, fit_params, save_path, inversion=True)


def plot_t2_fit(
    time_ms: np.ndarray,
    amplitude_mV: np.ndarray,
    sigma_mV: np.ndarray,
    fit_params: tuple[float, float],
    save_path: str | Path,
) -> None:
    single_fit(time_ms, amplitude_mV, sigma_mV, fit_params, save_path, inversion=False)


def plot_waveform_with_peaks(
    time_ms: np.ndarray,
    amplitude_mV: np.ndarray,
    peak_times_ms: np.ndarray,
    peak_amplitudes_mV: np.ndarray,
    save_path: str | Path,
) -> None:
    set_style()
    fig, ax = plt.subplots(figsize=(9.4, 3.25), layout="constrained")
    ax.plot(time_ms, amplitude_mV, color=BLUE, lw=.65)
    ax.scatter(peak_times_ms, peak_amplitudes_mV, color=ORANGE, s=21, zorder=3,
               edgecolors="white", linewidths=.6, label=f"{len(peak_times_ms)} echo maxima")
    ax.set_xlim(min(-2, np.min(peak_times_ms)), np.max(time_ms) + 1)
    ax.margins(y=.09)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Signal above baseline (mV)")
    ax.legend(loc="upper right", handletextpad=.2)
    save_figure(fig, Path(save_path))


def plot_results_dashboard(
    delays_ms: np.ndarray,
    t1_amplitudes_mV: np.ndarray,
    t1_sigma_mV: np.ndarray,
    t1_params: tuple[float, float, float],
    t2_time_ms: np.ndarray,
    t2_amplitudes_mV: np.ndarray,
    t2_sigma_mV: np.ndarray,
    t2_params: tuple[float, float],
    save_path: str | Path,
) -> None:
    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 4.45), sharex="col",
                             gridspec_kw={"height_ratios": [3.2, 1]})
    fig.subplots_adjust(left=.075, right=.98, bottom=.15, top=.88, hspace=.1, wspace=.22)
    draw_fit(axes[:, 0], delays_ms, t1_amplitudes_mV, t1_sigma_mV, t1_params, inversion=True)
    draw_fit(axes[:, 1], t2_time_ms, t2_amplitudes_mV, t2_sigma_mV, t2_params, inversion=False)
    save_figure(fig, Path(save_path))
