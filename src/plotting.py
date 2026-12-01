"""Generación de figuras vectoriales de publicación (PDF y PNG a 300 DPI)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import SystemConfig
from src.system import compute_qualitative_analysis, solve_reference

PALETTE = {
    "ref": "#1F2937",
    "nn": "#8B1E24",
    "local": "#D97706",
    "global": "#1B4965",
    "data": "#2D6A4F",
    "shade": "#F3EFEF",
}


def _configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "axes.edgecolor": "#4B5563",
        "axes.linewidth": 0.75,
        "figure.dpi": 300,
    })


def _clean_2d_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_reference_and_phase(
    sys_cfg: SystemConfig,
    figures_dir: Path,
) -> None:
    """Figura 1: Trayectorias temporales de referencia y espacio de fase 3D."""
    _configure_style()
    sol = solve_reference(sys_cfg)
    qa = compute_qualitative_analysis(sys_cfg)
    x_star = qa["x_star"]

    t_fine = np.linspace(0.0, sys_cfg.T, 1500)
    x_fine = sol.sol(t_fine).T

    fig = plt.figure(figsize=(10.6, 3.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.32, 1.0], wspace=0.28)

    ax1 = fig.add_subplot(gs[0, 0])
    _clean_2d_axes(ax1)
    colors = [PALETTE["global"], PALETTE["nn"], PALETTE["data"]]
    labels = ["$x_1(t)$ (Especie 1)", "$x_2(t)$ (Especie 2)", "$x_3(t)$ (Especie 3)"]

    for k in range(3):
        ax1.plot(t_fine, x_fine[:, k], color=colors[k], lw=1.8, label=labels[k])

    ax1.axhline(x_star[0], color="#6B7280", ls=":", lw=1.2, label=f"$x^* \\approx {x_star[0]:.3f}$")
    ax1.axvline(sys_cfg.T / 2.0, color="#111827", ls="--", lw=1.05, label=f"$t = T/2 = {sys_cfg.T/2:.1f}$")
    ax1.axvspan(sys_cfg.T / 2.0, sys_cfg.T, color=PALETTE["shade"], alpha=0.85, zorder=0)
    ax1.set_xlabel("Tiempo adimensional $t$")
    ax1.set_ylabel("Densidad normalizada $x_k(t)$")
    ax1.set_title("Dinámica temporal de referencia (DOP853)")
    ax1.set_xlim(0.0, sys_cfg.T)
    ax1.set_ylim(0.0, 0.85)
    ax1.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, edgecolor="#E5E7EB")

    ax2 = fig.add_subplot(gs[0, 1], projection="3d")
    ax2.plot(x_fine[:, 0], x_fine[:, 1], x_fine[:, 2], color=PALETTE["global"], lw=1.6, label="Órbita")
    ax2.scatter([sys_cfg.x0[0]], [sys_cfg.x0[1]], [sys_cfg.x0[2]], color=PALETTE["data"], s=42, label="$x_0$")
    ax2.scatter([x_star[0]], [x_star[1]], [x_star[2]], color=PALETTE["nn"], marker="*", s=95, label="$x^*$")
    ax2.set_xlabel("$x_1$ (adim.)", labelpad=4)
    ax2.set_ylabel("$x_2$ (adim.)", labelpad=4)
    ax2.set_zlabel("$x_3$ (adim.)", labelpad=6)
    ax2.set_title("Espacio de fase 3D (foco espiral estable)", pad=8)
    ax2.view_init(elev=23, azim=42)
    for pane in (ax2.xaxis.pane, ax2.yaxis.pane, ax2.zaxis.pane):
        pane.fill = True
        pane.set_facecolor("#FAFAFA")
        pane.set_edgecolor("#E5E7EB")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#E5E7EB")

    fig.subplots_adjust(left=0.06, right=0.96, top=0.88, bottom=0.15)
    for ext in ("pdf", "png"):
        fig.savefig(figures_dir / f"fig1_referencia_fase.{ext}", bbox_inches="tight", pad_inches=0.06, dpi=300)
    plt.close(fig)


def plot_predictions_n20(
    npz_path: Path,
    T: float,
    figures_dir: Path,
) -> None:
    """Figura 2: Predicciones de los 3 estados para N=20 (NN, PINN-local y PINN-global)."""
    _configure_style()
    data = np.load(npz_path)
    t_plot = data["t_plot"]
    x_ref = data["x_ref"]
    t_obs = data["t_obs"]
    x_obs = data["x_obs"]
    pred_nn = data["pred_nn"]
    pred_local = data["pred_pinn_local"]
    pred_global = data["pred_pinn_global"]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.0), sharex=True, sharey=True)
    for k, ax in enumerate(axes):
        _clean_2d_axes(ax)
        ax.axvspan(T / 2.0, T, color=PALETTE["shade"], alpha=0.9, zorder=0)
        ax.axvline(T / 2.0, color="#111827", ls="--", lw=1.0, zorder=2)
        ax.plot(t_plot, x_ref[:, k], color=PALETTE["ref"], lw=1.8, label="Referencia", zorder=3)
        ax.plot(t_plot, pred_nn[:, k], color=PALETTE["nn"], ls="-.", lw=1.55, label="NN", zorder=4)
        ax.plot(t_plot, pred_local[:, k], color=PALETTE["local"], ls=":", lw=1.75, label="PINN-local", zorder=4)
        ax.plot(t_plot, pred_global[:, k], color=PALETTE["global"], ls="-", lw=1.55, alpha=0.95, label="PINN-global", zorder=5)
        ax.scatter(t_obs, x_obs[:, k], color=PALETTE["data"], s=18, zorder=6, label="Datos ($N=20$)")

        ax.set_title(f"Estado $x_{k+1}(t)$")
        ax.set_xlabel("Tiempo adimensional $t$")
        ax.set_xlim(0.0, T)
        ax.set_ylim(-0.15, 0.92)
        if k == 0:
            ax.set_ylabel("Densidad normalizada $x_k$ (adim.)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=5, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figures_dir / f"fig2_predicciones_N20.{ext}", bbox_inches="tight", pad_inches=0.04, dpi=300)
    plt.close(fig)


def plot_horizons_collocation(
    metrics: Dict[str, Any],
    figures_dir: Path,
) -> None:
    """Figura 3: Error promedio por horizonte H in {T/8, T/4, T/2} para NN, PINN-local y PINN-global."""
    _configure_style()
    exp4 = metrics["exp4_horizons_n20"]
    horizons = ["T/8", "T/4", "T/2"]
    modes = ["nn", "pinn_local", "pinn_global"]
    mode_labels = {"nn": "NN", "pinn_local": "PINN-local", "pinn_global": "PINN-global"}
    mode_colors = {"nn": PALETTE["nn"], "pinn_local": PALETTE["local"], "pinn_global": PALETTE["global"]}

    x = np.arange(len(horizons))
    width = 0.25

    fig, ax = plt.subplots(figsize=(4.9, 3.1))
    _clean_2d_axes(ax)
    for idx, mode in enumerate(modes):
        vals = [exp4[h][mode]["eps_mean"] for h in horizons]
        bars = ax.bar(x + (idx - 1) * width, vals, width, label=mode_labels[mode], color=mode_colors[mode], alpha=0.92)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val * 1.12,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
            )

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"$H = {h}$" for h in horizons])
    ax.set_xlabel("Horizonte de predicción $(T/2, T/2 + H]$")
    ax.set_ylabel("Error promedio $\\bar{\\epsilon}$ (escala log, adim.)")
    ax.set_title("Degradación por horizonte y colocación ($N=20$)")
    ax.set_ylim(1e-3, 8.5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#E5E7EB")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figures_dir / f"fig3_horizontes_colocacion.{ext}", bbox_inches="tight", pad_inches=0.04, dpi=300)
    plt.close(fig)


def generate_all_figures(
    metrics: Dict[str, Any],
    npz_path: Path,
    figures_dir: Path,
) -> None:
    """Genera las 3 figuras del reporte en formato PDF y PNG."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sys_cfg = SystemConfig(**metrics["metadata"]["system_config"])
    plot_reference_and_phase(sys_cfg, figures_dir)
    plot_predictions_n20(npz_path, sys_cfg.T, figures_dir)
    plot_horizons_collocation(metrics, figures_dir)
