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


def _configure_style() -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 300,
    })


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

    fig = plt.figure(figsize=(10.5, 3.8))
    ax1 = fig.add_subplot(1, 2, 1)
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    labels = ["$x_1(t)$ (Especie 1)", "$x_2(t)$ (Especie 2)", "$x_3(t)$ (Especie 3)"]

    for k in range(3):
        ax1.plot(t_fine, x_fine[:, k], color=colors[k], lw=1.8, label=labels[k])

    ax1.axhline(x_star[0], color="gray", ls=":", lw=1.2, label=f"$x^* \\approx {x_star[0]:.3f}$")
    ax1.axvline(sys_cfg.T / 2.0, color="black", ls="--", lw=1.1, label=f"$t = T/2 = {sys_cfg.T/2:.1f}$")
    ax1.axvspan(sys_cfg.T / 2.0, sys_cfg.T, color="#f0f0f0", alpha=0.6, zorder=0)
    ax1.set_xlabel("Tiempo adimensional $t$")
    ax1.set_ylabel("Densidad normalizada $x_k(t)$")
    ax1.set_title("Dinámica temporal de referencia (RK45/DOP853)")
    ax1.set_xlim(0.0, sys_cfg.T)
    ax1.set_ylim(0.0, 0.85)
    ax1.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.9)

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.plot(x_fine[:, 0], x_fine[:, 1], x_fine[:, 2], color="#1f77b4", lw=1.6, label="Órbita")
    ax2.scatter([sys_cfg.x0[0]], [sys_cfg.x0[1]], [sys_cfg.x0[2]], color="#2ca02c", s=45, label="$x_0$")
    ax2.scatter([x_star[0]], [x_star[1]], [x_star[2]], color="#d62728", marker="*", s=95, label="$x^*$")
    ax2.set_xlabel("$x_1$ (adim.)")
    ax2.set_ylabel("$x_2$ (adim.)")
    ax2.set_zlabel("$x_3$ (adim.)")
    ax2.set_title("Espacio de fase 3D (foco espiral estable)")
    ax2.view_init(elev=24, azim=40)
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figures_dir / f"fig1_referencia_fase.{ext}", bbox_inches="tight", dpi=300)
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

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), sharex=True, sharey=True)
    for k, ax in enumerate(axes):
        ax.axvspan(T / 2.0, T, color="#f4f4f4", alpha=0.8, zorder=0)
        ax.axvline(T / 2.0, color="black", ls="--", lw=1.0, zorder=2)
        ax.plot(t_plot, x_ref[:, k], color="black", lw=1.8, label="Referencia", zorder=3)
        ax.plot(t_plot, pred_nn[:, k], color="#d62728", ls="-.", lw=1.5, label="NN", zorder=4)
        ax.plot(t_plot, pred_local[:, k], color="#ff7f0e", ls=":", lw=1.7, label="PINN-local", zorder=4)
        ax.plot(t_plot, pred_global[:, k], color="#1f77b4", ls="-", lw=1.5, alpha=0.9, label="PINN-global", zorder=5)
        ax.scatter(t_obs, x_obs[:, k], color="#2ca02c", s=18, zorder=6, label="Datos ($N=20$)")

        ax.set_title(f"Estado $x_{k+1}(t)$")
        ax.set_xlabel("Tiempo adimensional $t$")
        ax.set_xlim(0.0, T)
        ax.set_ylim(-0.15, 0.95)
        if k == 0:
            ax.set_ylabel("Densidad normalizada $x_k$ (adim.)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=5, frameon=True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figures_dir / f"fig2_predicciones_N20.{ext}", bbox_inches="tight", dpi=300)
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
    mode_colors = {"nn": "#d62728", "pinn_local": "#ff7f0e", "pinn_global": "#1f77b4"}

    x = np.arange(len(horizons))
    width = 0.25

    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    for idx, mode in enumerate(modes):
        vals = [exp4[h][mode]["eps_mean"] for h in horizons]
        bars = ax.bar(x + (idx - 1) * width, vals, width, label=mode_labels[mode], color=mode_colors[mode], alpha=0.9)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val * 1.08,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"$H = {h}$" for h in horizons])
    ax.set_xlabel("Horizonte de predicción $(T/2, T/2 + H]$")
    ax.set_ylabel("Error promedio $\\bar{\\epsilon}$ (escala log, adim.)")
    ax.set_title("Degradación por horizonte y dominio de colocación ($N=20$)")
    ax.set_ylim(1e-3, 5.0)
    ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figures_dir / f"fig3_horizontes_colocacion.{ext}", bbox_inches="tight", dpi=300)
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
