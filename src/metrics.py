"""Cálculo exacto de mallas de evaluación y métrica epsilon_k."""

from __future__ import annotations

from typing import Dict

import numpy as np


def make_eval_grids(T: float, L: int = 1000) -> Dict[str, object]:
    """Construye mallas equiespaciadas de L=1000 puntos para interpolación, extrapolación y horizontes."""
    half_T = T / 2.0
    interp_grid = np.linspace(0.0, half_T, L, dtype=np.float64)
    extrap_grid = np.linspace(half_T, T, L + 1, dtype=np.float64)[1:]
    horizons = {
        "T/8": np.linspace(half_T, half_T + T / 8.0, L + 1, dtype=np.float64)[1:],
        "T/4": np.linspace(half_T, half_T + T / 4.0, L + 1, dtype=np.float64)[1:],
        "T/2": np.linspace(half_T, half_T + T / 2.0, L + 1, dtype=np.float64)[1:],
    }
    return {
        "interp": interp_grid,
        "extrap": extrap_grid,
        "horizons": horizons,
    }


def compute_epsilon(
    x_pred: np.ndarray,
    x_ref: np.ndarray,
    A_k: np.ndarray,
) -> np.ndarray:
    """Calcula epsilon_k = (1 / A_k) * sqrt((1 / L) * sum_l (x_hat_k(t_l) - x_k(t_l))^2)."""
    if x_pred.shape != x_ref.shape:
        raise ValueError(f"Formas incompatibles: {x_pred.shape} vs {x_ref.shape}")
    rmse_per_state = np.sqrt(np.mean((x_pred - x_ref) ** 2, axis=0))
    return rmse_per_state / A_k
