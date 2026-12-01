"""Definición del sistema May-Leonard, análisis cualitativo, integrador y datos."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch
from scipy.integrate import solve_ivp

from src.config import SystemConfig


def may_leonard_rhs(
    t: float,
    x: np.ndarray,
    cfg: SystemConfig = SystemConfig(),
) -> np.ndarray:
    """Campo vectorial f(x, t; p) del modelo May-Leonard de 3 especies."""
    _ = t
    x1, x2, x3 = x[0], x[1], x[2]
    r1, r2, r3 = cfg.r
    a, b = cfg.alpha, cfg.beta
    dx1 = r1 * x1 * (1.0 - x1 - a * x2 - b * x3)
    dx2 = r2 * x2 * (1.0 - b * x1 - x2 - a * x3)
    dx3 = r3 * x3 * (1.0 - a * x1 - b * x2 - x3)
    return np.array([dx1, dx2, dx3], dtype=np.float64)


def may_leonard_rhs_torch(x: torch.Tensor, cfg: SystemConfig) -> torch.Tensor:
    """Versión diferenciable en PyTorch del campo vectorial May-Leonard."""
    x1 = x[:, 0:1]
    x2 = x[:, 1:2]
    x3 = x[:, 2:3]
    r1, r2, r3 = cfg.r
    a, b = cfg.alpha, cfg.beta
    dx1 = r1 * x1 * (1.0 - x1 - a * x2 - b * x3)
    dx2 = r2 * x2 * (1.0 - b * x1 - x2 - a * x3)
    dx3 = r3 * x3 * (1.0 - a * x1 - b * x2 - x3)
    return torch.cat([dx1, dx2, dx3], dim=1)


def compute_jacobian(x: np.ndarray, cfg: SystemConfig = SystemConfig()) -> np.ndarray:
    """Matriz Jacobiana analítica J(x) = df/dx del sistema May-Leonard."""
    x1, x2, x3 = float(x[0]), float(x[1]), float(x[2])
    r1, r2, r3 = cfg.r
    a, b = cfg.alpha, cfg.beta
    return np.array(
        [
            [r1 * (1.0 - 2.0 * x1 - a * x2 - b * x3), -r1 * a * x1, -r1 * b * x1],
            [-r2 * b * x2, r2 * (1.0 - b * x1 - 2.0 * x2 - a * x3), -r2 * a * x2],
            [-r3 * a * x3, -r3 * b * x3, r3 * (1.0 - a * x1 - b * x2 - 2.0 * x3)],
        ],
        dtype=np.float64,
    )


def compute_qualitative_analysis(cfg: SystemConfig = SystemConfig()) -> Dict[str, Any]:
    """Calcula equilibrios, Jacobiano en x*, valores propios y periodo local."""
    a, b = cfg.alpha, cfg.beta
    denom = 1.0 + a + b
    x_star = np.array([1.0 / denom, 1.0 / denom, 1.0 / denom], dtype=np.float64)

    boundary_equilibria = {
        "origin": np.array([0.0, 0.0, 0.0], dtype=np.float64),
        "e1": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "e2": np.array([0.0, 1.0, 0.0], dtype=np.float64),
        "e3": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    }

    jacobian = compute_jacobian(x_star, cfg)
    eigvals_num = np.linalg.eigvals(jacobian)

    # Fórmulas analíticas cuando r1 = r2 = r3 = 1
    real_osc = -(2.0 - (a + b)) / (2.0 * denom)
    imag_osc = np.sqrt(3.0) * (b - a) / (2.0 * denom)
    eigvals_analytic = np.array(
        [-1.0 + 0.0j, real_osc + 1j * imag_osc, real_osc - 1j * imag_osc],
        dtype=np.complex128,
    )
    local_period = float(2.0 * np.pi / abs(imag_osc))
    cycles_half = float((cfg.T / 2.0) / local_period)

    return {
        "x_star": x_star,
        "boundary_equilibria": boundary_equilibria,
        "jacobian_x_star": jacobian,
        "eigenvalues_numeric": eigvals_num,
        "eigenvalues_analytic": eigvals_analytic,
        "local_period": local_period,
        "estimated_cycles_per_half": cycles_half,
        "alpha_plus_beta": float(a + b),
        "is_locally_stable": bool(np.all(np.real(eigvals_num) < 0.0)),
    }


def solve_reference(cfg: SystemConfig = SystemConfig()):
    """Resuelve el sistema May-Leonard con Runge-Kutta adaptativo de alta precisión."""
    sol = solve_ivp(
        fun=lambda t, y: may_leonard_rhs(t, y, cfg),
        t_span=(0.0, cfg.T),
        y0=np.array(cfg.x0, dtype=np.float64),
        method="DOP853",
        rtol=1e-8,
        atol=1e-10,
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(f"Fallo en solve_ivp: {sol.message}")
    return sol


def compute_amplitudes(sol, cfg: SystemConfig = SystemConfig()) -> np.ndarray:
    """Calcula A_k = max(x_k) - min(x_k) sobre n_fine puntos en [0, T]."""
    t_fine = np.linspace(0.0, cfg.T, cfg.n_fine, dtype=np.float64)
    x_fine = sol.sol(t_fine).T
    return np.max(x_fine, axis=0) - np.min(x_fine, axis=0)


def generate_noisy_observations(
    sol,
    A_k: np.ndarray,
    N: int,
    cfg: SystemConfig = SystemConfig(),
) -> Tuple[np.ndarray, np.ndarray]:
    """Genera N observaciones equiespaciadas en [0, T/2] con ruido N(0, (0.02*A_k)^2)."""
    t_obs = np.linspace(0.0, cfg.T / 2.0, N, dtype=np.float64)
    x_clean = sol.sol(t_obs).T
    rng = np.random.default_rng(cfg.seed)
    std = cfg.noise_rel * A_k
    noise = rng.normal(loc=0.0, scale=std, size=x_clean.shape)
    x_obs = x_clean + noise
    return t_obs, x_obs
