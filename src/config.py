"""Configuración global de parámetros del sistema dinámico y entrenamiento."""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class SystemConfig:
    """Parámetros del sistema de competencia cíclica de 3 especies (May-Leonard)."""

    r: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    alpha: float = 0.20
    beta: float = 1.55
    x0: Tuple[float, float, float] = (0.70, 0.20, 0.10)
    T: float = 40.0
    n_fine: int = 5000
    noise_rel: float = 0.02
    seed: int = 42


@dataclass(frozen=True)
class TrainConfig:
    """Hiperparámetros compartidos para NN, PINN-global y PINN-local."""

    hidden_dim: int = 64
    num_hidden_layers: int = 4
    M: int = 400
    lambda_0: float = 20.0
    lambda_f: float = 20.0
    lr: float = 3e-3
    epochs: int = 1000
    lbfgs_max_iter: int = 1000
    lbfgs_history_size: int = 50
    eval_L: int = 1000
    N_list: Tuple[int, ...] = (5, 10, 20, 50)
    seed: int = 42
