"""Arquitectura MLP compartida y funciones de pérdida NN y PINN en PyTorch."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.config import SystemConfig
from src.system import may_leonard_rhs_torch


class MayLeonardMLP(nn.Module):
    """MLP 1 -> H -> H -> H -> 3 con normalización interna de tiempo tau = 2t/T - 1."""

    def __init__(
        self,
        T: float,
        hidden_dim: int = 64,
        num_hidden_layers: int = 3,
    ) -> None:
        super().__init__()
        self.T = float(T)

        layers: list[nn.Module] = []
        in_dim = 1
        for _ in range(num_hidden_layers):
            linear = nn.Linear(in_dim, hidden_dim)
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(nn.Tanh())
            in_dim = hidden_dim

        out_layer = nn.Linear(in_dim, 3)
        nn.init.xavier_uniform_(out_layer.weight)
        nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)

        self.net = nn.Sequential(*layers)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Evalúa x_hat(t; theta) normalizando t in [0, T] a tau in [-1, 1]."""
        tau = 2.0 * (t / self.T) - 1.0
        return self.net(tau)


def compute_time_derivatives(model: nn.Module, t_col: torch.Tensor) -> torch.Tensor:
    """Calcula dx_hat/dt en escala física usando diferenciación automática."""
    if not t_col.requires_grad:
        t_col = t_col.detach().requires_grad_(True)
    x_hat = model(t_col)
    derivs = []
    for k in range(3):
        grad_k = torch.autograd.grad(
            outputs=x_hat[:, k].sum(),
            inputs=t_col,
            create_graph=True,
            retain_graph=True,
        )[0]
        derivs.append(grad_k)
    return torch.cat(derivs, dim=1)


def compute_nn_loss(
    model: nn.Module,
    t_obs: torch.Tensor,
    x_obs: torch.Tensor,
    t0: torch.Tensor,
    x0: torch.Tensor,
    lambda_0: float,
) -> torch.Tensor:
    """Pérdida NN: promedio temporal de ||x_hat(t_i) - x_obs_i||_2^2 + lambda_0 ||x_hat(0) - x0||_2^2."""
    pred_obs = model(t_obs)
    data_loss = torch.sum((pred_obs - x_obs) ** 2, dim=-1).mean()
    pred_0 = model(t0)
    ic_loss = torch.sum((pred_0 - x0) ** 2)
    return data_loss + lambda_0 * ic_loss


def compute_pinn_loss(
    model: nn.Module,
    t_obs: torch.Tensor,
    x_obs: torch.Tensor,
    t0: torch.Tensor,
    x0: torch.Tensor,
    t_col: torch.Tensor,
    sys_cfg: SystemConfig,
    lambda_0: float,
    lambda_f: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pérdida PINN = L_NN + (lambda_f / M) * sum_j ||dx_hat/dt(t_j) - f(x_hat(t_j))||_2^2."""
    nn_term = compute_nn_loss(model, t_obs, x_obs, t0, x0, lambda_0)

    t_col_req = t_col.detach().requires_grad_(True)
    x_col = model(t_col_req)
    derivs = []
    for k in range(3):
        grad_k = torch.autograd.grad(
            outputs=x_col[:, k].sum(),
            inputs=t_col_req,
            create_graph=True,
            retain_graph=True,
        )[0]
        derivs.append(grad_k)
    dx_dt = torch.cat(derivs, dim=1)

    rhs = may_leonard_rhs_torch(x_col, sys_cfg)
    residual = dx_dt - rhs
    physics_loss = torch.sum(residual ** 2, dim=-1).mean()
    total_loss = nn_term + lambda_f * physics_loss
    return total_loss, nn_term, physics_loss
