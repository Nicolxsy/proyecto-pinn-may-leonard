"""Ciclo unificado de entrenamiento (Adam + L-BFGS) con paridad estricta y cronometraje."""

from __future__ import annotations

import copy
import time
from typing import Dict, List, Literal, Tuple

import numpy as np
import torch

from src.config import SystemConfig, TrainConfig
from src.models import MayLeonardMLP, compute_nn_loss, compute_pinn_loss

TrainMode = Literal["nn", "pinn_global", "pinn_local"]


def set_seed(seed: int) -> None:
    """Fija las semillas de NumPy y PyTorch (CPU y CUDA)."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Autodetecta GPU CUDA si está disponible; de lo contrario usa CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_template_model(
    sys_cfg: SystemConfig,
    train_cfg: TrainConfig,
    device: torch.device,
) -> MayLeonardMLP:
    """Crea la red plantilla con semilla fija para clonar pesos bit a bit."""
    set_seed(train_cfg.seed)
    model = MayLeonardMLP(
        T=sys_cfg.T,
        hidden_dim=train_cfg.hidden_dim,
        num_hidden_layers=train_cfg.num_hidden_layers,
    ).to(device)
    return model


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_model(
    template_model: MayLeonardMLP,
    t_obs_np: np.ndarray,
    x_obs_np: np.ndarray,
    sys_cfg: SystemConfig,
    train_cfg: TrainConfig,
    mode: TrainMode,
    device: torch.device,
) -> Tuple[MayLeonardMLP, float, Dict[str, List[float]]]:
    """Entrena NN, PINN-global o PINN-local garantizando paridad exacta."""
    if mode not in {"nn", "pinn_global", "pinn_local"}:
        raise ValueError(f"Modo no reconocido: {mode}")

    set_seed(train_cfg.seed)
    model = copy.deepcopy(template_model).to(device)
    model.train()

    t_obs = torch.tensor(t_obs_np, dtype=torch.float32, device=device).unsqueeze(1)
    x_obs = torch.tensor(x_obs_np, dtype=torch.float32, device=device)
    t0 = torch.zeros((1, 1), dtype=torch.float32, device=device)
    x0 = torch.tensor(sys_cfg.x0, dtype=torch.float32, device=device)

    if mode == "pinn_global":
        t_col = torch.linspace(0.0, sys_cfg.T, train_cfg.M, dtype=torch.float32, device=device).unsqueeze(1)
    elif mode == "pinn_local":
        t_col = torch.linspace(0.0, sys_cfg.T / 2.0, train_cfg.M, dtype=torch.float32, device=device).unsqueeze(1)
    else:
        t_col = None

    def _eval_loss() -> Tuple[torch.Tensor, float, float]:
        if mode == "nn":
            loss_val = compute_nn_loss(model, t_obs, x_obs, t0, x0, train_cfg.lambda_0)
            return loss_val, float(loss_val.detach().item()), 0.0
        assert t_col is not None
        loss_val, nn_term, phys_term = compute_pinn_loss(
            model=model,
            t_obs=t_obs,
            x_obs=x_obs,
            t0=t0,
            x0=x0,
            t_col=t_col,
            sys_cfg=sys_cfg,
            lambda_0=train_cfg.lambda_0,
            lambda_f=train_cfg.lambda_f,
        )
        return loss_val, float(nn_term.detach().item()), float(phys_term.detach().item())

    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_cfg.epochs)

    history: Dict[str, List[float]] = {"total": [], "nn": [], "physics": []}

    _sync_if_cuda(device)
    t_start = time.perf_counter()

    # Fase 1: Adam
    for epoch in range(train_cfg.epochs):
        optimizer.zero_grad(set_to_none=True)
        loss, nn_val, phys_val = _eval_loss()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % 250 == 0 or epoch == train_cfg.epochs - 1:
            history["total"].append(float(loss.detach().item()))
            history["nn"].append(nn_val)
            history["physics"].append(phys_val)

    # Fase 2: L-BFGS (mismo optimizador y presupuesto en NN, PINN-local y PINN-global)
    if train_cfg.lbfgs_max_iter > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=train_cfg.lbfgs_max_iter,
            history_size=train_cfg.lbfgs_history_size,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad(set_to_none=True)
            loss_val, _, _ = _eval_loss()
            loss_val.backward()
            return loss_val

        lbfgs.step(closure)
        with torch.no_grad():
            pass
        final_loss, final_nn, final_phys = _eval_loss()
        history["total"].append(float(final_loss.detach().item()))
        history["nn"].append(final_nn)
        history["physics"].append(final_phys)

    _sync_if_cuda(device)
    elapsed = time.perf_counter() - t_start
    return model, float(elapsed), history


@torch.no_grad()
def predict_model(
    model: MayLeonardMLP,
    t_eval_np: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Evalúa el modelo entrenado sobre t_eval_np y devuelve arreglo (L, 3)."""
    model.eval()
    t_tensor = torch.tensor(t_eval_np, dtype=torch.float32, device=device).unsqueeze(1)
    preds = model(t_tensor)
    return preds.detach().cpu().numpy().astype(np.float64)
