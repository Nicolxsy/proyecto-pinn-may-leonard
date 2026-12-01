"""Pruebas unitarias para verificar física, autograd, paridad de pesos y métricas."""

import copy
import numpy as np
import torch

from src.config import SystemConfig, TrainConfig
from src.metrics import compute_epsilon, make_eval_grids
from src.models import MayLeonardMLP, compute_nn_loss, compute_time_derivatives
from src.system import compute_qualitative_analysis, may_leonard_rhs
from src.train import create_template_model


def test_autograd_matches_finite_differences() -> None:
    """Verifica que torch.autograd.grad coincida con diferencias finitas centradas (< 1e-5)."""
    torch.manual_seed(0)
    sys_cfg = SystemConfig()
    model = MayLeonardMLP(T=sys_cfg.T, hidden_dim=32, num_hidden_layers=2).double()
    t_np = np.linspace(1.0, sys_cfg.T - 1.0, 25, dtype=np.float64)
    t_tensor = torch.tensor(t_np, dtype=torch.float64).unsqueeze(1).requires_grad_(True)

    dx_dt_autograd = compute_time_derivatives(model, t_tensor).detach().numpy()

    h = 1e-5
    with torch.no_grad():
        t_plus = torch.tensor(t_np + h, dtype=torch.float64).unsqueeze(1)
        t_minus = torch.tensor(t_np - h, dtype=torch.float64).unsqueeze(1)
        dx_dt_fd = ((model(t_plus) - model(t_minus)) / (2.0 * h)).numpy()

    max_err = float(np.max(np.abs(dx_dt_autograd - dx_dt_fd)))
    assert max_err < 1e-5, f"Error autograd vs FD demasiado alto: {max_err}"


def test_initial_weight_parity() -> None:
    """Verifica identidad bit a bit de pesos iniciales al clonar la plantilla."""
    sys_cfg = SystemConfig()
    train_cfg = TrainConfig()
    device = torch.device("cpu")
    template = create_template_model(sys_cfg, train_cfg, device)
    nn_model = copy.deepcopy(template)
    pinn_model = copy.deepcopy(template)

    for (n1, p1), (n2, p2) in zip(nn_model.named_parameters(), pinn_model.named_parameters()):
        assert n1 == n2
        assert torch.equal(p1, p2), f"Desajuste en parámetro {n1}"


def test_loss_uses_squared_l2_sum_not_mean() -> None:
    """Verifica que L_NN suma sobre los 3 estados (||.||_2^2) y no promedia sobre k."""
    sys_cfg = SystemConfig()
    model = MayLeonardMLP(T=sys_cfg.T, hidden_dim=8, num_hidden_layers=1)

    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

    t_obs = torch.tensor([[1.0], [2.0]], dtype=torch.float32)
    x_obs = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=torch.float32)
    t0 = torch.tensor([[0.0]], dtype=torch.float32)
    x0 = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
    lambda_0 = 2.0

    loss = compute_nn_loss(model, t_obs, x_obs, t0, x0, lambda_0)
    # ||0 - [1,2,3]||_2^2 = 1 + 4 + 9 = 14; ||0 - [1,1,1]||_2^2 = 3 -> 14 + 2*3 = 20
    assert torch.isclose(loss, torch.tensor(20.0), atol=1e-6), f"Loss esperada 20.0, obtenida {loss.item()}"


def test_epsilon_k_exact_formula() -> None:
    """Verifica el cálculo exacto de epsilon_k sobre L=1000 puntos."""
    L = 1000
    x_ref = np.zeros((L, 3), dtype=np.float64)
    offsets = np.array([0.03, 0.06, 0.09], dtype=np.float64)
    x_pred = x_ref + offsets
    A_k = np.array([0.5, 1.0, 1.5], dtype=np.float64)

    eps = compute_epsilon(x_pred, x_ref, A_k)
    expected = offsets / A_k  # [0.06, 0.06, 0.06]
    assert np.allclose(eps, expected, atol=1e-12)


def test_equilibrium_and_jacobian() -> None:
    """Verifica f(x*) == 0 y estabilidad local (Re(lambda) < 0 con par complejo)."""
    sys_cfg = SystemConfig()
    qa = compute_qualitative_analysis(sys_cfg)
    x_star = qa["x_star"]

    rhs_at_eq = may_leonard_rhs(0.0, x_star, sys_cfg)
    assert np.linalg.norm(rhs_at_eq) < 1e-12
    assert qa["is_locally_stable"] is True
    assert np.allclose(
        np.sort_complex(qa["eigenvalues_numeric"]),
        np.sort_complex(qa["eigenvalues_analytic"]),
        atol=1e-10,
    )


def test_evaluation_grids() -> None:
    """Verifica L=1000 puntos y pertenencia estricta a (T/2, T/2 + H]."""
    T = 45.0
    grids = make_eval_grids(T, L=1000)

    assert len(grids["interp"]) == 1000
    assert grids["interp"][0] == 0.0 and grids["interp"][-1] == T / 2.0

    assert len(grids["extrap"]) == 1000
    assert grids["extrap"][0] > T / 2.0
    assert np.isclose(grids["extrap"][-1], T)

    for label, frac in [("T/8", 1.0 / 8.0), ("T/4", 1.0 / 4.0), ("T/2", 1.0 / 2.0)]:
        g = grids["horizons"][label]
        assert len(g) == 1000
        assert g[0] > T / 2.0
        assert np.isclose(g[-1], T / 2.0 + T * frac)
