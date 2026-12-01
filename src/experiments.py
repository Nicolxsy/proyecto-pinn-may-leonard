"""Orquestador de los 5 experimentos obligatorios y exportación a JSON/CSV."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from src.config import SystemConfig, TrainConfig
from src.metrics import compute_epsilon, make_eval_grids
from src.plotting import generate_all_figures
from src.system import (
    compute_amplitudes,
    compute_qualitative_analysis,
    generate_noisy_observations,
    solve_reference,
)
from src.train import create_template_model, get_device, predict_model, train_model


def _to_serializable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        if np.iscomplexobj(obj):
            return [{"real": float(z.real), "imag": float(z.imag)} for z in obj]
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def run_all_experiments(output_dir: Path | str = "outputs") -> Dict[str, Any]:
    """Ejecuta los 5 experimentos, guarda metrics.json, tablas CSV y genera figuras."""
    out_path = Path(output_dir)
    tables_dir = out_path / "tables"
    figures_dir = out_path / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    sys_cfg = SystemConfig()
    train_cfg = TrainConfig()
    device = get_device()

    qa = compute_qualitative_analysis(sys_cfg)
    sol = solve_reference(sys_cfg)
    A_k = compute_amplitudes(sol, sys_cfg)
    grids = make_eval_grids(sys_cfg.T, train_cfg.eval_L)

    x_ref_interp = sol.sol(grids["interp"]).T
    x_ref_extrap = sol.sol(grids["extrap"]).T
    x_ref_horizons = {
        h_name: sol.sol(h_grid).T for h_name, h_grid in grids["horizons"].items()
    }

    template_model = create_template_model(sys_cfg, train_cfg, device)

    exp2_results: Dict[str, Any] = {}
    exp5_timings: Dict[str, Any] = {"by_N": {}, "n20_models": {}}

    n20_models: Dict[str, Any] = {}
    n20_obs: tuple[np.ndarray, np.ndarray] | None = None

    for N in train_cfg.N_list:
        t_obs, x_obs = generate_noisy_observations(sol, A_k, N, sys_cfg)
        if N == 20:
            n20_obs = (t_obs, x_obs)

        n_entry: Dict[str, Any] = {}
        for mode in ("nn", "pinn_global"):
            model, dt, _ = train_model(
                template_model=template_model,
                t_obs_np=t_obs,
                x_obs_np=x_obs,
                sys_cfg=sys_cfg,
                train_cfg=train_cfg,
                mode=mode,
                device=device,
            )
            eps_int = compute_epsilon(predict_model(model, grids["interp"], device), x_ref_interp, A_k)
            eps_ext = compute_epsilon(predict_model(model, grids["extrap"], device), x_ref_extrap, A_k)

            n_entry[mode] = {
                "eps_interp": eps_int.tolist(),
                "eps_extrap": eps_ext.tolist(),
                "eps_interp_mean": float(np.mean(eps_int)),
                "eps_extrap_mean": float(np.mean(eps_ext)),
                "train_time_sec": dt,
            }
            if N == 20:
                n20_models[mode] = model

        exp2_results[str(N)] = n_entry
        t_nn = n_entry["nn"]["train_time_sec"]
        t_pg = n_entry["pinn_global"]["train_time_sec"]
        exp5_timings["by_N"][str(N)] = {
            "nn_sec": t_nn,
            "pinn_global_sec": t_pg,
            "cost_factor_pinn_vs_nn": float(t_pg / t_nn) if t_nn > 0 else None,
        }

    # Experimento 3: Papel de la colocación (N=20, PINN-local)
    assert n20_obs is not None
    t_obs_20, x_obs_20 = n20_obs
    model_local, dt_local, _ = train_model(
        template_model=template_model,
        t_obs_np=t_obs_20,
        x_obs_np=x_obs_20,
        sys_cfg=sys_cfg,
        train_cfg=train_cfg,
        mode="pinn_local",
        device=device,
    )
    n20_models["pinn_local"] = model_local
    eps_int_local = compute_epsilon(predict_model(model_local, grids["interp"], device), x_ref_interp, A_k)
    eps_ext_local = compute_epsilon(predict_model(model_local, grids["extrap"], device), x_ref_extrap, A_k)

    exp3_results = {
        "nn": exp2_results["20"]["nn"],
        "pinn_local": {
            "eps_interp": eps_int_local.tolist(),
            "eps_extrap": eps_ext_local.tolist(),
            "eps_interp_mean": float(np.mean(eps_int_local)),
            "eps_extrap_mean": float(np.mean(eps_ext_local)),
            "train_time_sec": dt_local,
        },
        "pinn_global": exp2_results["20"]["pinn_global"],
    }

    t_nn_20 = exp3_results["nn"]["train_time_sec"]
    t_pl_20 = exp3_results["pinn_local"]["train_time_sec"]
    t_pg_20 = exp3_results["pinn_global"]["train_time_sec"]
    exp5_timings["n20_models"] = {
        "nn_sec": t_nn_20,
        "pinn_local_sec": t_pl_20,
        "pinn_global_sec": t_pg_20,
        "cost_factor_local_vs_nn": float(t_pl_20 / t_nn_20) if t_nn_20 > 0 else None,
        "cost_factor_global_vs_nn": float(t_pg_20 / t_nn_20) if t_nn_20 > 0 else None,
    }

    # Experimento 4: Horizontes de predicción (N=20, sin reentrenar)
    exp4_results: Dict[str, Any] = {}
    for h_label, h_grid in grids["horizons"].items():
        x_ref_h = x_ref_horizons[h_label]
        exp4_results[h_label] = {}
        for mode in ("nn", "pinn_local", "pinn_global"):
            pred_h = predict_model(n20_models[mode], h_grid, device)
            eps_h = compute_epsilon(pred_h, x_ref_h, A_k)
            exp4_results[h_label][mode] = {
                "eps": eps_h.tolist(),
                "eps_mean": float(np.mean(eps_h)),
            }

    # Guardar predicciones N=20 en malla densa para graficar
    t_plot = np.linspace(0.0, sys_cfg.T, 1000, dtype=np.float64)
    x_plot_ref = sol.sol(t_plot).T
    np.savez(
        out_path / "predictions_n20.npz",
        t_plot=t_plot,
        x_ref=x_plot_ref,
        t_obs=t_obs_20,
        x_obs=x_obs_20,
        pred_nn=predict_model(n20_models["nn"], t_plot, device),
        pred_pinn_local=predict_model(n20_models["pinn_local"], t_plot, device),
        pred_pinn_global=predict_model(n20_models["pinn_global"], t_plot, device),
    )

    metrics: Dict[str, Any] = {
        "metadata": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "torch_version": torch.__version__,
            "system_config": asdict(sys_cfg),
            "train_config": asdict(train_cfg),
            "amplitudes_A_k": A_k.tolist(),
            "qualitative_analysis": _to_serializable(qa),
        },
        "exp1_extrapolation_n20": {
            "nn": exp2_results["20"]["nn"],
            "pinn_global": exp2_results["20"]["pinn_global"],
        },
        "exp2_data_quantity": exp2_results,
        "exp3_collocation_n20": exp3_results,
        "exp4_horizons_n20": exp4_results,
        "exp5_timings": exp5_timings,
    }

    with (out_path / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # Exportar tablas CSV
    rows_exp2 = []
    for N in train_cfg.N_list:
        for mode in ("nn", "pinn_global"):
            d = exp2_results[str(N)][mode]
            rows_exp2.append([
                N, mode,
                *[f"{v:.6f}" for v in d["eps_interp"]], f"{d['eps_interp_mean']:.6f}",
                *[f"{v:.6f}" for v in d["eps_extrap"]], f"{d['eps_extrap_mean']:.6f}",
                f"{d['train_time_sec']:.4f}",
            ])
    _write_csv(
        tables_dir / "exp2_data_quantity.csv",
        ["N", "model", "eps_int_1", "eps_int_2", "eps_int_3", "eps_int_mean",
         "eps_ext_1", "eps_ext_2", "eps_ext_3", "eps_ext_mean", "train_time_sec"],
        rows_exp2,
    )

    rows_exp3 = []
    for mode in ("nn", "pinn_local", "pinn_global"):
        d = exp3_results[mode]
        rows_exp3.append([
            mode,
            *[f"{v:.6f}" for v in d["eps_interp"]], f"{d['eps_interp_mean']:.6f}",
            *[f"{v:.6f}" for v in d["eps_extrap"]], f"{d['eps_extrap_mean']:.6f}",
            f"{d['train_time_sec']:.4f}",
        ])
    _write_csv(
        tables_dir / "exp3_collocation.csv",
        ["model", "eps_int_1", "eps_int_2", "eps_int_3", "eps_int_mean",
         "eps_ext_1", "eps_ext_2", "eps_ext_3", "eps_ext_mean", "train_time_sec"],
        rows_exp3,
    )

    rows_exp4 = []
    for h_label in ("T/8", "T/4", "T/2"):
        for mode in ("nn", "pinn_local", "pinn_global"):
            d = exp4_results[h_label][mode]
            rows_exp4.append([
                h_label, mode,
                *[f"{v:.6f}" for v in d["eps"]], f"{d['eps_mean']:.6f}",
            ])
    _write_csv(
        tables_dir / "exp4_horizons.csv",
        ["horizon", "model", "eps_1", "eps_2", "eps_3", "eps_mean"],
        rows_exp4,
    )

    rows_exp5 = []
    for N in train_cfg.N_list:
        t_info = exp5_timings["by_N"][str(N)]
        rows_exp5.append([
            N,
            f"{t_info['nn_sec']:.4f}",
            f"{t_info['pinn_global_sec']:.4f}",
            f"{t_info['cost_factor_pinn_vs_nn']:.4f}",
        ])
    _write_csv(
        tables_dir / "exp5_timings.csv",
        ["N", "nn_sec", "pinn_global_sec", "cost_factor"],
        rows_exp5,
    )

    generate_all_figures(metrics=metrics, npz_path=out_path / "predictions_n20.npz", figures_dir=figures_dir)
    return metrics


if __name__ == "__main__":
    results = run_all_experiments()
    print("Experimentos completados. Dispositivo:", results["metadata"]["device"], results["metadata"]["gpu_name"])
    print("N=20 PINN-global eps_ext:", [round(x, 5) for x in results["exp1_extrapolation_n20"]["pinn_global"]["eps_extrap"]])
    print("N=20 NN eps_ext:         ", [round(x, 5) for x in results["exp1_extrapolation_n20"]["nn"]["eps_extrap"]])
