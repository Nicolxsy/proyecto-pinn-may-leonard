# NN vs. PINN en Sistema de Competencia Cíclica de 3 Especies (May-Leonard)

Proyecto final de **Fundamentos de Ciencias de Sistemas** — comparación rigurosa entre Redes Neuronales Convencionales (**NN**) y Redes Neuronales Informadas por la Física (**PINN-global** y **PINN-local**) en PyTorch para el modelo ecológico no lineal de competencia cíclica de **May-Leonard (1975)**.

- **Autor:** Sergio Nicolas Osorio Guevara (Cód. `20241020073`)
- **Repositorio:** https://github.com/Nicolxsy/proyecto-pinn-may-leonard
- **Video:** `[ENLACE_YOUTUBE]`

## Estructura del Repositorio

```text
proyecto_pinn_sistemas/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── config.py          # Semillas, parámetros May-Leonard, hiperparámetros globales
│   ├── system.py          # ODE May-Leonard, equilibrios, Jacobiano, solve_ivp, ruido y A_k
│   ├── models.py          # MLP compartido (normalización tau) + pérdidas NN/PINN (autograd)
│   ├── metrics.py         # Cálculo exacto de epsilon_k (L=1000) y horizontes H
│   ├── train.py           # Ciclo unificado Adam + L-BFGS, clonación bit a bit y cronómetro
│   ├── experiments.py     # Orquestador de los 5 experimentos y exportación JSON/CSV
│   └── plotting.py        # Generación de figuras vectoriales (PDF y PNG, 300 DPI)
├── tests/
│   └── test_physics.py    # Tests unitarios: autograd vs dif. finitas, paridad de pesos, métrica
├── notebooks/
│   └── demo_video.ipynb   # Notebook limpio y ejecutable para la demostración en video
├── outputs/
│   ├── metrics.json
│   ├── tables/
│   └── figures/
├── report/
│   ├── reporte_pinn.tex
│   └── reporte_pinn.pdf
└── video/
    └── guion_video.md
```

## Instalación y Reproducción

1. Crear el entorno virtual e instalar dependencias (incluyendo PyTorch con CUDA):
   ```powershell
   uv venv --python 3.12 .venv
   uv pip install --python .venv/Scripts/python.exe -r requirements.txt
   ```
2. Ejecutar las pruebas unitarias:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v tests/test_physics.py
   ```
3. Ejecutar los 5 experimentos y generar `outputs/metrics.json`, tablas CSV y figuras:
   ```powershell
   .\.venv\Scripts\python.exe -m src.experiments
   ```
4. Compilar el reporte académico en LaTeX ($\le 3$ páginas):
   ```powershell
   tectonic report/reporte_pinn.tex
   ```
5. Ejecutar el notebook de demostración de extremo a extremo:
   ```powershell
   .\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/demo_video.ipynb
   ```
