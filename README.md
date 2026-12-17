# 📐 Parametric Curve Fitting — Nonlinear Optimization & Frame Decomposition

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](./fit_curve.py)
[![NumPy](https://img.shields.io/badge/NumPy-Pandas-013243?style=for-the-badge&logo=numpy&logoColor=white)](./requirements.txt)
[![Matplotlib](https://img.shields.io/badge/Plot-Matplotlib%20%7C%20Desmos-11557C?style=for-the-badge)](#-visual-verification)

Research & Development optimization pipeline recovering the unknown geometric and oscillatory parameters $(\theta, M, X)$ of a coupled parametric spiral-ribbon curve from **1,500 noisy 2D trajectory observations** ([`xy_data.csv`](./xy_data.csv)), verified quantitatively via **set-to-set $L_1$ distance** and visually in **Matplotlib** and **Desmos**.

---

## Mathematical Formulation

Given 2D samples $(x_i, y_i)$ sampled over $t \in (6, 60)$, fit the three unknown global parameters $(\theta, M, X)$ governed by:

$$
\begin{aligned}
x(t) &= t\cos(\theta) - e^{M|t|}\sin(0.3t)\sin(\theta) + X \\
y(t) &= 42 + t\sin(\theta) + e^{M|t|}\sin(0.3t)\cos(\theta)
\end{aligned}
$$

### Constrained Search Bounds

| Parameter | Domain Bounds | Geometric Meaning |
| :---: | :---: | :--- |
| $\theta$ | $0^\circ < \theta < 50^\circ$ | Tilt angle of the centerline above horizontal (converted to radians internally) |
| $M$ | $-0.05 < M < 0.05$ | Exponential envelope rate ($M > 0$ grows wave amplitude; $M < 0$ damps) |
| $X$ | $0 < X < 100$ | Horizontal anchor shift where the centerline passes through $(X, 42)$ at $t = 0$ |
| $t$ | $6 < t < 60$ | Along-line curve parameter domain |

### Geometric Intuition

The trajectory decomposes cleanly into an **orthonormal frame anchored at $(X, 42)$**:

1. **Centerline vector** $\mathbf{u} = (\cos\theta, \sin\theta)$ tracks linear travel $t$.
2. **Normal vector** $\mathbf{n} = (-\sin\theta, \cos\theta)$ captures the perpendicular oscillation $d(t) = e^{M|t|}\sin(0.3t)$.

Rotating shifted points $(x_i - X, y_i - 42)$ into $(t_i, d_i)$ isolates $M$ into a 1D objective for fixed $(\theta, X)$.

---

## Optimization Pipeline Architecture

```text
  xy_data.csv (1,500 2D points)
       │
       ▼
  [1] fit_centerline() ──► Ordinary Least Squares y = s*x + c
       │                    Initialize theta0 = arctan(s), X0 = (42 - c) / s
       ▼
  [2] refine_theta_X() ──► Coordinate descent with decaying step sizes
       │   ├─ compute_frame(theta, X) ──► project points onto u(theta), n(theta)
       │   └─ best_M_1d()              ──► 40-step ternary bracket search on (-0.05, 0.05)
       ▼
  [3] sample_curve(n=800) & l1_set_distance()
       │                    Compute nearest-neighbor L1 distance (curve -> data)
       ▼
  Outputs: Console Telemetry + Desmos/LaTeX String + Visualization.png
```

---

## Repository Structure

```text
CurveFitting R&D/
├── fit_curve.py              # Core optimization, Desmos formatter, L1 evaluator, and plotter
├── xy_data.csv               # Input 2D coordinates (1,500 points, columns: x, y)
├── Final-Results.txt         # Saved reference parameter output and Desmos equation
├── Visualization.png         # Matplotlib overlay: fitted curve vs. centerline vs. raw data
├── Visualization-Desmos.png  # Independent Desmos plot verification
├── requirements.txt          # Python dependencies (numpy, pandas, matplotlib)
├── .gitignore                # Excludes .venv, caches, and OS files
└── README.md                 # Full mathematical derivation, usage, and metrics
```

---

## Quick Start

```bash
git clone https://github.com/umashankar1735/Parametric_Curve_Fitting-RnD_Assignment.git
cd Parametric_Curve_Fitting-RnD_Assignment

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 fit_curve.py
```

---

## Verified Benchmark Results

Running `python3 fit_curve.py` on [`xy_data.csv`](./xy_data.csv) recovers:

| Metric / Parameter | Recovered Value |
| :--- | :--- |
| **`theta` (radians)** | `0.523623214` |
| **`theta` (degrees)** | `30.001400°` |
| **`M` (amplitude rate)** | `0.030001685` |
| **`X` (x-anchor at `y=42`)** | `55.001164694` |
| **Refit Perpendicular MSE** | `7.650453719e-07` |

### Set-to-Set $L_1$ Distance (`curve -> nearest data`, 800 curve samples)

| Quantile / Summary | $L_1$ Distance ($\lvert\Delta x\rvert + \lvert\Delta y\rvert$) |
| :--- | :---: |
| **Mean** | `0.026346` |
| **Median** | `0.017434` |
| **p90** | `0.061305` |
| **p99** | `0.131154` |
| **Max** | `0.321481` |

### Ready-to-Paste Desmos Parametric Expression

```latex
\left(t*\cos(0.523623)-e^{0.030002\left|t\right|}\cdot\sin(0.3t)\sin(0.523623)+55.001165,\ 42+t*\sin(0.523623)+e^{0.030002\left|t\right|}\cdot\sin(0.3t)\cos(0.523623)\right)
```

---

## Visual Verification

### Python (`Matplotlib`) Overlay — `Visualization.png`
![Parametric Curve Fit Matplotlib](./Visualization.png)

### Desmos Verification — `Visualization-Desmos.png`
![Parametric Curve Fit Desmos](./Visualization-Desmos.png)

---

## Author

- **Kesireddi Sai Uma Shankar**
- GitHub: [@umashankar1735](https://github.com/umashankar1735)
- Email: `ksaiumashankar@gmail.com`
