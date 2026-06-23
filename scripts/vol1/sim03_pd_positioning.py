#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sim03_pd_positioning.py

PD/state-feedback positioning simulation for a 1-DOF feed axis.

Model:
    M_eq x_ddot + C_eq x_dot = u

Controller:
    u = Kp (r - x) - Kd x_dot

Design:
    Kp = M_eq omega_n^2
    Kd = 2 zeta omega_n M_eq - C_eq

Outputs:
    figures/python/vol1/fig_vol1_pd_positioning_response.pdf
    figures/python/vol1/fig_vol1_pd_positioning_input.pdf
    figures/python/vol1/fig_vol1_damping_ratio_comparison.pdf
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

import matplotlib.pyplot as plt
import numpy as np


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def output_dir() -> Path:
    out = project_root() / "figures" / "python" / "vol1"
    out.mkdir(parents=True, exist_ok=True)
    return out


def rk4(f, t: np.ndarray, x0: np.ndarray) -> np.ndarray:
    y = np.zeros((len(t), len(x0)), dtype=float)
    y[0] = x0

    for i in range(len(t) - 1):
        h = t[i + 1] - t[i]
        ti = t[i]
        yi = y[i]

        k1 = f(ti, yi)
        k2 = f(ti + 0.5 * h, yi + 0.5 * h * k1)
        k3 = f(ti + 0.5 * h, yi + 0.5 * h * k2)
        k4 = f(ti + h, yi + h * k3)

        y[i + 1] = yi + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return y


def simulate_pd(
    t: np.ndarray,
    M_eq: float,
    C_eq: float,
    r: float,
    omega_n: float,
    zeta: float,
) -> tuple[np.ndarray, np.ndarray]:
    Kp = M_eq * omega_n**2
    Kd = 2.0 * zeta * omega_n * M_eq - C_eq

    def control(state: np.ndarray) -> float:
        x, v = state
        return Kp * (r - x) - Kd * v

    def dynamics(_t: float, state: np.ndarray) -> np.ndarray:
        x, v = state
        u = control(state)
        dxdt = v
        dvdt = (u - C_eq * v) / M_eq
        return np.array([dxdt, dvdt])

    sol = rk4(dynamics, t, np.array([0.0, 0.0]))
    u = np.array([control(s) for s in sol])
    return sol, u


def main() -> None:
    M_eq = 8.0       # kg
    C_eq = 40.0      # N s/m
    r = 0.01         # m

    omega_n = 35.0   # rad/s
    zeta = 0.8

    t_end = 0.8
    dt = 0.0005
    t = np.arange(0.0, t_end + dt, dt)

    sol, u = simulate_pd(t, M_eq, C_eq, r, omega_n, zeta)
    x = sol[:, 0]

    out = output_dir()

    plt.figure(figsize=(5.2, 3.1))
    plt.plot(t, x, label="x(t)")
    plt.axhline(r, linestyle="--", label="reference")
    plt.xlabel("Time t [s]")
    plt.ylabel("Position x [m]")
    plt.title("PD positioning response")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out / "fig_vol1_pd_positioning_response.pdf")
    plt.savefig(out / "fig_vol1_pd_positioning_response.png", dpi=300)
    plt.close()

    plt.figure(figsize=(5.2, 3.1))
    plt.plot(t, u)
    plt.xlabel("Time t [s]")
    plt.ylabel("Input u [N]")
    plt.title("PD positioning input")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out / "fig_vol1_pd_positioning_input.pdf")
    plt.savefig(out / "fig_vol1_pd_positioning_input.png", dpi=300)
    plt.close()

    plt.figure(figsize=(5.2, 3.1))
    for zeta_i in [0.3, 0.7, 1.0, 1.5]:
        sol_i, _u_i = simulate_pd(t, M_eq, C_eq, r, omega_n, zeta_i)
        plt.plot(t, sol_i[:, 0], label=rf"$\zeta={zeta_i}$")

    plt.axhline(r, linestyle="--", label="reference")
    plt.xlabel("Time t [s]")
    plt.ylabel("Position x [m]")
    plt.title("Effect of damping ratio")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out / "fig_vol1_damping_ratio_comparison.pdf")
    plt.savefig(out / "fig_vol1_damping_ratio_comparison.png", dpi=300)
    plt.close()

    print(f"Saved figures to: {out}")


if __name__ == "__main__":
    main()
