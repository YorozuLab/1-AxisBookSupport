#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sim02_force_step_response.py

Step force response of a 1-DOF feed axis model.

Model:
    M_eq x_ddot + C_eq x_dot = F0

A constant force produces a finite terminal velocity, not a finite
terminal position, because the basic model has no stiffness term.

Outputs:
    figures/python/vol1/fig_vol1_force_step_position.pdf
    figures/python/vol1/fig_vol1_force_step_velocity.pdf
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


def main() -> None:
    M_eq = 8.0       # kg
    C_eq = 40.0      # N s/m
    F0 = 8.0         # N

    t_end = 2.0
    dt = 0.001
    t = np.arange(0.0, t_end + dt, dt)

    def force(_t: float) -> float:
        return F0

    def dynamics(t_now: float, state: np.ndarray) -> np.ndarray:
        x, v = state
        dxdt = v
        dvdt = (force(t_now) - C_eq * v) / M_eq
        return np.array([dxdt, dvdt])

    sol = rk4(dynamics, t, np.array([0.0, 0.0]))
    x = sol[:, 0]
    v = sol[:, 1]
    v_ss = F0 / C_eq

    out = output_dir()

    plt.figure(figsize=(5.2, 3.1))
    plt.plot(t, x)
    plt.xlabel("Time t [s]")
    plt.ylabel("Position x [m]")
    plt.title("Step force response: position")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out / "fig_vol1_force_step_position.pdf")
    plt.savefig(out / "fig_vol1_force_step_position.png", dpi=300)
    plt.close()

    plt.figure(figsize=(5.2, 3.1))
    plt.plot(t, v, label="simulation")
    plt.axhline(v_ss, linestyle="--", label=r"$F_0/C_{\mathrm{eq}}$")
    plt.xlabel("Time t [s]")
    plt.ylabel("Velocity dx/dt [m/s]")
    plt.title("Step force response: velocity")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out / "fig_vol1_force_step_velocity.pdf")
    plt.savefig(out / "fig_vol1_force_step_velocity.png", dpi=300)
    plt.close()

    print(f"Saved figures to: {out}")


if __name__ == "__main__":
    main()
