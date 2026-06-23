#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sim01_free_response.py

Free response of a 1-DOF feed axis model.

Model:
    M_eq x_ddot + C_eq x_dot = 0

Initial condition:
    x(0) = x0
    x_dot(0) = v0

Outputs:
    figures/python/vol1/fig_vol1_free_response_position.pdf
    figures/python/vol1/fig_vol1_free_response_velocity.pdf
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

import matplotlib.pyplot as plt
import numpy as np


def project_root() -> Path:
    """Return project root assuming this file is scripts/vol1/*.py."""
    return Path(__file__).resolve().parents[2]


def output_dir() -> Path:
    out = project_root() / "figures" / "python" / "vol1"
    out.mkdir(parents=True, exist_ok=True)
    return out


def rk4(f, t: np.ndarray, x0: np.ndarray) -> np.ndarray:
    """Fixed-step fourth-order Runge-Kutta integrator."""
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
    # Parameters
    M_eq = 8.0       # kg
    C_eq = 40.0      # N s/m

    # Initial condition
    x0 = 0.0         # m
    v0 = 0.05        # m/s

    t_end = 2.0
    dt = 0.001
    t = np.arange(0.0, t_end + dt, dt)

    def dynamics(_t: float, state: np.ndarray) -> np.ndarray:
        x, v = state
        dxdt = v
        dvdt = -(C_eq / M_eq) * v
        return np.array([dxdt, dvdt])

    sol = rk4(dynamics, t, np.array([x0, v0]))
    x = sol[:, 0]
    v = sol[:, 1]

    out = output_dir()

    plt.figure(figsize=(5.2, 3.1))
    plt.plot(t, x)
    plt.xlabel("Time t [s]")
    plt.ylabel("Position x [m]")
    plt.title("Free response: position")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out / "fig_vol1_free_response_position.pdf")
    plt.savefig(out / "fig_vol1_free_response_position.png", dpi=300)
    plt.close()

    plt.figure(figsize=(5.2, 3.1))
    plt.plot(t, v)
    plt.xlabel("Time t [s]")
    plt.ylabel("Velocity dx/dt [m/s]")
    plt.title("Free response: velocity")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out / "fig_vol1_free_response_velocity.pdf")
    plt.savefig(out / "fig_vol1_free_response_velocity.png", dpi=300)
    plt.close()

    print(f"Saved figures to: {out}")


if __name__ == "__main__":
    main()
