#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sim04_pid_disturbance.py

PD/PID comparison under a constant input disturbance.

Model:
    M_eq x_ddot + C_eq x_dot = u + d

Controllers:
    PD:
        u = Kp (r - x) - Kd x_dot
    PID:
        u = Kp (r - x) + Ki integral(e) - Kd x_dot

The disturbance is applied after t_dist.

Outputs:
    figures/python/vol1/fig_vol1_pid_disturbance_position.pdf
    figures/python/vol1/fig_vol1_pid_disturbance_input.pdf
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


def disturbance(t: float, t_dist: float, d0: float) -> float:
    return d0 if t >= t_dist else 0.0


def simulate_pd(
    t: np.ndarray,
    M_eq: float,
    C_eq: float,
    r: float,
    Kp: float,
    Kd: float,
    t_dist: float,
    d0: float,
) -> tuple[np.ndarray, np.ndarray]:
    def control(state: np.ndarray) -> float:
        x, v = state
        return Kp * (r - x) - Kd * v

    def dynamics(t_now: float, state: np.ndarray) -> np.ndarray:
        x, v = state
        u = control(state)
        d = disturbance(t_now, t_dist, d0)
        dxdt = v
        dvdt = (u + d - C_eq * v) / M_eq
        return np.array([dxdt, dvdt])

    sol = rk4(dynamics, t, np.array([0.0, 0.0]))
    u = np.array([control(s) for s in sol])
    return sol, u


def simulate_pid(
    t: np.ndarray,
    M_eq: float,
    C_eq: float,
    r: float,
    Kp: float,
    Ki: float,
    Kd: float,
    t_dist: float,
    d0: float,
) -> tuple[np.ndarray, np.ndarray]:
    # State: [x, v, integral_error]
    def control(state: np.ndarray) -> float:
        x, v, z = state
        e = r - x
        return Kp * e + Ki * z - Kd * v

    def dynamics(t_now: float, state: np.ndarray) -> np.ndarray:
        x, v, z = state
        e = r - x
        u = control(state)
        d = disturbance(t_now, t_dist, d0)
        dxdt = v
        dvdt = (u + d - C_eq * v) / M_eq
        dzdt = e
        return np.array([dxdt, dvdt, dzdt])

    sol = rk4(dynamics, t, np.array([0.0, 0.0, 0.0]))
    u = np.array([control(s) for s in sol])
    return sol, u


def main() -> None:
    M_eq = 8.0       # kg
    C_eq = 40.0      # N s/m
    r = 0.01         # m

    omega_n = 35.0
    zeta = 0.8
    Kp = M_eq * omega_n**2
    Kd = 2.0 * zeta * omega_n * M_eq - C_eq
    Ki = 8000.0

    t_dist = 0.7
    d0 = 8.0         # N

    t_end = 1.8
    dt = 0.0005
    t = np.arange(0.0, t_end + dt, dt)

    sol_pd, u_pd = simulate_pd(t, M_eq, C_eq, r, Kp, Kd, t_dist, d0)
    sol_pid, u_pid = simulate_pid(t, M_eq, C_eq, r, Kp, Ki, Kd, t_dist, d0)

    x_pd = sol_pd[:, 0]
    x_pid = sol_pid[:, 0]

    out = output_dir()

    plt.figure(figsize=(5.2, 3.1))
    plt.plot(t, x_pd, label="PD")
    plt.plot(t, x_pid, label="PID")
    plt.axhline(r, linestyle="--", label="reference")
    plt.axvline(t_dist, linestyle=":", label="disturbance")
    plt.xlabel("Time t [s]")
    plt.ylabel("Position x [m]")
    plt.title("Disturbance response")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out / "fig_vol1_pid_disturbance_position.pdf")
    plt.savefig(out / "fig_vol1_pid_disturbance_position.png", dpi=300)
    plt.close()

    plt.figure(figsize=(5.2, 3.1))
    plt.plot(t, u_pd, label="PD")
    plt.plot(t, u_pid, label="PID")
    plt.axvline(t_dist, linestyle=":", label="disturbance")
    plt.xlabel("Time t [s]")
    plt.ylabel("Input u [N]")
    plt.title("Control input under disturbance")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out / "fig_vol1_pid_disturbance_input.pdf")
    plt.savefig(out / "fig_vol1_pid_disturbance_input.png", dpi=300)
    plt.close()

    print(f"Saved figures to: {out}")


if __name__ == "__main__":
    main()
