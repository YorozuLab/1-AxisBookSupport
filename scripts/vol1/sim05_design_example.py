#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sim05_design_example.py

End-to-end numerical design example for Volume 1.

The parameters correspond to Appendix D:
    - ball-screw lead and equivalent mass calculation
    - PD gain design from omega_n and zeta
    - optional integral action under a constant disturbance

Outputs:
    figures/python/vol1/fig_vol1_design_example_response.pdf
    figures/python/vol1/fig_vol1_design_example_input.pdf
"""

from pathlib import Path
import math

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


def plant_parameters() -> tuple[float, float, float]:
    lead = 5.0e-3             # m/rev
    alpha = lead / (2.0 * math.pi)

    M = 8.0                   # kg
    J_m = 5.0e-6              # kg m^2
    J_s = 3.0e-6              # kg m^2
    C = 40.0                  # N s/m
    B_m = 1.0e-5              # N m s/rad

    M_eq = M + (J_m + J_s) / alpha**2
    C_eq = C + B_m / alpha**2
    return alpha, M_eq, C_eq


def gains(M_eq: float, C_eq: float) -> tuple[float, float, float]:
    omega_n = 25.0
    zeta = 0.8
    Kp = M_eq * omega_n**2
    Kd = 2.0 * M_eq * zeta * omega_n - C_eq
    Ki = 2.0e4
    return Kp, Kd, Ki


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
        return np.array([v, (u + d - C_eq * v) / M_eq])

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
    # State: [x, velocity, integral_error]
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
    alpha, M_eq, C_eq = plant_parameters()
    Kp, Kd, Ki = gains(M_eq, C_eq)

    r = 0.01
    t_dist = 0.8
    d0 = 5.0
    t_end = 2.0
    dt = 0.0005
    t = np.arange(0.0, t_end + dt, dt)

    sol_pd, u_pd = simulate_pd(t, M_eq, C_eq, r, Kp, Kd, t_dist, d0)
    sol_pid, u_pid = simulate_pid(t, M_eq, C_eq, r, Kp, Ki, Kd, t_dist, d0)

    out = output_dir()

    plt.figure(figsize=(5.2, 3.1))
    plt.plot(t, sol_pd[:, 0], label="PD")
    plt.plot(t, sol_pid[:, 0], label="PID")
    plt.axhline(r, linestyle="--", label="reference")
    plt.axvline(t_dist, linestyle=":", label="disturbance")
    plt.xlabel("Time t [s]")
    plt.ylabel("Position x [m]")
    plt.title("Design example: position response")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out / "fig_vol1_design_example_response.pdf")
    plt.savefig(out / "fig_vol1_design_example_response.png", dpi=300)
    plt.close()

    plt.figure(figsize=(5.2, 3.1))
    plt.plot(t, u_pd, label="PD")
    plt.plot(t, u_pid, label="PID")
    plt.axvline(t_dist, linestyle=":", label="disturbance")
    plt.xlabel("Time t [s]")
    plt.ylabel("Input u [N]")
    plt.title("Design example: input")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out / "fig_vol1_design_example_input.pdf")
    plt.savefig(out / "fig_vol1_design_example_input.png", dpi=300)
    plt.close()

    tau_initial = alpha * Kp * r
    print(f"alpha = {alpha:.6e} m/rad")
    print(f"M_eq = {M_eq:.3f} kg")
    print(f"C_eq = {C_eq:.3f} N s/m")
    print(f"Kp = {Kp:.3f} N/m")
    print(f"Kd = {Kd:.3f} N s/m")
    print(f"Ki = {Ki:.3f} N/(m s)")
    print(f"initial motor torque = {tau_initial:.3f} N m")
    print(f"Saved figures to: {out}")


if __name__ == "__main__":
    main()
