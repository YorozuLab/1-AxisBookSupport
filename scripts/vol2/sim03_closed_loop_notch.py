#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sim03_closed_loop_notch.py

Closed-loop numerical experiment comparing a load-side PD controller with and
without a notch filter inserted in the actuator command path.

Outputs:
    figures/python/vol2/fig_vol2_closed_loop_notch_position.pdf/png
    figures/python/vol2/fig_vol2_closed_loop_notch_relative.pdf/png
    figures/python/vol2/fig_vol2_closed_loop_notch_input.pdf/png
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

import matplotlib.pyplot as plt
import numpy as np

from common_2dof import (
    TwoDofParams,
    notch_state_derivative,
    notch_state_output,
    output_dir,
    rk4,
)


def reference(t: float) -> float:
    return 0.01 if t >= 0.02 else 0.0


def simulate_without_notch(t: np.ndarray, params: TwoDofParams, kp: float, kd: float):
    def control(state: np.ndarray, time: float) -> float:
        _xm, x, _vm, vx = state
        return kp * (reference(time) - x) - kd * vx

    def f(time: float, state: np.ndarray) -> np.ndarray:
        xm, x, vm, vx = state
        delta = xm - x
        ddelta = vm - vx
        u = control(state, time)
        am = (u - params.Bm * vm - params.c * ddelta - params.k * delta) / params.Mm
        ax = (-params.C * vx + params.c * ddelta + params.k * delta) / params.M
        return np.array([vm, vx, am, ax])

    sol = rk4(f, t, np.zeros(4))
    u = np.array([control(sol[i], t[i]) for i in range(len(t))])
    return sol, u


def simulate_with_notch(t: np.ndarray, params: TwoDofParams, kp: float, kd: float):
    omega0 = params.omega_elastic_undamped
    zeta_z = 0.025
    zeta_p = 0.22

    def controller_raw(state: np.ndarray, time: float) -> float:
        _xm, x, _vm, vx, _q1, _q2 = state
        return kp * (reference(time) - x) - kd * vx

    def f(time: float, state: np.ndarray) -> np.ndarray:
        xm, x, vm, vx, q1, q2 = state
        uf = np.array([q1, q2])
        uc = controller_raw(state, time)
        u = notch_state_output(uf, uc, omega0, zeta_z, zeta_p)

        delta = xm - x
        ddelta = vm - vx
        am = (u - params.Bm * vm - params.c * ddelta - params.k * delta) / params.Mm
        ax = (-params.C * vx + params.c * ddelta + params.k * delta) / params.M
        dq = notch_state_derivative(uf, uc, omega0, zeta_p)
        return np.array([vm, vx, am, ax, dq[0], dq[1]])

    sol = rk4(f, t, np.zeros(6))
    u = np.zeros(len(t))
    for i in range(len(t)):
        uc = controller_raw(sol[i], t[i])
        u[i] = notch_state_output(sol[i, 4:6], uc, omega0, zeta_z, zeta_p)
    return sol, u


def main() -> None:
    params = TwoDofParams()
    dt = 0.0001
    t_end = 0.45
    t = np.arange(0.0, t_end + dt, dt)

    # A deliberately brisk controller: high enough to excite the elastic mode.
    kp = 7.5e4
    kd = 6.0e2

    sol_plain, u_plain = simulate_without_notch(t, params, kp, kd)
    sol_notch, u_notch = simulate_with_notch(t, params, kp, kd)

    r = np.array([reference(tt) for tt in t])
    delta_plain = sol_plain[:, 0] - sol_plain[:, 1]
    delta_notch = sol_notch[:, 0] - sol_notch[:, 1]

    out = output_dir()

    plt.figure(figsize=(5.2, 3.1))
    plt.plot(t, 1.0e3 * r, linestyle="--", label="reference")
    plt.plot(t, 1.0e3 * sol_plain[:, 1], label="without notch")
    plt.plot(t, 1.0e3 * sol_notch[:, 1], label="with notch")
    plt.xlabel("Time t [s]")
    plt.ylabel("Load position x [mm]")
    plt.title("Closed-loop step response")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out / "fig_vol2_closed_loop_notch_position.pdf")
    plt.savefig(out / "fig_vol2_closed_loop_notch_position.png", dpi=300)
    plt.close()

    plt.figure(figsize=(5.2, 3.1))
    plt.plot(t, 1.0e3 * delta_plain, label="without notch")
    plt.plot(t, 1.0e3 * delta_notch, label="with notch")
    plt.xlabel("Time t [s]")
    plt.ylabel(r"Relative deformation $\delta$ [mm]")
    plt.title("Elastic deformation in closed loop")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out / "fig_vol2_closed_loop_notch_relative.pdf")
    plt.savefig(out / "fig_vol2_closed_loop_notch_relative.png", dpi=300)
    plt.close()

    plt.figure(figsize=(5.2, 3.1))
    plt.plot(t, u_plain, label="without notch")
    plt.plot(t, u_notch, label="with notch")
    plt.xlabel("Time t [s]")
    plt.ylabel("Motor-side force command u [N]")
    plt.title("Actuator command")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out / "fig_vol2_closed_loop_notch_input.pdf")
    plt.savefig(out / "fig_vol2_closed_loop_notch_input.png", dpi=300)
    plt.close()

    print(f"kp = {kp:.3e} N/m")
    print(f"kd = {kd:.3e} N s/m")
    print(f"elastic-mode frequency approx. = {params.freq_elastic_undamped:.2f} Hz")
    print(f"Saved figures to: {out}")


if __name__ == "__main__":
    main()
