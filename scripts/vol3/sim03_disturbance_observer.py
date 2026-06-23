#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Simple disturbance observer demonstration."""

import numpy as np
import matplotlib.pyplot as plt

from common_vol3 import savefig


def run(use_dob: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dt = 0.0005
    t = np.arange(0.0, 0.8 + dt, dt)
    M, C = 8.0, 40.0
    Kp, Kd = 3600.0, 160.0
    x = np.zeros_like(t)
    v = np.zeros_like(t)
    u = np.zeros_like(t)
    d_hat = np.zeros_like(t)
    omega_q = 70.0

    for k in range(len(t) - 1):
        d = 9.0 if t[k] >= 0.25 else 0.0
        u0 = -Kp * x[k] - Kd * v[k]
        u[k] = u0 - d_hat[k] if use_dob else u0
        a = (u[k] + d - C * v[k]) / M
        residual = M * a + C * v[k] - u[k]
        d_hat[k + 1] = d_hat[k] + dt * omega_q * (residual - d_hat[k])
        v[k + 1] = v[k] + dt * a
        x[k + 1] = x[k] + dt * v[k + 1]
    u[-1] = u[-2]
    return t, x, u, d_hat


def main() -> None:
    t, x0, _u0, _dh0 = run(False)
    _t, x1, _u1, dh1 = run(True)

    fig, axes = plt.subplots(2, 1, figsize=(5.2, 4.0), sharex=True)
    axes[0].plot(t, 1000.0 * x0, label="without DOB")
    axes[0].plot(t, 1000.0 * x1, label="with DOB")
    axes[0].axvline(0.25, linestyle="--", label="disturbance step")
    axes[0].set_ylabel("Position x [mm]")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(t, dh1, label="estimated disturbance")
    axes[1].axhline(9.0, linestyle="--", label="true disturbance")
    axes[1].set_xlabel("Time t [s]")
    axes[1].set_ylabel("Force [N]")
    axes[1].grid(True)
    axes[1].legend()
    fig.suptitle("Disturbance observer example")
    savefig("fig_vol3_dob_response")


if __name__ == "__main__":
    main()
