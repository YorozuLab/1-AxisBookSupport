#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sampling-period effect on digital PD positioning."""

import numpy as np
import matplotlib.pyplot as plt

from common_vol3 import savefig


def simulate(Ts: float) -> tuple[np.ndarray, np.ndarray]:
    dt = 0.00025
    t = np.arange(0.0, 0.9 + dt, dt)
    M, C = 8.0, 40.0
    Kp, Kd = 5200.0, 190.0
    r = 0.010
    x = np.zeros_like(t)
    v = np.zeros_like(t)
    u_hold = 0.0
    next_sample = 0.0

    for k in range(len(t) - 1):
        if t[k] >= next_sample - 0.5 * dt:
            e = r - x[k]
            u_hold = Kp * e - Kd * v[k]
            next_sample += Ts
        a = (u_hold - C * v[k]) / M
        v[k + 1] = v[k] + dt * a
        x[k + 1] = x[k] + dt * v[k + 1]
    return t, x


def main() -> None:
    plt.figure(figsize=(5.2, 3.1))
    for Ts in [0.001, 0.005, 0.020]:
        t, x = simulate(Ts)
        plt.plot(t, 1000.0 * x, label=f"Ts={1000.0*Ts:.0f} ms")
    plt.axhline(10.0, linestyle="--", label="reference")
    plt.xlabel("Time t [s]")
    plt.ylabel("Position x [mm]")
    plt.title("Sampling-period effect")
    plt.grid(True)
    plt.legend()
    savefig("fig_vol3_sampling_effect")


if __name__ == "__main__":
    main()
