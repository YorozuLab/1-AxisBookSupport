#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Vertical-axis gravity compensation example."""

import numpy as np
import matplotlib.pyplot as plt

from common_vol3 import savefig, simulate_mass_pid


def main() -> None:
    t = np.arange(0.0, 1.0 + 0.0005, 0.0005)
    M = 8.0
    g = 9.81
    gravity = M * g
    r = 0.010

    x0, _v0, u0 = simulate_mass_pid(t, r, M=M, gravity=gravity, feedforward=0.0, Ki=1000.0)
    x1, _v1, u1 = simulate_mass_pid(t, r, M=M, gravity=gravity, feedforward=gravity, Ki=1000.0)

    fig, axes = plt.subplots(2, 1, figsize=(5.2, 4.0), sharex=True)
    axes[0].plot(t, 1000.0 * x0, label="without gravity feedforward")
    axes[0].plot(t, 1000.0 * x1, label="with gravity feedforward")
    axes[0].axhline(1000.0 * r, linestyle="--", label="reference")
    axes[0].set_ylabel("Position x [mm]")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(t, u0, label="without gravity feedforward")
    axes[1].plot(t, u1, label="with gravity feedforward")
    axes[1].axhline(gravity, linestyle="--", label="Mg")
    axes[1].set_xlabel("Time t [s]")
    axes[1].set_ylabel("Input u [N]")
    axes[1].grid(True)
    axes[1].legend()
    fig.suptitle("Vertical-axis gravity compensation")
    savefig("fig_vol3_vertical_gravity")


if __name__ == "__main__":
    main()
