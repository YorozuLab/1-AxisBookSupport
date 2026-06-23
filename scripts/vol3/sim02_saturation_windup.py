#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Input saturation and anti-windup comparison."""

import numpy as np
import matplotlib.pyplot as plt

from common_vol3 import savefig, simulate_mass_pid


def main() -> None:
    t = np.arange(0.0, 1.2 + 0.0005, 0.0005)
    r = 0.030
    x0, _v0, u0 = simulate_mass_pid(t, r, Ki=1800.0, u_limit=35.0, anti_windup=False)
    x1, _v1, u1 = simulate_mass_pid(t, r, Ki=1800.0, u_limit=35.0, anti_windup=True)

    fig, axes = plt.subplots(2, 1, figsize=(5.2, 4.2), sharex=True)
    axes[0].plot(t, 1000.0 * x0, label="without anti-windup")
    axes[0].plot(t, 1000.0 * x1, label="with anti-windup")
    axes[0].axhline(1000.0 * r, linestyle="--", label="reference")
    axes[0].set_ylabel("Position x [mm]")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(t, u0, label="without anti-windup")
    axes[1].plot(t, u1, label="with anti-windup")
    axes[1].axhline(35.0, linestyle="--")
    axes[1].axhline(-35.0, linestyle="--")
    axes[1].set_xlabel("Time t [s]")
    axes[1].set_ylabel("Input u [N]")
    axes[1].grid(True)
    axes[1].legend()
    fig.suptitle("Saturation and anti-windup")
    savefig("fig_vol3_saturation_windup")


if __name__ == "__main__":
    main()
