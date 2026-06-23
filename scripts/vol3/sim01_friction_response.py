#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Friction influence on positioning response."""

import numpy as np
import matplotlib.pyplot as plt

from common_vol3 import savefig, simulate_mass_pid


def main() -> None:
    t = np.arange(0.0, 0.9 + 0.0005, 0.0005)
    r = 0.010
    x0, _v0, _u0 = simulate_mass_pid(t, r, friction=False)
    x1, _v1, _u1 = simulate_mass_pid(t, r, friction=True)

    plt.figure(figsize=(5.2, 3.1))
    plt.plot(t, 1000.0 * x0, label="without Coulomb friction")
    plt.plot(t, 1000.0 * x1, label="with Coulomb friction")
    plt.axhline(1000.0 * r, linestyle="--", label="reference")
    plt.xlabel("Time t [s]")
    plt.ylabel("Position x [mm]")
    plt.title("Positioning response with friction")
    plt.grid(True)
    plt.legend()
    savefig("fig_vol3_friction_response")


if __name__ == "__main__":
    main()
