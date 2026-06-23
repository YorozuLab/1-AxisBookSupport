#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Least-squares parameter identification example."""

import numpy as np
import matplotlib.pyplot as plt

from common_vol3 import savefig


def main() -> None:
    rng = np.random.default_rng(3)
    t = np.linspace(0.0, 4.0, 1200)
    v = 0.06 * np.sin(2.0 * np.pi * 0.7 * t) + 0.025 * np.sin(2.0 * np.pi * 1.6 * t)
    a = np.gradient(v, t)

    M_true, C_true, Fc_true = 8.0, 42.0, 6.5
    u_clean = M_true * a + C_true * v + Fc_true * np.tanh(v / 0.004)
    u_meas = u_clean + rng.normal(0.0, 1.2, size=t.shape)

    Phi = np.column_stack([a, v, np.tanh(v / 0.004)])
    theta, *_ = np.linalg.lstsq(Phi, u_meas, rcond=None)
    u_fit = Phi @ theta

    plt.figure(figsize=(5.2, 3.2))
    plt.plot(t, u_meas, label="measured input", linewidth=0.8)
    plt.plot(t, u_fit, label="least-squares fit", linewidth=1.2)
    plt.xlabel("Time t [s]")
    plt.ylabel("Input force u [N]")
    plt.title(f"Estimated: M={theta[0]:.2f}, C={theta[1]:.1f}, Fc={theta[2]:.1f}")
    plt.grid(True)
    plt.legend()
    savefig("fig_vol3_identification_fit")


if __name__ == "__main__":
    main()
