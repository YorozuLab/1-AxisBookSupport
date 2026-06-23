#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sim01_free_response_2dof.py

Free-response simulation of the elastic two-degree-of-freedom feed-axis model.

Outputs:
    figures/python/vol2/fig_vol2_free_response_positions.pdf/png
    figures/python/vol2/fig_vol2_free_response_relative.pdf/png
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

import matplotlib.pyplot as plt
import numpy as np

from common_2dof import TwoDofParams, dynamics_2dof, output_dir, rk4


def main() -> None:
    params = TwoDofParams()

    dt = 0.0002
    t_end = 0.45
    t = np.arange(0.0, t_end + dt, dt)

    # Initial relative deformation: motor side is displaced by 0.20 mm.
    x0 = np.array([0.20e-3, 0.0, 0.0, 0.0])
    f = dynamics_2dof(params, motor_force=lambda _t, _state: 0.0)
    sol = rk4(f, t, x0)

    xm = sol[:, 0]
    x = sol[:, 1]
    delta = xm - x

    out = output_dir()

    plt.figure(figsize=(5.2, 3.1))
    plt.plot(t, 1.0e3 * xm, label="motor side $x_m$")
    plt.plot(t, 1.0e3 * x, label="load side $x$")
    plt.xlabel("Time t [s]")
    plt.ylabel("Position [mm]")
    plt.title("2-DOF free response: positions")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out / "fig_vol2_free_response_positions.pdf")
    plt.savefig(out / "fig_vol2_free_response_positions.png", dpi=300)
    plt.close()

    plt.figure(figsize=(5.2, 3.1))
    plt.plot(t, 1.0e3 * delta)
    plt.xlabel("Time t [s]")
    plt.ylabel(r"Relative deformation $\delta=x_m-x$ [mm]")
    plt.title("2-DOF free response: elastic deformation")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out / "fig_vol2_free_response_relative.pdf")
    plt.savefig(out / "fig_vol2_free_response_relative.png", dpi=300)
    plt.close()

    print(f"Elastic-mode frequency approx. = {params.freq_elastic_undamped:.2f} Hz")
    print(f"Saved figures to: {out}")


if __name__ == "__main__":
    main()
