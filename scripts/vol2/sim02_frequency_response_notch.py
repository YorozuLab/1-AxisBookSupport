#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sim02_frequency_response_notch.py

Frequency-response calculation for the elastic two-degree-of-freedom model and
an example notch filter.

Outputs:
    figures/python/vol2/fig_vol2_frequency_response_plant.pdf/png
    figures/python/vol2/fig_vol2_notch_filter_response.pdf/png
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

import matplotlib.pyplot as plt
import numpy as np

from common_2dof import TwoDofParams, decibel, frequency_response_u_to_x, notch_response, output_dir


def main() -> None:
    params = TwoDofParams()
    f = np.logspace(np.log10(1.0), np.log10(250.0), 900)
    omega = 2.0 * np.pi * f

    _, px = frequency_response_u_to_x(params, omega)
    omega0 = params.omega_elastic_undamped
    zeta_z = 0.025
    zeta_p = 0.22
    notch = notch_response(omega, omega0, zeta_z, zeta_p)

    out = output_dir()

    plt.figure(figsize=(5.2, 3.1))
    plt.semilogx(f, decibel(px), label=r"plant $P_x(j\omega)$")
    plt.axvline(params.freq_elastic_undamped, linestyle="--", label="elastic mode")
    plt.xlabel("Frequency f [Hz]")
    plt.ylabel("Magnitude [dB]")
    plt.title("2-DOF plant frequency response")
    plt.legend()
    plt.grid(True, which="both")
    plt.tight_layout()
    plt.savefig(out / "fig_vol2_frequency_response_plant.pdf")
    plt.savefig(out / "fig_vol2_frequency_response_plant.png", dpi=300)
    plt.close()

    plt.figure(figsize=(5.2, 3.1))
    plt.semilogx(f, decibel(notch), label=r"notch $N(j\omega)$")
    plt.semilogx(f, decibel(notch * px), label=r"filtered $N(j\omega)P_x(j\omega)$")
    plt.axvline(params.freq_elastic_undamped, linestyle="--", label="notch center")
    plt.xlabel("Frequency f [Hz]")
    plt.ylabel("Magnitude [dB]")
    plt.title("Notch filter and filtered plant response")
    plt.legend()
    plt.grid(True, which="both")
    plt.tight_layout()
    plt.savefig(out / "fig_vol2_notch_filter_response.pdf")
    plt.savefig(out / "fig_vol2_notch_filter_response.png", dpi=300)
    plt.close()

    center_gain = zeta_z / zeta_p
    print(f"notch center frequency = {params.freq_elastic_undamped:.2f} Hz")
    print(f"center gain = {center_gain:.4f} ({20*np.log10(center_gain):.2f} dB)")
    print(f"Saved figures to: {out}")


if __name__ == "__main__":
    main()
