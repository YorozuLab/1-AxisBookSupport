#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Common utilities for volume 3 simulation scripts."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

import matplotlib.pyplot as plt
import numpy as np


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def output_dir() -> Path:
    out = project_root() / "figures" / "python" / "vol3"
    out.mkdir(parents=True, exist_ok=True)
    return out


def savefig(name: str) -> None:
    out = output_dir()
    plt.tight_layout()
    plt.savefig(out / f"{name}.pdf")
    plt.savefig(out / f"{name}.png", dpi=300)
    plt.close()


def simulate_mass_pid(
    t: np.ndarray,
    r: float,
    M: float = 8.0,
    C: float = 40.0,
    Kp: float = 5200.0,
    Ki: float = 900.0,
    Kd: float = 190.0,
    u_limit: float | None = None,
    friction: bool = False,
    gravity: float = 0.0,
    feedforward: float = 0.0,
    anti_windup: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Discrete PID around a continuous 1-DOF mass-damper plant.

    Plant convention:
        M x_ddot + C x_dot = u - gravity - friction_force
    """

    dt = float(t[1] - t[0])
    x = np.zeros_like(t)
    v = np.zeros_like(t)
    u = np.zeros_like(t)
    integ = 0.0
    e_prev = r
    Fc = 8.0
    v_eps = 0.002

    for k in range(len(t) - 1):
        e = r - x[k]
        de = (e - e_prev) / dt
        integ_trial = integ + dt * e
        u_cmd = Kp * e + Ki * integ_trial + Kd * de + feedforward
        u_sat = u_cmd
        if u_limit is not None:
            u_sat = float(np.clip(u_cmd, -u_limit, u_limit))
            if anti_windup and Ki > 0.0:
                # Freeze the integral state when the saturation would worsen windup.
                if abs(u_cmd - u_sat) > 1.0e-12 and np.sign(u_cmd - u_sat) == np.sign(e):
                    integ_trial = integ
                    u_cmd = Kp * e + Ki * integ_trial + Kd * de + feedforward
                    u_sat = float(np.clip(u_cmd, -u_limit, u_limit))
        integ = integ_trial
        e_prev = e

        f_fric = Fc * np.tanh(v[k] / v_eps) if friction else 0.0
        a = (u_sat - C * v[k] - gravity - f_fric) / M
        v[k + 1] = v[k] + dt * a
        x[k + 1] = x[k] + dt * v[k + 1]
        u[k] = u_sat
    u[-1] = u[-2]
    return x, v, u
