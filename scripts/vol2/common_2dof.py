#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
common_2dof.py

Small utilities shared by the Volume 2 numerical examples.
The scripts are intentionally SciPy-free so that NumPy and Matplotlib are enough.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np


@dataclass(frozen=True)
class TwoDofParams:
    """Linear-coordinate two-degree-of-freedom feed-axis parameters."""

    Mm: float = 4.0       # motor-side equivalent mass [kg]
    M: float = 8.0        # load-side mass [kg]
    Bm: float = 18.0      # motor-side viscous coefficient [N s/m]
    C: float = 35.0       # load-side viscous coefficient [N s/m]
    k: float = 3.0e5      # coupling stiffness [N/m]
    c: float = 120.0      # coupling damping [N s/m]

    @property
    def omega_elastic_undamped(self) -> float:
        """Approximate elastic-mode angular frequency for the undamped 2-mass model."""
        return math.sqrt(self.k * (1.0 / self.Mm + 1.0 / self.M))

    @property
    def freq_elastic_undamped(self) -> float:
        return self.omega_elastic_undamped / (2.0 * math.pi)


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def output_dir() -> Path:
    out = project_root() / "figures" / "python" / "vol2"
    out.mkdir(parents=True, exist_ok=True)
    return out


def rk4(f, t: np.ndarray, x0: np.ndarray) -> np.ndarray:
    """Fixed-step fourth-order Runge--Kutta integration."""
    y = np.zeros((len(t), len(x0)), dtype=float)
    y[0] = x0

    for i in range(len(t) - 1):
        h = t[i + 1] - t[i]
        ti = t[i]
        yi = y[i]

        k1 = f(ti, yi)
        k2 = f(ti + 0.5 * h, yi + 0.5 * h * k1)
        k3 = f(ti + 0.5 * h, yi + 0.5 * h * k2)
        k4 = f(ti + h, yi + h * k3)

        y[i + 1] = yi + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return y


def dynamics_2dof(
    params: TwoDofParams,
    motor_force,
    load_force=None,
):
    """Return f(t, state) for state [xm, x, vm, vx]."""
    if load_force is None:
        load_force = lambda _t, _state: 0.0

    def f(t_now: float, state: np.ndarray) -> np.ndarray:
        xm, x, vm, vx = state
        delta = xm - x
        ddelta = vm - vx
        u = motor_force(t_now, state)
        fext = load_force(t_now, state)

        am = (u - params.Bm * vm - params.c * ddelta - params.k * delta) / params.Mm
        ax = (fext - params.C * vx + params.c * ddelta + params.k * delta) / params.M
        return np.array([vm, vx, am, ax], dtype=float)

    return f


def frequency_response_u_to_x(params: TwoDofParams, omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frequency response from motor-side force input u to xm and x."""
    Mmat = np.array([[params.Mm, 0.0], [0.0, params.M]], dtype=complex)
    Cmat = np.array(
        [[params.Bm + params.c, -params.c], [-params.c, params.C + params.c]],
        dtype=complex,
    )
    Kmat = np.array([[params.k, -params.k], [-params.k, params.k]], dtype=complex)
    b = np.array([1.0, 0.0], dtype=complex)

    xm = np.zeros_like(omega, dtype=complex)
    x = np.zeros_like(omega, dtype=complex)
    for i, w in enumerate(omega):
        s = 1j * w
        z = np.linalg.solve(s * s * Mmat + s * Cmat + Kmat, b)
        xm[i] = z[0]
        x[i] = z[1]
    return xm, x


def notch_response(omega: np.ndarray, omega0: float, zeta_z: float, zeta_p: float) -> np.ndarray:
    s = 1j * omega
    return (s * s + 2.0 * zeta_z * omega0 * s + omega0**2) / (
        s * s + 2.0 * zeta_p * omega0 * s + omega0**2
    )


def notch_state_output(uf: np.ndarray, u_in: float, omega0: float, zeta_z: float, zeta_p: float) -> float:
    """Continuous-time notch-filter output for state-space form with D=1."""
    c2 = 2.0 * (zeta_z - zeta_p) * omega0
    return u_in + c2 * uf[1]


def notch_state_derivative(uf: np.ndarray, u_in: float, omega0: float, zeta_p: float) -> np.ndarray:
    """State derivative of denominator 1/(s^2 + 2 zeta_p omega0 s + omega0^2)."""
    q1, q2 = uf
    return np.array([q2, -omega0**2 * q1 - 2.0 * zeta_p * omega0 * q2 + u_in])


def decibel(x: np.ndarray, floor: float = 1.0e-16) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(x), floor))
