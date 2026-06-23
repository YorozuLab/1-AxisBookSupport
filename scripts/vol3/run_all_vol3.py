#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run all volume 3 simulation scripts."""

from __future__ import annotations

import importlib


SCRIPTS = [
    "sim01_friction_response",
    "sim02_saturation_windup",
    "sim03_disturbance_observer",
    "sim04_sampling_effect",
    "sim05_parameter_identification",
    "sim06_vertical_axis_gravity",
]


def main() -> None:
    for name in SCRIPTS:
        print(f"Running {name}...")
        module = importlib.import_module(name)
        module.main()
    print("Done.")


if __name__ == "__main__":
    main()
