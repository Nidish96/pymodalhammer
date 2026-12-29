# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 The pymodalhammer authors
# This file is part of pymodalhammer; see the LICENSE file for the full GPL v3 terms. It comes from the
# companion program pymodalshaker (https://github.com/Nidish96/pymodalshaker).

"""The app's colours for the light and the dark theme (Qt-free).

Every colour the GUI uses for text, curves and markers has a light and a dark variant here.
Code asks for a colour by name, ``C.red``, ``C.A``, ``C.series[i]``, and gets the variant of the
current theme, so anything created after a theme switch is drawn right. ``theme.py`` switches the
theme and re-colours what already exists, using the light <-> dark tables below.

The dark variants are lighter and slightly less saturated, so they keep about the same contrast
against the dark backgrounds as the light variants have against white.
"""

from __future__ import annotations

import re
from typing import Dict, List

# name: (light, dark). Every light value and every dark value is unique, so a colour can be mapped
# from one theme to the other without knowing where it came from.
PAIRS: Dict[str, tuple] = {
    "blue":    ("#2b7bb9", "#5aa9e6"),    # channel A, H1, first series, sweep up
    "orange":  ("#d35400", "#f0883e"),    # channel B, warnings, simulation mode
    "amber":   ("#e67e22", "#f5a65b"),    # H2, flagged points
    "green":   ("#27ae60", "#4cc38a"),    # Hv, fundamental
    "purple":  ("#8e44ad", "#b98ad6"),    # coherence, trigger, stepped-sine suite
    "red":     ("#c0392b", "#ff7466"),    # errors, limits, overloads
    "teal":    ("#16a085", "#3cc9a8"),    # harmonic suite, Fourier fit
    "gray":    ("#7f8c8d", "#9aa5a6"),    # separators, neutral markers
    "yellow":  ("#f39c12", "#f7b733"),
    "ink":     ("#2c3e50", "#c9d1d9"),    # block labels, dark series
    "pink":    ("#e84393", "#f06aa9"),
    "ok":      ("#1e8449", "#5fd38d"),    # success text, converged, targets
    "link":    ("#2980b9", "#6cb6ea"),    # 'blue = spectrum block' note
    "muted":   ("#95a5a6", "#6f7b7c"),    # band lines, disabled buttons
}

# Plot background / foreground (axes, ticks, axis labels, titles, legend text)
PLOT = {"light": ("#ffffff", "#000000"), "dark": ("#1e1f22", "#c8ccd2")}

# Hit states (processing.py) -> colour names, used for list rows, curves and counts
STATUS = {"accepted": "green", "flagged": "yellow", "rejected": "red", "pending": "link",
          "removed": "gray", "probe": "purple"}

# Solid fills behind white text (buttons, badges): the same in both themes, never re-mapped.
SOLID = {"go": "#1f8a4c", "stop": "#c23a2c", "pq": "#c44f00", "harmonic": "#138d75",
         "stepped": "#7d3c98", "random": "#2471a3",
         "save": "#2471a3", "probe": "#7d3c98"}

LIGHT_TO_DARK = {lt: dk for lt, dk in PAIRS.values()}
DARK_TO_LIGHT = {dk: lt for lt, dk in PAIRS.values()}
HEX = re.compile(r"#[0-9a-fA-F]{6}\b")


class _Colors:
    """``C.<name>`` -> the current theme's variant of that colour."""

    dark = False

    def __getattr__(self, name: str) -> str:
        try:
            return PAIRS[name][self.dark]
        except KeyError:
            raise AttributeError(name) from None

    # roles used across the GUI
    @property
    def A(self) -> str:                       # channel A (left axis)
        return self.blue

    @property
    def B(self) -> str:                       # channel B (right axis)
        return self.orange

    @property
    def est(self) -> Dict[str, str]:          # FRF estimators
        return {"H1": self.blue, "H2": self.amber, "Hv": self.green}

    @property
    def series(self) -> List[str]:            # runs in the comparison, harmonic orders
        return [getattr(self, n) for n in
                ("blue", "orange", "green", "purple", "red", "teal", "gray", "yellow", "ink", "pink")]

    def status(self, status: str) -> str:     # a hit's state
        return getattr(self, STATUS.get(status, "gray"))

    @property
    def plot_bg(self) -> str:
        return PLOT["dark" if self.dark else "light"][0]

    @property
    def plot_fg(self) -> str:
        return PLOT["dark" if self.dark else "light"][1]


C = _Colors()


def solid_button(kind: str, pad: str = "0 18px") -> str:
    """Style sheet of a coloured main button (Start, Stop, Save …)."""
    return (f"QPushButton {{ background:{SOLID[kind]}; color:white; font-weight:bold; border-radius:4px; "
            f"padding:{pad} }} QPushButton:disabled {{ background:{C.muted} }}")


def remap(text: str, to_dark: bool) -> str:
    """Replace every themed colour in `text` (HTML, style sheet) by its variant in the other theme."""
    table = LIGHT_TO_DARK if to_dark else DARK_TO_LIGHT
    return HEX.sub(lambda m: table.get(m.group(0).lower(), m.group(0)), text)


def remap_color(name: str, to_dark: bool) -> str:
    """One '#rrggbb' colour -> its variant in the other theme (unchanged if it is not themed)."""
    return (LIGHT_TO_DARK if to_dark else DARK_TO_LIGHT).get(name.lower(), name)
