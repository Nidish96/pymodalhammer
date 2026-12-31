# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 The pymodalhammer authors
# This file is part of pymodalhammer; see the LICENSE file for the full GPL v3 terms. It comes from the
# companion program pymodalshaker (https://github.com/Nidish96/pymodalshaker).

"""Read and set the values of named widgets, for workspaces."""

from __future__ import annotations

from typing import Any, Dict

from PySide6.QtWidgets import QAbstractButton, QAbstractSlider, QButtonGroup, QComboBox, QLineEdit, QTabWidget


def _get(w) -> Any:
    if isinstance(w, QComboBox):
        return w.currentText()
    if isinstance(w, QAbstractButton):
        return w.isChecked()
    if isinstance(w, QButtonGroup):
        return w.checkedId()
    if isinstance(w, QTabWidget):
        return w.currentIndex()
    return w.text() if isinstance(w, QLineEdit) else w.value()


def _set(w, v: Any) -> None:
    if isinstance(w, QComboBox):
        if w.findText(v) >= 0:
            w.setCurrentText(v)
    elif isinstance(w, QAbstractButton):
        w.setChecked(bool(v))
    elif isinstance(w, QButtonGroup):
        if w.button(v) is not None:
            w.button(v).setChecked(True)
    elif isinstance(w, QTabWidget):
        if 0 <= v < w.count() and w.isTabVisible(v):
            w.setCurrentIndex(v)
    elif isinstance(w, QLineEdit):
        w.setText(v)
    else:
        w.setValue(int(v) if isinstance(w, QAbstractSlider) else v)


def values(widgets: Dict[str, Any]) -> Dict[str, Any]:
    return {k: _get(w) for k, w in widgets.items()}


def restore(widgets: Dict[str, Any], state: Dict[str, Any], quiet: bool = False) -> None:
    """Set the widgets in this order. quiet: without their signals. Values of other versions that do not fit are
    ignored."""
    for k, w in widgets.items():
        if state.get(k) is None:
            continue
        old = w.blockSignals(True) if quiet else False
        try:
            _set(w, state[k])
        except (TypeError, ValueError):
            pass
        if quiet:
            w.blockSignals(old)
