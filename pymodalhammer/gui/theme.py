# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 The pymodalhammer authors
# This file is part of pymodalhammer; see the LICENSE file for the full GPL v3 terms. It comes from the
# companion program pymodalshaker (https://github.com/Nidish96/pymodalshaker).

"""Light and dark theme: the Qt palette, the plot colours, and switching while the app runs.

``apply(app, "dark")`` sets the palette and the pyqtgraph defaults and re-colours every existing
widget and plot in place: labels and style sheets with themed colours, table text, plot
backgrounds, axes, titles, legends, curves, markers, lines and text items. Nothing is rebuilt, so
the data, zoom and selections on screen stay as they are and a switch takes a fraction of a second,
even during a measurement. Colours come from ``colors.py``.
"""

from __future__ import annotations

import math

import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPainterPath, QPalette, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QTableWidget

from .colors import HEX, C, remap, remap_color

THEMES = ("light", "dark")

# Qt palettes for the Fusion style: role -> (active/inactive colour, disabled colour or None).
# The light one is Fusion's own default palette, so light mode looks exactly as before.
_PALETTES = {
    "light": {
        "Window": ("#efefef", None), "WindowText": ("#000000", "#bebebe"),
        "Base": ("#ffffff", "#efefef"), "AlternateBase": ("#f7f7f7", None),
        "ToolTipBase": ("#ffffdc", None), "ToolTipText": ("#000000", None),
        "PlaceholderText": ("#80000000", None), "Text": ("#000000", "#bebebe"),
        "Button": ("#efefef", None), "ButtonText": ("#000000", "#bebebe"),
        "BrightText": ("#ffffff", None), "Light": ("#ffffff", None),
        "Midlight": ("#cacaca", None), "Mid": ("#b8b8b8", None),
        "Dark": ("#9f9f9f", "#bebebe"), "Shadow": ("#767676", "#b1b1b1"),
        "Highlight": ("#308cc6", "#919191"), "HighlightedText": ("#ffffff", None),
        "Link": ("#0000ff", None), "LinkVisited": ("#ff00ff", None), "Accent": ("#308cc6", "#919191"),
    },
    "dark": {
        "Window": ("#2b2d31", None), "WindowText": ("#e3e5e8", "#6f737a"),
        "Base": ("#1e1f22", "#26282c"), "AlternateBase": ("#313338", None),
        "ToolTipBase": ("#3a3d42", None), "ToolTipText": ("#e3e5e8", None),
        "PlaceholderText": ("#80e3e5e8", None), "Text": ("#e3e5e8", "#6f737a"),
        "Button": ("#36383d", "#2e3034"), "ButtonText": ("#e3e5e8", "#6f737a"),
        "BrightText": ("#ffffff", None), "Light": ("#4a4d53", None),
        "Midlight": ("#3d4045", None), "Mid": ("#2a2c30", None),
        "Dark": ("#1b1c1f", None), "Shadow": ("#111214", None),
        "Highlight": ("#3d7cc4", "#4a4d53"), "HighlightedText": ("#ffffff", "#c0c3c8"),
        "Link": ("#6cb6ea", None), "LinkVisited": ("#b98ad6", None), "Accent": ("#3d7cc4", "#4a4d53"),
    },
}


def palette(theme: str) -> QPalette:
    pal = QPalette()
    for name, (col, dis) in _PALETTES[theme].items():
        role = getattr(QPalette, name, None)        # 'Accent' exists from Qt 6.6
        if role is None:
            continue
        pal.setColor(QPalette.Active, role, QColor(col))
        pal.setColor(QPalette.Inactive, role, QColor(col))
        pal.setColor(QPalette.Disabled, role, QColor(dis or col))
    return pal


def current() -> str:
    return "dark" if C.dark else "light"


def system_theme() -> str:
    """The desktop's colour scheme where Qt can tell (Qt ≥ 6.5), else light."""
    hints = QApplication.styleHints()
    scheme = getattr(hints, "colorScheme", None)
    if scheme is not None and scheme() == Qt.ColorScheme.Dark:
        return "dark"
    return "light"


def apply(app: QApplication, theme: str) -> None:
    """Switch to `theme` ('light' or 'dark'). Call once before the main window is built (then
    nothing needs re-colouring) and again to switch while it is shown."""
    theme = theme if theme in THEMES else "light"
    was_dark, old_text = C.dark, app.palette().color(QPalette.Text)
    old_fg = C.plot_fg
    C.dark = theme == "dark"
    hints = app.styleHints()
    if hasattr(hints, "setColorScheme"):                 # Qt ≥ 6.8: native title bars follow
        hints.setColorScheme(Qt.ColorScheme.Dark if C.dark else Qt.ColorScheme.Light)
    # Newer Qt versions do not pass a palette on through widgets with a style sheet: off meanwhile
    sheets = [(w, w.styleSheet()) for w in app.allWidgets() if w.styleSheet()] if was_dark != C.dark else []
    for w, _ in sheets:
        w.setStyleSheet("")
    app.setPalette(palette(theme))                       # after the scheme, so it wins
    if C.dark:           # unticked boxes in table cells would be dark on dark: a lighter box
        box = palette(theme)
        box.setColor(QPalette.Active, QPalette.Base, QColor("#5f636a"))
        box.setColor(QPalette.Inactive, QPalette.Base, QColor("#5f636a"))
        app.setPalette(box, "QCheckBox")
    app.sendPostedEvents()
    for w, sheet in sheets:
        w.setStyleSheet(remap(sheet, C.dark))
    pg.setConfigOptions(background=C.plot_bg, foreground=C.plot_fg)
    if was_dark != C.dark:
        _restyle(app, old_fg, old_text)


def toggle(app: QApplication) -> str:
    new = "light" if C.dark else "dark"
    apply(app, new)
    return new


def icon(theme: str, color: QColor) -> QIcon:
    """A sun (theme='light') or a crescent moon (theme='dark'), drawn in `color`, so it looks the
    same on every platform and font."""
    n = 64
    pm = QPixmap(n, n)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(color)
    c = QPointF(n / 2, n / 2)
    if theme == "light":
        p.drawEllipse(c, 13, 13)
        p.setPen(QPen(color, 5.5, Qt.SolidLine, Qt.RoundCap))
        for k in range(8):
            a = k * math.pi / 4
            d = QPointF(math.cos(a), math.sin(a))
            p.drawLine(c + d * 20, c + d * 28)
    else:
        moon = QPainterPath()
        moon.addEllipse(QRectF(8, 8, 48, 48))
        bite = QPainterPath()
        bite.addEllipse(QRectF(24, 0, 44, 44))
        p.drawPath(moon.subtracted(bite))
    p.end()
    return QIcon(pm)


# ---------------------------------------------------------------------------- re-colouring
def _swap(color: QColor, old_fg: str) -> QColor:
    """Themed colour -> other theme; the old plot foreground -> the new one; else unchanged."""
    name = color.name()
    new = C.plot_fg if name == old_fg else remap_color(name, C.dark)
    if new == name:
        return color
    out = QColor(new)
    out.setAlpha(color.alpha())
    return out


def _swap_pen(pen, old_fg: str):
    if pen is None:
        return None
    pen = pg.mkPen(pen)
    if pen.style() == Qt.NoPen:
        return pen
    pen.setColor(_swap(pen.color(), old_fg))
    return pen


def _swap_brush(brush, old_fg: str):
    if brush is None:
        return None
    brush = pg.mkBrush(brush)
    if brush.style() == Qt.NoBrush:
        return brush
    return QBrush(_swap(brush.color(), old_fg))


def _restyle(app: QApplication, old_fg: str, old_text: QColor) -> None:
    for w in app.allWidgets():
        if isinstance(w, QLabel):
            t = w.text()
            if HEX.search(t):
                new = remap(t, C.dark)
                if new != t:
                    w.setText(new)
        elif isinstance(w, QTableWidget):
            _restyle_table(w, old_text)
        elif isinstance(w, pg.GraphicsView):
            _restyle_plot(w, old_fg)


def _restyle_table(t: QTableWidget, old_text: QColor) -> None:
    text = t.palette().color(QPalette.Text)
    for r in range(t.rowCount()):
        for c in range(t.columnCount()):
            it = t.item(r, c)
            if it is None:
                continue
            fg = it.foreground()
            if fg.style() == Qt.NoBrush:
                continue
            col = fg.color()
            if col.rgb() == old_text.rgb():
                it.setForeground(QBrush(text))
            else:
                new = remap_color(col.name(), C.dark)
                if new != col.name():
                    it.setForeground(QBrush(QColor(new)))


def _restyle_axis(ax: pg.AxisItem, old_fg: str) -> None:
    col = ax.labelStyle.get("color")             # read first: setPen/setTextPen overwrite it
    pen, text_pen = _swap_pen(ax.pen(), old_fg), _swap_pen(ax.textPen(), old_fg)
    if hasattr(ax, "_pen") and hasattr(ax, "_textPen"):
        ax._pen, ax._textPen = pen, text_pen     # one label re-render instead of three
    else:                                        # other pyqtgraph versions: public API
        ax.setPen(pen)
        ax.setTextPen(text_pen)
    if col:
        ax.labelStyle["color"] = _swap(QColor(col), old_fg).name()
    ax._updateLabel()
    ax.picture = None
    ax.update()


def _restyle_plot(view: pg.GraphicsView, old_fg: str) -> None:
    view.setBackground(C.plot_bg)
    scene = view.scene()
    if scene is None:
        return
    for item in scene.items():
        if isinstance(item, pg.AxisItem):
            _restyle_axis(item, old_fg)
        elif isinstance(item, pg.LabelItem):     # plot titles, legend entries
            col = item.opts.get("color")
            new = C.plot_fg if col is None else _swap(pg.mkColor(col), old_fg).name()
            item.setAttr("color", new)
            item.setText(item.text)
        elif isinstance(item, pg.TextItem):
            html = item.textItem.toHtml()
            if HEX.search(html):
                item.setHtml(remap(html, C.dark))
            if getattr(item, "color", None) is not None:      # plain-text items only
                item.setColor(_swap(pg.mkColor(item.color), old_fg))
        elif isinstance(item, pg.PlotDataItem):
            o = item.opts
            if o.get("pen") is not None:
                item.setPen(_swap_pen(o["pen"], old_fg))
            if o.get("symbol") is not None or o.get("symbolBrush") is not None:
                if o.get("symbolPen") is not None:
                    item.setSymbolPen(_swap_pen(o["symbolPen"], old_fg))
                if o.get("symbolBrush") is not None:
                    item.setSymbolBrush(_swap_brush(o["symbolBrush"], old_fg))
        elif isinstance(item, pg.InfiniteLine):
            item.setPen(_swap_pen(item.pen, old_fg))
        elif isinstance(item, pg.BarGraphItem):
            if item.opts.get("brush") is not None:
                item.setOpts(brush=_swap_brush(item.opts["brush"], old_fg))
