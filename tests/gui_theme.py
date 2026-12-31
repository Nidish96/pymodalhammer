# pymodalhammer — impact-hammer modal testing with NI-DAQmx
# Copyright (C) 2026  The pymodalhammer authors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed in the hope that it will be
# useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU General Public License (LICENSE) for more details.

"""Light and dark theme: switch while a simulated measurement runs and check that nothing keeps a
colour of the other theme (labels, style sheets, plots), that the choice is remembered, and that
switching twice restores the light theme.
QT_QPA_PLATFORM=offscreen python tests/gui_theme.py [screenshot folder]"""
import os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("PYMODALHAMMER_SETTINGS", "pymodalhammer-test")
import pyqtgraph as pg
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox
from pymodalhammer.config import default_config
from pymodalhammer.gui import theme
from pymodalhammer.gui.colors import DARK_TO_LIGHT, HEX, LIGHT_TO_DARK, PLOT, C
from pymodalhammer.gui.main_window import MainWindow

app = QApplication(sys.argv)
app.setStyle("Fusion")
pg.setConfigOptions(antialias=True)
settings = QSettings("pymodalhammer", os.environ["PYMODALHAMMER_SETTINGS"])
settings.clear()
settings.setValue("theme", "light")
settings.sync()
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
for n in ("warning", "critical", "information"):
    setattr(QMessageBox, n, staticmethod(lambda *a, **k: print("DIALOG:", a[1:3]) or QMessageBox.Ok))
shots = sys.argv[1] if len(sys.argv) > 1 else ""


def pump(ms):
    t = time.perf_counter() + ms / 1000
    while time.perf_counter() < t:
        app.processEvents()
        time.sleep(0.01)


def wait(cond, timeout, what):
    t = time.perf_counter() + timeout
    while not cond():
        assert time.perf_counter() < t, f"timeout: {what}"
        pump(50)


def leftovers():
    """Everything still drawn in a colour that belongs to the other theme only."""
    old = set(LIGHT_TO_DARK if C.dark else DARK_TO_LIGHT)
    old_bg, old_fg = PLOT["light" if C.dark else "dark"]
    bad = []

    def check(what, *cols):
        bad.extend(f"{what}: {c}" for c in cols if c and c.lower() in old | {old_fg})

    def pen(what, p):
        if p is not None and pg.mkPen(p).style() != Qt.NoPen:
            check(what, pg.mkPen(p).color().name())

    for wdg in app.allWidgets():
        check(f"style of {type(wdg).__name__}", *(c for c in HEX.findall(wdg.styleSheet()) if c.lower() in old))
        if isinstance(wdg, QLabel):
            check(f"label {wdg.text()[:40]!r}", *(c for c in HEX.findall(wdg.text()) if c.lower() in old))
        if isinstance(wdg, pg.GraphicsView):
            if wdg.backgroundBrush().color().name() == old_bg:
                bad.append("plot background")
            for it in wdg.scene().items():
                if isinstance(it, pg.PlotDataItem):
                    pen(f"curve {it.name()}", it.opts["pen"])
                elif isinstance(it, pg.InfiniteLine):
                    pen("line", it.pen)
                elif isinstance(it, pg.AxisItem):
                    pen("axis", it.pen())
                    pen("axis text", it.textPen())
    return bad


w = MainWindow()
w.resize(1450, 900)
w.show()
assert theme.current() == "light" and not w.act_dark.isChecked()
w.act_sim.setChecked(True)
cfg = default_config()
cfg.save.folder = tempfile.mkdtemp(prefix="hammer_theme_")
cfg.acq.n_averages = 8                                 # more hits than fit into the loop below
cfg.acq.settle_s = 0.3
w.apply_config(cfg)
w.start_measurement()
wait(lambda: w.session is not None and len(w.session.hits) >= 2, 60, "two hits")

w.meas.mif_sel.setCurrentText("CMIF")
w.meas.coh_cb.setChecked(True)
# ---- switch while measuring, on every view of the Measurement tab
for tab in range(3):
    w.meas.right_tabs.setCurrentIndex(tab)
    pump(200)
    for want in ("dark", "light"):
        n = len(w.session.hits)
        t = time.perf_counter()
        w.toggle_theme()
        dt = time.perf_counter() - t
        assert theme.current() == want and w.act_dark.isChecked() == (want == "dark")
        assert w.worker is not None and len(w.session.hits) >= n, "the measurement goes on"
        assert not leftovers(), (tab, want, leftovers()[:8])
        assert dt < 3, f"switching took {dt:.1f} s"
    w.toggle_theme()                                   # new hits and curves arrive in the dark theme
    pump(300)
    assert not leftovers(), (tab, leftovers()[:8])
    w.toggle_theme()
assert w.act_dark.isEnabled(), "the View menu works during a measurement"
wait(lambda: w.worker is None, 60, "complete")
assert w.save_current_point()
w.toggle_theme()
assert app.palette().color(QPalette.Window).lightness() < 80
for page in (w.chan, w.acq, w.meas, w.viewer, w.modal, w.shapes):
    w.show_page(page)
    pump(300)
    subs = {w.viewer: w.viewer.tabs, w.acq: w.acq.right}.get(page)
    for k in range(subs.count() if subs else 1):
        if subs:
            subs.setCurrentIndex(k)
        pump(200)
        assert not leftovers(), (page, k, leftovers()[:8])
        if shots:
            os.makedirs(shots, exist_ok=True)
            w.grab().save(os.path.join(shots, f"dark_{type(page).__name__}_{k}.png"))
w.close()

# ---- the choice is remembered
settings.sync()
assert settings.value("theme") == "dark"
w2 = MainWindow()
assert theme.current() == "dark" and w2.act_dark.isChecked() and not leftovers(), leftovers()[:8]
w2.toggle_theme()
assert not leftovers(), leftovers()[:8]
assert app.palette().color(QPalette.Window).lightness() > 200
w2.close()
settings.clear()
print("THEME OK")
os._exit(0)
