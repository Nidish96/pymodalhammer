# pymodalhammer — impact-hammer modal testing with NI-DAQmx
# Copyright (C) 2026  The pymodalhammer authors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed in the hope that it will be
# useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU General Public License (LICENSE) for more details.

"""Roving-hammer test in simulation, then the Modal Fitting tab: all points as one FRF matrix,
stabilization diagram, picked poles, saved modes; the Mode Shapes and Sensor Placement tabs open.
QT_QPA_PLATFORM=offscreen python tests/gui_modal.py [screenshot folder]"""
import os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("PYMODALHAMMER_SETTINGS", "pymodalhammer-test")
import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox
from pymodalhammer import modal
from pymodalhammer.config import DONE_ACTIONS, default_config
from pymodalhammer.gui.main_window import MainWindow
from pymodalhammer.results import find_runs

app = QApplication(sys.argv)
import pyqtgraph as pg                                  # as in __main__.py
pg.setConfigOptions(antialias=True, background="w", foreground="k")
QSettings("pymodalhammer", "pymodalhammer-test").clear()
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
dialogs = []
for n in ("warning", "critical", "information"):
    setattr(QMessageBox, n, staticmethod(lambda *a, **k: dialogs.append(a[1:3]) or print("DIALOG:", a[1:3])
                                         or QMessageBox.Ok))
shots = sys.argv[1] if len(sys.argv) > 1 else ""


def pump(ms):
    t = time.perf_counter() + ms / 1000
    while time.perf_counter() < t:
        app.processEvents()
        time.sleep(0.01)


def shot(widget, name):
    if shots:
        os.makedirs(shots, exist_ok=True)
        widget.grab().save(os.path.join(shots, name))


w = MainWindow()
w.resize(1450, 900)
w.show()
w.act_sim.setChecked(True)
w.act_sim_auto.setChecked(True)
tmp = tempfile.mkdtemp(prefix="hammer_modal_")
cfg = default_config()
cfg.save.folder = tmp
cfg.save.point_node = 1
cfg.acq.n_averages = 3
cfg.acq.settle_s = 0.3
cfg.acq.when_done = DONE_ACTIONS[2]                    # save, then the next point without stopping
w.apply_config(cfg)
w.start_measurement()
t0 = time.perf_counter()
while len(find_runs(tmp)) < 5 and time.perf_counter() - t0 < 180:
    pump(100)
w.stop_engine()
pump(1500)
assert len(find_runs(tmp)) >= 5, w.meas.log.toPlainText()[-2000:]

# ---- Modal Fitting: the folder of the test is offered and opened with all its points
m = w.modal
w.tabs.setCurrentWidget(m)
t0 = time.perf_counter()
while m.data is None and time.perf_counter() - t0 < 30:
    pump(100)
assert m.data is not None, m.info.text()
assert m.run_sel.currentText().startswith("[all "), m.run_sel.currentText()
no, ni, nf = m.data.H["H1"].shape
assert no == 3 and ni == len(find_runs(tmp)), m.data.H["H1"].shape
m.f_lo.setValue(60.0)
m.f_hi.setValue(900.0)
m.max_order.setValue(24)
m.stab.setChecked(True)
t0 = time.perf_counter()
while (m.poles is None or m._busy) and time.perf_counter() - t0 < 120:
    pump(100)
assert m.poles is not None
p = m.poles
fs = 10240.0
fd = fs / np.pi * np.arctan(np.pi * np.array([0.012, 0.034, 0.068]))   # the simulator's modes
for f0 in fd:
    ok = np.flatnonzero(p.status == modal.STABLE)
    i = ok[np.argmin(np.abs(p.f[ok] - f0) - 1e-6 * p.order[ok])]
    m._toggle(("pole", int(i)))
pump(500)
assert len(m.picks) == 3 and m.fit is not None, m.info.text()
np.testing.assert_allclose(sorted(q["f"] for q in m.picks), fd, rtol=0.005)
assert m.fit.total > 0.9, m.fit.total
shot(w, "28_modal_fitting.png")
out = os.path.join(tmp, "modes.json")
m.save_to(out)
assert os.path.isfile(out) and os.path.isfile(os.path.join(tmp, "modes.uff"))

# ---- Mode Shapes and Sensor Placement open (3-D view: needs OpenGL, else the tab still works)
w.tabs.setCurrentWidget(w.shapes)
pump(800)
shot(w, "29_mode_shapes.png")
w.open_placement()
pump(800)
assert w.tabs.currentWidget() is w.placement and w.tabs.tabText(0).startswith("0 ")
shot(w, "30_sensor_placement.png")
assert not dialogs, dialogs
w.close()
print("MODAL GUI OK", len(find_runs(tmp)), "points,", [f"{q['f']:.1f}" for q in m.picks], "Hz")
