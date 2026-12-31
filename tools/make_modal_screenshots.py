# pymodalhammer — impact-hammer modal testing with NI-DAQmx
# Copyright (C) 2026  The pymodalhammer authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Screenshots of the Modal Fitting, Mode Shapes and Sensor Placement tabs for the manual.

    xvfb-run -a -s "-screen 0 1600x1000x24" python tools/make_modal_screenshots.py docs/screenshots

A simulated roving-hammer test (hammer at nodes 1…6, accelerometers at nodes 1, 5 and 9) is fitted;
the Mode Shapes and Sensor Placement tabs get a small plate model built here (bending modes that
match the simulator, plus torsion modes). The 3-D views need OpenGL: under Linux run it with a
virtual display (xvfb-run), not with QT_QPA_PLATFORM=offscreen."""

import os
import sys
import tempfile
import time

os.environ["PYMODALHAMMER_SETTINGS"] = "pymodalhammer-screenshots"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                          # noqa: E402
import pyqtgraph as pg                                                      # noqa: E402
from PySide6.QtCore import QSettings                                        # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox                     # noqa: E402

from pymodalhammer import fe, modal, placement                                         # noqa: E402
from pymodalhammer.config import DONE_ACTIONS, default_config              # noqa: E402
from pymodalhammer.gui.main_window import MainWindow                        # noqa: E402
from pymodalhammer.results import find_runs                                 # noqa: E402

OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "docs/screenshots")
os.makedirs(OUT, exist_ok=True)
app = QApplication(sys.argv)
app.setStyle("Fusion")
pg.setConfigOptions(antialias=True)
QSettings("pymodalhammer", "pymodalhammer-screenshots").clear()
QSettings("pymodalhammer", "pymodalhammer-screenshots").setValue("theme", "dark" if "dark" in sys.argv[2:] else "light")
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
for _n in ("warning", "critical", "information"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: print("DIALOG:", a[1:3]) or QMessageBox.Ok))


def pump(ms):
    t = time.perf_counter() + ms / 1000
    while time.perf_counter() < t:
        app.processEvents()
        time.sleep(0.01)


def wait(cond, timeout, what):
    t = time.perf_counter() + timeout
    while not cond():
        if time.perf_counter() > t:
            raise SystemExit(f"timeout: {what}")
        pump(100)


def shot(widget, name):
    pump(800)
    widget.grab().save(os.path.join(OUT, name))
    print("  saved", name)


def plate(nx=21, ny=5):
    """A 10 × 2 plate in the x-y plane (FE nodes 1…nx·ny); test node n sits at x = n on the centre line."""
    x, y = np.meshgrid(np.linspace(0, 10, nx), np.linspace(-1, 1, ny), indexing="ij")
    pts = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    k = lambda i, j: i * ny + j
    tris = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            tris += [(k(i, j), k(i + 1, j), k(i + 1, j + 1)), (k(i, j), k(i + 1, j + 1), k(i, j + 1))]
    tris = np.array(tris)
    edges = np.array([(k(i, j), k(i + 1, j)) for i in range(nx - 1) for j in range(ny)]
                     + [(k(i, j), k(i, j + 1)) for i in range(nx) for j in range(ny - 1)])
    bend = lambda r: np.sin((r + 1) * np.pi * (x.ravel() + 0.5) / 10.5)
    shapes = [(0.0, np.ones(x.size)), (122.8, bend(0)), (260.0, bend(0) * y.ravel()), (346.9, bend(1)),
              (560.0, bend(1) * y.ravel()), (686.0, bend(2)), (900.0, bend(3))]
    phi = np.zeros((len(shapes), x.size, 3))
    for m, (_, s) in enumerate(shapes):
        phi[m, :, 2] = s / np.max(np.abs(s))
    model = fe.FEModel("demo_plate.rmed", "demo plate", pts, np.arange(1, x.size + 1), fe.Surface(tris, edges),
                       np.zeros((0, 2), int), np.ones(x.size, bool), False, {}, shells=tris,
                       freqs=np.array([f for f, _ in shapes]), phi=phi, fieldname="DEPL")
    centre = {n: k(2 * n, ny // 2) for n in range(10)}         # test node -> FE position
    return model, centre


w = MainWindow()
w.resize(1450, 900)
w.show()
w.act_sim.setChecked(True)
tmp = tempfile.mkdtemp(prefix="hammer_modal_shots_")
cfg = default_config()
cfg.save.folder = tmp
cfg.save.point_node = 1
cfg.acq.n_averages = 3
cfg.acq.settle_s = 0.3
cfg.acq.when_done = DONE_ACTIONS[2]
w.apply_config(cfg)
print("roving-hammer test (6 points)…")
w.start_measurement()
wait(lambda: len(find_runs(tmp)) >= 6, 240, "6 points")
w.stop_engine()
pump(1500)

print("modal fitting…")
m = w.modal
w.tabs.setCurrentWidget(m)
wait(lambda: m.data is not None, 30, "FRFs")
m.f_lo.setValue(60.0)
m.f_hi.setValue(900.0)
m.max_order.setValue(24)
m.stab.setChecked(True)
wait(lambda: m.poles is not None and not m._busy, 120, "poles")
p = m.poles
for f0 in (122.8, 346.9, 686.0):
    ok = np.flatnonzero(p.status == modal.STABLE)
    m._toggle(("pole", int(ok[np.argmin(np.abs(p.f[ok] - f0) - 1e-6 * p.order[ok])])))
pump(500)
m.table.selectRow(1)
shot(w, "22_modal_fitting.png")

print("mode shapes…")
s = w.shapes
w.tabs.setCurrentWidget(s)
pump(500)
model, centre = plate()
s._set_model(model)
for sen in s.sensors:
    sen.fe, sen.frame = int(model.ids[centre[sen.node % 10]]), fe.GLOBAL
s._everything(fill=True)
pump(800)
s.e_basis.setText("2, 4, 6")                                # the bending modes: the sensors are on the centre line
s._basis_typed()
pump(500)
s._show(3)                                                     # overlay: test and expanded shape
pump(500)
shot(w, "23_mode_shapes.png")

print("sensor placement…")
w.open_placement()
pl = w.placement
pump(800)
pl._estimate()
wait(lambda: pl._job is None or not getattr(pl, "_busy", False), 60, "estimate")
pump(1500)
shot(w, "24_sensor_placement.png")
pl.b_top.setChecked(True)
shot(w, "28_placement_top.png")
pl.b_top.setChecked(False)
pl.pages.setCurrentIndex(1)
pl.drives = [placement.Drive(centre[1], "-Z")]
pl._changed()
shot(w, "27_placement_inputs.png")
w.close()
print("done:", OUT)
