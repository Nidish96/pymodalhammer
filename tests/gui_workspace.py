# pymodalhammer — impact-hammer modal testing with NI-DAQmx
# Copyright (C) 2026  The pymodalhammer authors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed in the hope that it will be
# useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU General Public License (LICENSE) for more details.

"""Workspaces, mode indicators and combined coherence in the window: a roving-hammer test with an unsaved
point, picked modes, sensors and a sensor plan is saved, moved to another folder and opened in a new
window. QT_QPA_PLATFORM=offscreen python tests/gui_workspace.py"""
import json, os, shutil, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
os.environ["PYMODALHAMMER_SETTINGS"] = "pymodalhammer-test-ws"
import h5py
import numpy as np
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication, QMessageBox
from pymodalhammer import fe, modal, placement, workspace
from pymodalhammer.config import DONE_ACTIONS, default_config
from pymodalhammer.export import point_folder, save_point
from pymodalhammer.gui.main_window import MainWindow
from pymodalhammer.processing import PENDING, PointSession
from pymodalhammer.results import find_runs
from test_core import run_sim
from test_modal import roving_test

app = QApplication(sys.argv)
import pyqtgraph as pg
pg.setConfigOptions(antialias=True)
QSettings("pymodalhammer", "pymodalhammer-test-ws").clear()
answer, asked, dialogs = [QMessageBox.Yes], [], []
QMessageBox.question = staticmethod(lambda *a, **k: asked.append(a[1:3]) or answer[0])
for n in ("warning", "critical", "information"):
    setattr(QMessageBox, n, staticmethod(lambda *a, **k: dialogs.append(a[1:3]) or QMessageBox.Ok))


def pump(ms):
    t = time.perf_counter() + ms / 1000
    while time.perf_counter() < t:
        app.processEvents()
        time.sleep(0.005)


def wait(cond, timeout, what):
    t = time.perf_counter() + timeout
    while not cond():
        assert time.perf_counter() < t, f"timeout: {what}"
        pump(20)


def write_plate(path, nx=21, ny=5):
    """A small MED file: a plate of quadrilaterals with bending and torsion modes."""
    x, y = np.meshgrid(np.linspace(0, 10, nx), np.linspace(-1, 1, ny), indexing="ij")
    x, y = x.ravel(), y.ravel()
    k = lambda i, j: i * ny + j + 1
    quads = np.array([(k(i, j), k(i + 1, j), k(i + 1, j + 1), k(i, j + 1)) for i in range(nx - 1) for j in range(ny - 1)])
    bend = lambda r: np.sin((r + 1) * np.pi * (x + 0.5) / 10.5)
    modes = [(0.0, np.ones(x.size)), (122.8, bend(0)), (260.0, bend(0) * y), (346.9, bend(1)), (560.0, bend(1) * y),
             (686.0, bend(2))]
    with h5py.File(path, "w") as f:
        g = f.create_group("ENS_MAA/plate")
        g.attrs["ESP"] = 3
        g["step/NOE/COO"] = np.concatenate([x, y, 0 * x])
        g["step/NOE/COO"].attrs["NBR"] = x.size
        g["step/MAI/QU4/NOD"] = quads.T.ravel()
        c = f.create_group("CHA/modes_DEPL")
        c.attrs["NCO"], c.attrs["NOM"] = 3, "".join(s.ljust(16) for s in ("DX", "DY", "DZ")).encode()
        for i, (fr, z) in enumerate(modes):
            c[f"{i + 1:04d}/NOE/MED_NO_PROFILE/CO"] = np.concatenate([0 * x, 0 * x, z])
            c[f"{i + 1:04d}"].attrs["NDT"], c[f"{i + 1:04d}"].attrs["PDT"] = i + 1, fr


def saved_point(folder, node, seed):
    cfg = default_config()
    cfg.save.folder, cfg.save.point_node = folder, node
    hits, pulses, _, summ, _ = run_sim(cfg, 14, seed=seed)
    s = PointSession(cfg.labelled_channels(), cfg.reference_index(), cfg.acq, summ.fs)
    for h in hits:
        s.add(h)
    save_point(point_folder(cfg), cfg, s, pulses, summ.fs)


top = tempfile.mkdtemp(prefix="hammer_ws_")
project = os.path.join(top, "project")
data = os.path.join(project, "data")
os.makedirs(data)
roving_test(data)
plate = os.path.join(project, "plate.rmed")
write_plate(plate)

w = MainWindow()
w.resize(1450, 900)
w.show()
w.act_sim.setChecked(True)
assert w._may_replace("x") and not asked, "nothing was changed yet"

# ---- an unsaved point: three hits, one of them excluded, one waiting for a decision
cfg = default_config()
cfg.save.folder, cfg.save.point_node = data, 7
cfg.acq.n_averages, cfg.acq.settle_s = 4, 0.3
cfg.acq.when_done = DONE_ACTIONS[0]
w.apply_config(cfg)
w._new_session(cfg)
w.segment = w.session.segment = 1
hits = run_sim(cfg, 14, seed=99)[0]
assert len(hits) >= 3
for h in hits[:3]:
    w.meas.on_hit(h)
w.pulses = [{"segment": 1, "reason": "hit detected", "hit": 1, "sample": 4711, "exact": True}]
hits[2].status = PENDING
w.meas._ask(hits[2])
w.meas._update_row(2)
w.session.set_status(1, "rejected", "by hand")
w.meas._update_row(1)
w.meas._after_change()

# ---- FRF page: mode indicator and combined coherence of all responses
w.show_page(w.meas)
m = w.meas
m.right_tabs.setCurrentIndex(2)
w.session.set_status(1, "accepted", "")
m._after_change()
f, res = m.frf, w.session.result()
assert res.n_avg == 2 and not f.p_mif.isVisible() and f.coh_all.getData()[0] is None
for kind in modal.MIFS:
    m.mif_sel.setCurrentText(kind)
    x, y = f.mif["H1"].getOriginalDataset() if hasattr(f.mif["H1"], "getOriginalDataset") else f.mif["H1"].getData()
    assert f.p_mif.isVisible() and len(x) == len(res.freqs) - 1 and np.all(np.isfinite(y)), kind
    assert f.mif["H2"].getData()[0] is None
    if kind == "CMIF":                                  # one reference: the root of the summed squares
        want = np.sqrt(np.sum(np.abs(res.H1[:, 1:]) ** 2, axis=0))
        np.testing.assert_allclose(y, want, rtol=1e-6)
m.mif_sel.setCurrentText("CMIF")
m.coh_cb.setChecked(True)
y = f.coh_all.getData()[1]
Gyy = res.Gyy[:, 1:]
np.testing.assert_allclose(y, np.sum(Gyy * res.coherence[:, 1:], axis=0) / Gyy.sum(axis=0), rtol=1e-6)
np.testing.assert_allclose(f.coh_low.getData()[1], res.coherence[:, 1:].min(axis=0))
m.right_tabs.setCurrentIndex(2)

# ---- Data Viewer: other hits and windows
v = w.viewer
w.show_page(v)
runs = find_runs(data)
v.open_folder(runs[1], parent=data)
v.hits.item(0).setCheckState(Qt.Unchecked)
v.rp_end.setValue(3.0)
v._apply_windows()
v.resp.setCurrentIndex(1)
v.compare.check(runs[:3])
v.compare.db.setChecked(True)
v.tabs.setCurrentIndex(0)
viewer_frf = v.frf.mag["H1"].getData()[1].copy()

# ---- Modal Fitting: all points, two modes
q = w.modal
w.tabs.setCurrentWidget(q)
q.open_folder(data)
q.f_lo.setValue(60.0)
q.f_hi.setValue(900.0)
q.max_order.setValue(20)
q.stab.setChecked(True)
wait(lambda: q.poles is not None and not q._busy, 60, "poles")
fd = 10240 / np.pi * np.arctan(np.pi * np.array([0.012, 0.034, 0.068]))
for f0 in fd[:2]:
    ok = np.flatnonzero(q.poles.status == modal.STABLE)
    q._toggle(("pole", int(ok[np.argmin(np.abs(q.poles.f[ok] - f0) - 1e-6 * q.poles.order[ok])])))
q.stab.setChecked(False)
assert len(q.picks) == 2 and q.fit is not None

# ---- Mode Shapes: FE model, sensors, hammer points as inputs
s = w.shapes
w.tabs.setCurrentWidget(s)
s.open_fe(plate)
wait(lambda: s.model is not None and s._job is None, 30, "FE model")
for sen in s.sensors:
    sen.fe, sen.frame = int((sen.node % 10) * 2 * 5 + 2 + 1), fe.GLOBAL
s._everything(fill=True)
assert not s.t_fe.isColumnHidden(2) and s._excited is not None, "six hammer points on the model are inputs"
assert s._excited[1] > 0.9 and s._excited[2] < 0.01, s._excited          # on the centre line: no torsion
s.a_excited[0].trigger()
assert s.basis == [1, 3, 5], s.basis
s.a_excited[1].trigger()

# ---- Sensor Placement: estimate, best places, inputs
w.open_placement()
pl = w.placement
pl._estimate()
wait(lambda: pl._job is None and pl.spots, 60, "estimate")
pump(200)
pl.b_top.setChecked(True)
marks = pl._top(np.random.default_rng(0).random(len(s.model.points)))
assert len(marks) == np.ceil(0.1 * (len(s.model.points) - len({x.node for x in pl.spots}))), len(marks)
assert not {int(i) for i in marks} & {x.node for x in pl.spots}
pl.drives = [placement.Drive(2, "-Z")]
pl._changed()
n_spots = len(pl.spots)

# ---- save, move the project, open it in a new window
path = os.path.join(project, "test" + workspace.EXTENSION)
assert not w._write_workspace("/nonexistent/x.pmhw") and dialogs.pop() and not dialogs
assert w._write_workspace(path) and not dialogs
assert not os.path.exists(path + ".part")
before = json.loads(workspace.content(w.workspace_state()))
picks = [(p["f"], p["zeta"]) for p in q.picks]; quality = q.fit.total
shapes = q.fit.shapes.copy()
H1 = w.session.result().H1.copy()
asked.clear()
assert w._may_replace("x") and not asked, "saved: nothing to ask"
w.close()                                               # the hits are in the workspace: no question
assert not asked and not w.isVisible(), asked
moved = os.path.join(top, "moved")
shutil.move(project, moved)

w2 = MainWindow()
w2.resize(1450, 900)
w2.show()
w2.act_sim.setChecked(True)
w2.load_workspace(os.path.join(moved, "test.pmhw"))
wait(lambda: w2._clean is not None, 30, "opening")
assert not dialogs and not asked, (dialogs, asked)
after = json.loads(workspace.content(w2.workspace_state()))
want = json.loads(json.dumps(before).replace(json.dumps(project)[1:-1], json.dumps(moved)[1:-1]))
for k in want:
    assert after[k] == want[k], (k, after[k], want[k])
s2 = w2.session
np.testing.assert_array_equal(s2.result().H1, H1)
assert [h.status for h in s2.hits] == ["accepted", "accepted", PENDING] and s2.pending() == [2]
assert not w2.meas.btn_save.isEnabled() and w2.meas.review.isVisibleTo(w2.meas)
assert w2.meas.mif_sel.currentText() == "CMIF" and w2.meas.coh_cb.isChecked()
np.testing.assert_allclose([(p["f"], p["zeta"]) for p in w2.modal.picks], picks)
np.testing.assert_allclose(w2.modal.fit.shapes, shapes, rtol=1e-6)
assert w2.modal.run_sel.currentText().startswith("[all 6 points]")
np.testing.assert_allclose(w2.viewer.frf.mag["H1"].getData()[1], viewer_frf)
assert len(w2.placement.spots) == n_spots and w2.shapes.basis == [1, 3, 5]
assert w2.tabs.currentWidget() is w2.placement

# ---- the point goes on where it stopped, and is saved as usual
w2.meas._decide(True)
assert w2.meas.btn_start.text().endswith("Continue")
n_runs = len(find_runs(os.path.join(moved, "data")))
w2.start_measurement()
wait(lambda: w2.worker is None and w2.session is not None and w2.session.complete(), 40, "the fourth hit")
assert not dialogs and not asked, (dialogs, asked)
assert [h.number for h in w2.session.hits][:4] == [1, 2, 3, 4] and w2.session.hits[3].segment == 2
assert w2.save_current_point()
assert len(find_runs(os.path.join(moved, "data"))) == n_runs + 1

# ---- one more point in the folder: the picked modes stay
mo = w2.modal
w2.tabs.setCurrentWidget(mo)
mo.rescan()
assert len(mo.data.references) == 7 and len(mo.picks) == 2 and "were kept" in mo.info.text(), mo.info.text()
assert mo.fit is not None and abs(mo.fit.total - quality) < 0.1, (mo.fit.total, quality)
np.testing.assert_allclose([(p["f"], p["zeta"]) for p in mo.picks], picks)

# ---- without the point; missing data; a damaged file
asked.clear()
plain = os.path.join(moved, "plain.pmhw")
assert w2._write_workspace(plain)
w2._clean = None
w2.load_workspace(plain)
wait(lambda: w2._clean is not None, 30, "opening")
assert w2.session is None and w2.meas.table.rowCount() == 0 and not dialogs
os.rename(os.path.join(moved, "data"), os.path.join(moved, "elsewhere"))
answer[0] = QMessageBox.No
w2._clean = None
w2.load_workspace(plain)
wait(lambda: dialogs, 30, "a message about the missing data")
assert asked and "Not everything" in dialogs.pop()[1] and w2.workspace_file == "", asked
assert w2.shapes.model is not None and w2.modal.data is None
with open(plain, "wb") as fh:
    fh.write(b"nothing")
w2.load_workspace(plain)
assert "could not be opened" in dialogs.pop()[1]
answer[0] = QMessageBox.Yes
pump(100)
w2.close()
shutil.rmtree(top)
print("WORKSPACE OK")
