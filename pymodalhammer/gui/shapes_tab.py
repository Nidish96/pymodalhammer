# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 The pymodalhammer authors
# This file is part of pymodalhammer; see the LICENSE file for the full GPL v3 terms. It comes from the
# companion program pymodalshaker (https://github.com/Nidish96/pymodalshaker).

"""Mode Shapes tab: place the test nodes on an FE mesh (or type their coordinates), choose their local axes,
and animate the shapes of the Modal Fitting tab, the FE modes and the SEREP expansion. The numerics are in
``fe.py``, the 3-D drawing in ``view3d.py``."""

from __future__ import annotations

import json
import os
import re
from dataclasses import replace
from typing import Dict, List, Optional, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QCursor, QGuiApplication, QKeySequence, QPalette, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit,
                               QMenu, QMessageBox, QPushButton, QSlider, QSplitter, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from .. import fe, modal, nodelist, placement
from . import view3d
from .colors import C
from .modal_fit import _Cancelled, _FillButton, _Job
from .sensor_table import History, SensorTable, keep_scroll
from .widget_state import restore, values
from .view3d import LINES, POINTS, TRIANGLES, View3D, arrow, arrow_label

NODE, FE, AXES, FLIP, X = 0, 1, 2, 3, 4                         # columns of the sensor table
GEOMETRY, TEST, EXPANDED, OVERLAY, FEM = range(5)               # displays
MED_FILTER = "MED results (*.rmed *.med *.mmed);;All files (*)"


class _AxesDialog(QDialog):
    """Local axes from two vectors."""

    def __init__(self, parent, axes: np.ndarray, title: str):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.axes = axes
        self.x, self.y = (QLineEdit(", ".join(f"{v:.6g}" for v in axes[k])) for k in range(2))
        self.note = QLabel("Local Z follows from the right-hand rule.", wordWrap=True)
        b = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        b.accepted.connect(self._ok)
        b.rejected.connect(self.reject)
        form = QFormLayout(self)
        form.addRow("Local X", self.x)
        form.addRow("Towards local Y", self.y)
        form.addRow(self.note)
        form.addRow(b)

    def _ok(self):
        try:
            x, y = ([float(v) for v in re.split(r"[,;\s]+", e.text().strip())] for e in (self.x, self.y))
            if len(x) != 3 or len(y) != 3:
                raise ValueError("Type three numbers, like 1, 0, 0.")
            self.axes = fe.frame_from(x, y)
        except ValueError as e:
            text = str(e) if "convert" not in str(e) else "Type three numbers, like 1, 0, 0."
            self.note.setText(f"<span style='color:{C.red}'>{text}</span>")
            return
        self.accept()


class ModeShapesTab(QWidget):
    model_changed = Signal()                            # another FE model, or other modes or normals of the same one
    loading = Signal(bool)                              # an FE file is being read (True), or no longer
    load_progress = Signal(float)

    def __init__(self, source, parent=None):
        """source: the Modal Fitting tab (attributes fit, data; signal fit_changed)."""
        super().__init__(parent)
        self.source = source
        self.saved: Optional[Dict] = None               # modes opened from a file instead of the tab
        self.model: Optional[fe.FEModel] = None
        self.sensors: List[fe.Sensor] = []
        self.test: Optional[fe.TestShapes] = None
        self.exp: Optional[fe.Expansion] = None
        self.basis: List[int] = []
        self._excited: Optional[np.ndarray] = None      # 0…1 per FE mode, by the best input
        self._peak = (None, None)                       # mode shapes and their largest motions
        self._inputs: List[tuple] = []
        self._forces: List[tuple] = []
        self._auto = True                               # the basis follows the number of measured directions
        self._gram = self._normals = self._mac = None
        self._axes: List[Optional[np.ndarray]] = []
        self._pos = np.zeros((0, 3))                    # of the sensors, NaN: not placed
        self._surface: Optional[fe.Surface] = None      # typed faces, when there is no FE model
        self._lines = np.zeros((0, 2), int)             # typed lines (sensor positions)
        self._trace: List[int] = []                     # nodes of the line or face being drawn
        self._geometry_note = ""
        self._seen = None                               # the modes shown at present
        self._job: Optional[_Job] = None
        self._then = self._failed = None
        self._camera: Optional[Dict] = None             # of a workspace, until the view exists
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self.history = History()
        self.view: Optional[View3D] = None              # made when the tab is shown for the first time

        split = QSplitter(Qt.Horizontal)
        split.addWidget(self._build_left())
        split.addWidget(self._build_right())
        split.setStretchFactor(1, 1)
        split.setSizes([400, 1000])
        QVBoxLayout(self).addWidget(split)
        self.setAcceptDrops(True)
        self._tick_boxes()
        source.fit_changed.connect(self._source_changed)
        source.model_opened.connect(self._use_live)
        self._everything()

    # ------------------------------------------------------------------ construction
    @staticmethod
    def _row(*widgets) -> QHBoxLayout:
        h = QHBoxLayout()
        h.setSpacing(5)
        for w in widgets:
            if w is None:
                h.addStretch(1)
            elif isinstance(w, str):
                h.addWidget(QLabel(w))
            else:
                h.addWidget(w)
        return h

    @staticmethod
    def _menu_button(text: str, tip: str = "") -> tuple:
        b = QPushButton(text)
        b.setToolTip(tip)
        m = QMenu(b)
        m.setToolTipsVisible(True)
        b.setMenu(m)
        return b, m

    @staticmethod
    def _table(headers: Sequence[str]) -> QTableWidget:
        t = QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(list(headers))
        t.verticalHeader().hide()
        t.verticalHeader().setDefaultSectionSize(24)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        t.horizontalHeader().setMinimumSectionSize(30)
        return t

    def _build_left(self) -> QWidget:
        self.b_fe = _FillButton("Open FE result…")
        self.b_fe.setToolTip("Mesh, groups and mode shapes from a MED file (.rmed, .med) of Code_Aster / Salome-Meca.\n"
                             "You can also drop the file here.")
        self.b_fe.clicked.connect(lambda: self._browse_fe())
        self.b_more, m = self._menu_button("More")
        self.a_modes = m.addAction("Add FE modes from another file…", lambda: self._browse_modes())
        self.a_as_mesh = m.addAction("Shell normals as in the mesh")
        self.a_as_mesh.setCheckable(True)
        self.a_as_mesh.setToolTip("Off: the normals of shells point away from the centre of the part")
        self.a_as_mesh.toggled.connect(self._shell_normals)
        self.a_close = m.addAction("Remove FE model", self._close_fe)
        m.addSeparator()
        m.addAction("Open geometry…", self._browse_geometry).setToolTip("Sensors, lines and FE model saved here before")
        m.addAction("Save geometry…", self._save_geometry)
        m.addAction("Load node list…", self._browse_list).setToolTip(
            "Sensors and inputs from a list saved here or in tab 0, or from a text file with FE node numbers\n"
            "or with node, x, y, z. It replaces the sensors; Undo brings them back.")
        self.a_list = m.addAction("Save node list…", self._save_list)
        self.a_list.setToolTip("Sensors and inputs as CSV")
        m.addSeparator()
        m.addAction("Open saved modes…", self._browse_saved).setToolTip(
            "Use a modal model saved in the Modal Fitting tab (.json) instead of the modes picked there now")
        self.a_live = m.addAction("Use the modes of tab 5", self._use_live)
        self.fe_info, self.test_info = QLabel(wordWrap=True), QLabel(wordWrap=True)

        # sensors
        self.t_sens = t = SensorTable(["Node", "FE node", "Local axes", "Flip", "X", "Y", "Z"], lambda: self._pos)
        for c, tip in ((NODE, "Node number in the test. Typing a number that is taken swaps the two.\n"
                              "Drag a row to give its sensor another number; the numbers in between move on."),
                       (FE, "Node number in the FE mesh"),
                       (AXES, "Which local axis is the outward surface normal. A sensor labelled 1+X measured along the "
                              "local X of node 1.\nAnother local axis is the direction in the surface closest to global Z."),
                       (FLIP, "Normal inwards"),
                       (X, "Coordinates. With an FE model, typed values move the sensor to the nearest node.")):
            t.horizontalHeaderItem(c).setToolTip(tip)
        t.itemChanged.connect(self._sensor_edited)
        t.itemSelectionChanged.connect(self._draw)
        t.remove.connect(self._remove_sensors)
        t.reordered.connect(self._renumber)
        t.undo.connect(self._undo)
        t.ordering.connect(self._order_mode)
        t.m_order.addSeparator()
        t.m_order.addAction("Close gaps: 1, 2, 3, …", self._close_gaps).setToolTip(
            "Number without gaps in the present order. The lines follow.")
        t.install(self)
        QShortcut(QKeySequence.Paste, t, self._paste, context=Qt.WidgetShortcut)
        self.b_pick = QPushButton("Click on model")
        self.b_pick.setCheckable(True)
        self.b_pick.setToolTip("Click on the mesh to place the next test node; click on a sensor to remove it, drag it to "
                               "move it")
        self.b_pick.toggled.connect(self._pick_mode)
        self.b_add, self.m_add = self._menu_button("Add")
        self.m_add.aboutToShow.connect(self._fill_add_menu)
        self.b_edit, m = self._menu_button("Axes", "Applies to the selected sensors, or to all if fewer than two are "
                                                   "selected")
        for name in fe.FRAMES[:-1]:
            m.addAction(name, lambda n=name: self._set_frames(n))
        m.addSeparator()
        m.addAction("Flip normals", self._flip)
        self.lines, self.faces = QLineEdit(), QLineEdit()
        self.lines.setPlaceholderText("1-2-3-4-1, 5-6")
        self.lines.setToolTip("Lines between test nodes: node numbers with dashes, several lines with commas")
        self.faces.setPlaceholderText("1-2-3, 1-3-4-5")
        self.faces.setToolTip("Surfaces between test nodes, for the drawing and for the outward normals")
        self.inputs = QLineEdit()
        self.inputs.setToolTip("Where the shaker or hammer acts: test node and local axis, like 1-X, or a global direction,\n"
                               "like 5(0, 0, -1); several with commas. Empty: the references of the\nmeasurement (drawn as arrows if there are at most three).")
        self.inputs.editingFinished.connect(lambda: self._everything())
        self.b_input = QPushButton("✎ Click")
        self.b_input.setCheckable(True)
        self.b_input.setToolTip("Click on a test node or on the mesh, then choose the direction of the force")
        self.b_input.toggled.connect(self._input_mode)
        self.b_line, self.b_face = QPushButton("✎ Draw"), QPushButton("✎ Draw")
        self.b_line.setToolTip("Click the test nodes one after the other to connect them. Click the last node again, "
                               "right-click or press Esc\nto end the line; Backspace takes the last node back. "
                               "Drawing over an existing line removes it.")
        self.b_face.setToolTip("Click the corners of a surface, then the first corner again")
        for b in (self.b_line, self.b_face):
            b.setCheckable(True)
            b.toggled.connect(lambda on, b=b: self._draw_mode(b, on))
        loop = QPushButton("Loop")
        loop.setToolTip("Connect all sensors in the order of their numbers and close the loop")
        loop.clicked.connect(self._loop)
        for e in (self.lines, self.faces):
            e.editingFinished.connect(self._chains_typed)
        self.face_row = QWidget()
        fr = self._row("Faces", self.faces, self.b_face)
        fr.setContentsMargins(0, 0, 0, 0)
        self.face_row.setLayout(fr)

        # modes
        self.t_test = self._table(["Test", "f (Hz)", "Match", "FE", "MAC"])
        for c, tip in ((2, "How well the expansion reproduces the measured shape at the sensors (MAC, 1 = exactly)"),
                       (3, "FE mode most similar to the expanded shape"), (4, "MAC of the expanded shape with that FE mode")):
            self.t_test.horizontalHeaderItem(c).setToolTip(tip)
        self.t_fe = self._table(["FE", "f (Hz)", "Input"])
        self.t_fe.setColumnHidden(2, True)
        self.t_fe.setToolTip("Ticked FE modes are the basis of the expansion")
        for t in (self.t_test, self.t_fe):
            t.setEditTriggers(QAbstractItemView.NoEditTriggers)
            t.setSelectionMode(QAbstractItemView.SingleSelection)
            t.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.t_test.itemSelectionChanged.connect(self._test_selected)
        self.t_fe.itemSelectionChanged.connect(self._fe_selected)
        self.t_fe.itemChanged.connect(self._basis_ticked)
        self.e_basis = QLineEdit()
        self.e_basis.setPlaceholderText("7-10, 14")
        self.e_basis.setToolTip("FE modes that build the expansion. Use at most as many as there are measured directions,\n"
                                "better fewer, and those the sensors can tell apart.")
        self.e_basis.editingFinished.connect(self._basis_typed)
        self.b_basis, m = self._menu_button("Select")
        m.addAction("Automatic", lambda: self._set_basis(None)).setToolTip(
            "The first elastic modes, half as many as there are measured directions")
        m.addAction("All elastic modes", lambda: self._set_basis(
            range(fe.rigid_body_modes(self.model.freqs), len(self.model.freqs))))
        m.addAction("All", lambda: self._set_basis(range(len(self.model.freqs))))
        self.a_excited = [
            m.addAction(f"Excited by the inputs (≥ {100 * placement.WEAK:.0f} %)", lambda: self._set_basis(
                k for k in range(fe.rigid_body_modes(self.model.freqs), len(self._excited))
                if self._excited[k] >= placement.WEAK)),
            m.addAction(f"Untick hardly excited modes (< {100 * placement.WEAK:.0f} %)", lambda: self._set_basis(
                k for k in self.basis if self._excited[k] >= placement.WEAK))]
        self.a_excited[0].setToolTip("All elastic modes that the inputs excite, see the column Input")
        m.addAction("None", lambda: self._set_basis([]))
        m.addAction("Invert", lambda: self._set_basis(set(range(len(self.model.freqs))) - set(self.basis)))
        self.fe_modes = QWidget()
        v = QVBoxLayout(self.fe_modes)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.t_fe, 1)
        v.addLayout(self._row(self.e_basis, self.b_basis))
        modes = QSplitter(Qt.Horizontal)
        modes.setChildrenCollapsible(False)
        modes.addWidget(self.t_test)
        modes.addWidget(self.fe_modes)
        modes.setSizes([230, 160])
        self.note = QLabel(wordWrap=True)

        top = QWidget()
        v = QVBoxLayout(top)
        v.setContentsMargins(0, 0, 4, 0)
        v.addLayout(self._row(self.b_fe, self.b_more))
        v.addWidget(self.fe_info)
        v.addLayout(self.t_sens.heading("<b>Sensors</b>"))
        v.addWidget(self.t_sens, 1)
        v.addLayout(self._row(self.b_pick, self.b_add, self.b_edit))
        v.addLayout(self._row("Lines", self.lines, self.b_line, loop))
        v.addWidget(self.face_row)
        v.addLayout(self._row("Inputs", self.inputs, self.b_input))
        low = QWidget()
        v = QVBoxLayout(low)
        v.setContentsMargins(0, 0, 4, 0)
        v.addWidget(self.test_info)
        v.addWidget(modes, 1)
        v.addWidget(self.note)
        s = QSplitter(Qt.Vertical)
        s.setChildrenCollapsible(False)
        s.addWidget(top)
        s.addWidget(low)
        s.setSizes([430, 330])
        s.setMinimumWidth(380)
        return s

    def _build_right(self) -> QWidget:
        self.display = QButtonGroup(self)
        h = QHBoxLayout()
        h.setSpacing(0)
        for k, (text, tip) in enumerate((("Geometry", "Mesh, sensors and their local axes"),
                                         ("Test", "Measured shape at the sensors"),
                                         ("Expanded", "Measured shape expanded on the FE mesh with SEREP"),
                                         ("Overlay", "Expanded shape with the measured motion of the sensors"),
                                         ("FE", "FE mode shape"))):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setStyleSheet("QPushButton:checked { background: palette(highlight); color: palette(highlighted-text) } "
                            "QPushButton { padding: 4px 12px }")
            self.display.addButton(b, k)
            h.addWidget(b)
        self.display.button(GEOMETRY).setChecked(True)
        self.display.idClicked.connect(self._display_clicked)
        self.b_play = QPushButton("⏸ Pause")
        self.b_play.setCheckable(True)
        self.b_play.setChecked(True)
        self.b_play.toggled.connect(self._play)
        self.amp = QSlider(Qt.Horizontal)
        self.amp.setRange(1, 50)
        self.amp.setValue(12)
        self.amp.setFixedWidth(110)
        self.amp.setToolTip("Largest displacement, in percent of the model size")
        self.amp.valueChanged.connect(self._draw)
        self.edges = QCheckBox("Mesh")
        self.edges.setChecked(True)
        self.edges.toggled.connect(self._draw)
        self.b_view, m = self._menu_button("View")
        for text, key in (("Fit", None), ("Isometric", "iso"), ("From +X", "X"), ("From −X", "-X"), ("From +Y", "Y"),
                          ("From −Y", "-Y"), ("From +Z", "Z"), ("From −Z", "-Z")):
            m.addAction(text, lambda k=key: self._look(k))
        self.b_mac = QPushButton("MAC")
        self.b_mac.setCheckable(True)
        self.b_mac.setChecked(True)
        self.b_mac.setToolTip("Modal assurance criterion between the test and the FE modes")
        self.b_mac.toggled.connect(self._draw_mac)
        self.b_save, m = _FillButton("💾 Save"), QMenu(self)
        m.setToolTipsVisible(True)
        self.b_save.setMenu(m)
        self.a_exp = m.addAction("Expanded shapes…", lambda: self._save_shapes("expanded"))
        self.a_test = m.addAction("Test shapes…", lambda: self._save_shapes("test"))
        m.addAction("Picture…", self._save_picture)
        for a in (self.a_exp, self.a_test):
            a.setToolTip("With the mesh, as .vtu (ParaView) or .uff (datasets 15, 82, 55)")
        h.addSpacing(10)
        h.addWidget(self.b_play)
        h.addSpacing(10)
        h.addWidget(QLabel("Amplitude "))
        h.addWidget(self.amp)
        h.addSpacing(10)
        h.addWidget(self.edges)
        h.addStretch(1)
        for b in (self.b_view, self.b_mac, self.b_save):
            h.addWidget(b)
            h.addSpacing(4)

        self.p_mac = pg.PlotWidget()
        self.p_mac.setMenuEnabled(False)
        self.p_mac.setMouseEnabled(False, False)
        self.p_mac.hideButtons()
        self.p_mac.setLabel("bottom", "FE mode")
        self.p_mac.setLabel("left", "Test mode")
        self.p_mac.setToolTip("Click on a cell to show the two modes")
        self.mac_img = pg.ImageItem(axisOrder="row-major")
        self.mac_img.setLevels((0, 1))
        self.p_mac.addItem(self.mac_img)
        self.mac_text: List[pg.TextItem] = []
        self.p_mac.scene().sigMouseClicked.connect(self._mac_clicked)
        self.mac_kind = QComboBox()
        self.mac_kind.addItems(["Expanded – FE, all nodes", "Test – FE, at the sensors", "Test – test"])
        self.mac_kind.currentIndexChanged.connect(self._draw_mac)
        self.mac_box = QWidget()
        v = QVBoxLayout(self.mac_box)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.mac_kind)
        v.addWidget(self.p_mac, 1)
        v.addStretch(0)
        self.view_box = QWidget()
        self.view_lay = QVBoxLayout(self.view_box)
        self.view_lay.setContentsMargins(0, 0, 0, 0)
        self.split = QSplitter(Qt.Horizontal)
        self.split.setChildrenCollapsible(False)
        self.split.addWidget(self.view_box)
        self.split.addWidget(self.mac_box)
        self.split.setStretchFactor(0, 1)
        self.split.setSizes([700, 330])
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(4, 0, 0, 0)
        v.addLayout(h)
        v.addWidget(self.split, 1)
        return w

    # ------------------------------------------------------------------ events
    def showEvent(self, ev):
        super().showEvent(ev)
        self._make_view()
        self._source_changed()
        self._play()

    def hideEvent(self, ev):
        super().hideEvent(ev)
        if self.view is not None:
            self.view.play(False)

    def changeEvent(self, ev):
        super().changeEvent(ev)
        if ev.type() == QEvent.PaletteChange and hasattr(self, "split"):
            self._tick_boxes()
            QTimer.singleShot(0, self._draw)            # after the theme has set its colours
            QTimer.singleShot(0, self._draw_mac)

    def _tick_boxes(self):
        """The outline of tick boxes in tables is derived from the window colour: invisible on a dark table."""
        for t in (self.t_sens, self.t_fe):
            p = QPalette()
            if C.dark:
                p.setColor(QPalette.Window, QColor("#9aa0a8"))
            t.setPalette(p)

    def _make_view(self):
        """OpenGL only when it is needed: the measurement works without it."""
        if self.view is not None or self.view_lay.count():
            return
        if not view3d.available():
            self.view_lay.addWidget(QLabel("The 3-D view needs OpenGL, which this computer does not offer.\nThe expansion, "
                                           "the MAC and saving still work.", alignment=Qt.AlignCenter))
            return
        self.view = View3D()
        self.view.empty = ("Open an FE result (.rmed), or type the coordinates of the test nodes in the table on the "
                           "left.\n\nDrag: rotate   ·   Shift + drag or right drag: move   ·   wheel: zoom")
        self.view.clicked.connect(self._view_clicked)
        self.view.finished.connect(self._end_trace)
        self.view.undone.connect(self._undo_trace)
        self.view.grabbed.connect(self._grabbed)
        self.view.tapped.connect(self._tapped)
        self.view.moved.connect(self._moved)
        self.view.dropped.connect(lambda: self._everything())
        self.t_sens.install_view(self.view)
        self.view_lay.addWidget(self.view)
        self._bounds()
        if self._camera:
            self.view.set_camera(self._camera)
            self._camera = None
        self._draw()

    def dragEnterEvent(self, ev):
        if any(u.toLocalFile().lower().endswith((".rmed", ".med", ".mmed", ".json", ".csv", ".txt")) for u in ev.mimeData().urls()):
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        path = ev.mimeData().urls()[0].toLocalFile()
        kind = path.lower()
        QTimer.singleShot(0, lambda: self.open_json(path) if kind.endswith(".json") else
                          self.load_list(path) if kind.endswith((".csv", ".txt")) else self.open_fe(path))

    def shutdown(self):
        if self._job is not None:
            self._job.cancel = True
        self._pool.waitForDone(5000)
        if self.view is not None:
            self.view.release()

    # ------------------------------------------------------------------ files
    def _dir(self) -> str:
        return os.path.dirname(self.model.path) if self.model else (self.source.data.folder if self.source.data else "")

    def _browse_fe(self, parent: Optional[QWidget] = None):
        p, _ = QFileDialog.getOpenFileName(parent or self, "Open FE result", self._dir(), MED_FILTER)
        if p:
            self.open_fe(p)

    def _run(self, fn, then, saving: bool = False, failed=None):
        """fn(progress=...) in the background, then then(result), or failed(). saving: a file is written, not read."""
        self._then, self._saving, self._failed = then, saving, failed
        self._job = _Job(fn, {})
        button = self.b_save if saving else self.b_fe
        self._job.signals.progress.connect(button.set_progress)
        self._job.signals.done.connect(self._done)
        for b in (self.b_fe, self.b_more, self.b_save):
            b.setEnabled(False)
        button.start()
        if not saving:
            self._job.signals.progress.connect(self.load_progress)
            self.loading.emit(True)
        self._pool.start(self._job)

    def _done(self, res):
        self._job = None
        (self.b_save if self._saving else self.b_fe).finish()
        if not self._saving:
            self.loading.emit(False)
        for b in (self.b_fe, self.b_more, self.b_save):
            b.setEnabled(True)
        if isinstance(res, _Cancelled):
            return
        if isinstance(res, Exception):
            if self._saving:
                QMessageBox.warning(self, "Save", f"Not saved: {res}")
            else:
                QMessageBox.warning(self.window(), "FE result", f"The file could not be read.\n\n{res}")
            if self._failed is not None:
                self._failed()
            return
        self._then(res)

    def open_fe(self, path: str, geometry: Optional[Dict] = None):
        """Read an FE model in the background; geometry: a saved geometry to use with it."""
        if self._job is None:
            self._run(lambda progress: fe.read_med(path, progress), lambda m: self._loaded(m, geometry))
        elif self._saving:
            QMessageBox.information(self.window(), "FE result", "The shapes are still being saved. Please try again in a "
                                                                "moment.")

    def _loaded(self, m: fe.FEModel, geometry: Optional[Dict]):
        inside = len(m.points) - int(m.on_surface.sum())
        if m.solid:
            only = geometry.get("surface_only") if geometry else None
            if only is None:
                box = QMessageBox(QMessageBox.Question, "Solid mesh",
                                  f"{os.path.basename(m.path)} is a 3-D solid mesh with {len(m.points):,} nodes, "
                                  + (f"{len(m.points) - inside:,} of them on the surface." if inside else
                                     "all of them on the surface.") + "\n\nImport only the surface results?",
                                  QMessageBox.NoButton, self.window())
                box.setInformativeText("The surface is enough to see and expand the shapes, and faster. You can still save "
                                       "expanded shapes on the full model later." +
                                       (" The whole mesh adds the inner nodes to the MAC." if inside else ""))
                yes = box.addButton("Surface only", QMessageBox.AcceptRole)
                box.addButton("Whole mesh", QMessageBox.RejectRole)
                box.setDefaultButton(yes)
                box.exec()
                only = box.clickedButton() is yes
            if only:
                m = m.only_surface()
        if len(m.fields) > 1 and geometry is None:
            name, ok = QInputDialog.getItem(self.window(), "Mode shapes", "The file has several displacement fields. Use:",
                                            m.fields, 0, False)
            if ok and name != m.fieldname:
                self._run(lambda progress: fe.read_med_modes(m.path, m, name, progress),
                          lambda _: self._set_model(m, geometry))
                return
        self._set_model(m, geometry)

    def _set_model(self, m: fe.FEModel, geometry: Optional[Dict] = None):
        if geometry is None:
            self._detach(keep_frames=True)
        self.model = m
        m.set_outward(not self.a_as_mesh.isChecked())
        self._modes_changed()
        moved = 0.0
        if geometry is not None:
            self._apply_geometry(geometry)
        else:
            for s in self.sensors:                      # typed coordinates, or another mesh of the same part
                if s.xyz is not None:
                    moved = max(moved, self._snap(s))
        self._everything(fill=True)
        if moved > 1e-3 * m.size:
            self._geometry_note += f" Sensors were moved to the nearest FE node, by up to {moved:.3g}."
            self._show_notes()
        self._forget()
        self._bounds()
        self._show(GEOMETRY)
        self.model_changed.emit()

    def _modes_changed(self):
        m = self.model
        self._gram = fe.gram(m.phi) if m is not None and m.phi is not None else None
        self._auto = True

    def _snap(self, s: fe.Sensor) -> float:
        """Move a sensor with coordinates to the nearest FE node; far away it loses its place."""
        m = self.model
        d = np.linalg.norm(m.points - np.array(s.xyz), axis=1)
        if m.on_surface.any():
            d[~m.on_surface] = np.inf
        k = int(np.argmin(d))
        far = d[k] > 0.25 * m.size
        s.fe, s.xyz = None if far else int(m.ids[k]), None
        return 0.0 if far else float(d[k])

    def _detach(self, keep_frames: bool = False):
        """Give the sensors coordinates of their own, and axes that do not need the mesh."""
        for k, s in enumerate(self.sensors):
            if s.fe is None:
                continue
            s.xyz, s.fe = tuple(float(v) for v in self._pos[k]), None
            if not keep_frames and s.frame not in (fe.GLOBAL, fe.CUSTOM) and self._axes[k] is not None:
                s.frame, s.axes = fe.CUSTOM, self._axes[k].tolist()

    def _close_fe(self):
        self._detach()
        self.model = None
        self._modes_changed()
        self._everything(fill=True)
        self._bounds()
        self._show(GEOMETRY)
        self._forget()
        self.model_changed.emit()

    def _browse_modes(self, parent: Optional[QWidget] = None):
        parent = parent or self
        p, _ = QFileDialog.getOpenFileName(parent, "Add FE modes", self._dir(), MED_FILTER)
        m = self.model
        if p and m is not None and self._job is None:
            def then(found):
                if not found:
                    QMessageBox.warning(self, "FE modes", "This file has no displacement field at the nodes.")
                self._modes_changed()
                self._everything(fill=True)
                self.model_changed.emit()
            self._run(lambda progress: fe.read_med_modes(p, m, None, progress), then)

    def _shell_normals(self, as_mesh: bool):
        if self.model is not None:
            self.model.set_outward(not as_mesh)
            self._everything()
            self.model_changed.emit()

    def _browse_saved(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open saved modes", self._dir(), "Modal model (*.json)")
        if p:
            self.open_json(p)

    def _browse_geometry(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open geometry", self._dir(), "Geometry (*.json)")
        if p:
            self.open_json(p)

    def open_json(self, path: str):
        """A saved modal model or a saved geometry."""
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
            kind = d.get("format") if isinstance(d, dict) else None
            if kind in modal.MODEL_FORMATS:
                self.saved = {**modal.load_model(path), "path": path}
                self._source_changed()
            elif kind in ("pymodalhammer geometry", "pymodalshaker geometry"):
                self._open_geometry(d, os.path.dirname(os.path.abspath(path)))
            else:
                raise ValueError("It is neither a modal model nor a geometry saved by pymodalhammer (or pymodalshaker).")
        except (OSError, ValueError, KeyError, TypeError) as e:
            QMessageBox.warning(self, "Open", f"{os.path.basename(path)} could not be read.\n\n{e}")

    def _use_live(self):
        self.saved = None
        self._source_changed()

    def geometry(self, folder: str = "") -> Dict:
        m = self.model
        path = None
        if m is not None:
            try:
                path = os.path.relpath(m.path, folder) if folder else os.path.abspath(m.path)
            except ValueError:                          # another drive
                path = os.path.abspath(m.path)
        return {"format": "pymodalhammer geometry", "version": 1, "fe_file": path,
                "surface_only": bool(m is not None and m.kept is not None),
                "sensors": [dict(vars(s)) for s in self.sensors], "lines": self.lines.text(),
                "faces": self.faces.text(), "inputs": self.inputs.text(), "fe_modes": None if self._auto else [k + 1 for k in self.basis]}

    # ------------------------------------------------------------------ workspace
    def _look_widgets(self) -> Dict:
        return {"play": self.b_play, "amplitude": self.amp, "mesh": self.edges, "mac": self.b_mac, "mac_kind": self.mac_kind}

    def state(self) -> Dict:
        m = self.model
        return {"geometry": self.geometry(), "modes_file": m.modes_path if m is not None else "",
                "field": m.fieldname if m is not None else "", "normals_as_mesh": self.a_as_mesh.isChecked(),
                "saved_modes": os.path.abspath(self.saved["path"]) if self.saved is not None else "",
                "look": {**values(self._look_widgets()), "display": self.display.checkedId(),
                         "test_mode": self.t_test.currentRow(), "fe_mode": self.t_fe.currentRow(),
                         "camera": self.view.camera() if self.view is not None else self._camera}}

    def set_state(self, d: Dict, then):
        """Replaces model, sensors and test modes; then() once the FE model is read, which happens in the background.
        Raises an exception if this cannot be restored."""
        g = d["geometry"]
        [fe.Sensor(**s) for s in g["sensors"]]          # raises before anything is changed
        self.a_as_mesh.blockSignals(True)
        self.a_as_mesh.setChecked(d["normals_as_mesh"])
        self.a_as_mesh.blockSignals(False)
        path, extra = g.get("fe_file"), d["modes_file"]
        self.saved = None
        problem = ""
        if d["saved_modes"]:
            try:
                self.saved = {**modal.load_model(d["saved_modes"]), "path": d["saved_modes"]}
            except (OSError, ValueError, KeyError, TypeError):
                problem = f"The test modes {d['saved_modes']} could not be read."
        self._seen = self.saved if self.saved is not None else self.source.fit

        def finish(*_):
            self._restore_look(d.get("look", {}))
            then()
        if path and not os.path.isfile(path):           # the sensors have no place without it
            problem = f"{path} was not found."
            g = {"sensors": []}
            path = ""
        if not path:
            self._open_geometry({**g, "fe_file": None}, "")
            finish()
        else:
            def read(progress):
                m = fe.read_med(path, progress)
                file = extra if extra and os.path.isfile(extra) else m.path
                if d["field"] and (os.path.abspath(file) != os.path.abspath(m.path) or d["field"] != m.fieldname):
                    fe.read_med_modes(file, m, d["field"], progress)
                return m
            self._run(read, lambda m: (self._loaded(m, g), finish()), failed=then)
        if problem:
            raise ValueError(problem)

    def _restore_look(self, look: Dict):
        restore(self._look_widgets(), look)
        for t, k in ((self.t_test, "test_mode"), (self.t_fe, "fe_mode")):
            if 0 <= look.get(k, -1) < t.rowCount():
                t.blockSignals(True)
                t.selectRow(look[k])
                t.blockSignals(False)
        self._show(look.get("display", GEOMETRY))
        if look.get("camera"):
            if self.view is not None:
                self.view.set_camera(look["camera"])
            else:
                self._camera = look["camera"]

    def _save_geometry(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save geometry", os.path.join(self._dir(), "geometry.json"),
                                           "Geometry (*.json)")
        if p:
            self._try(lambda: self.save_geometry(p if p.lower().endswith(".json") else p + ".json"))

    def save_geometry(self, path: str):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.geometry(os.path.dirname(os.path.abspath(path))), fh, indent=2, ensure_ascii=False)

    def _open_geometry(self, g: Dict, folder: str):
        [fe.Sensor(**s) for s in g["sensors"]]          # raises before anything is changed
        if g.get("fe_file"):
            path = os.path.normpath(os.path.join(folder, g["fe_file"].replace("\\", "/") if os.sep == "/" else g["fe_file"]))
            if not os.path.isfile(path):
                QMessageBox.information(self, "Geometry", f"The FE file {path} does not exist any more. Please choose it.")
                path, _ = QFileDialog.getOpenFileName(self, "Open FE result", folder, MED_FILTER)
            if path:
                self.open_fe(path, g)
            return
        self.model = None
        self._modes_changed()
        self._apply_geometry(g)
        self._everything(fill=True)
        self._bounds()
        self._show(GEOMETRY)
        self._forget()
        self.model_changed.emit()

    def _apply_geometry(self, g: Dict):
        self.sensors = [fe.Sensor(**s) for s in g["sensors"]]
        self.lines.setText(g.get("lines", ""))
        self.faces.setText(g.get("faces", ""))
        self.inputs.setText(g.get("inputs", ""))
        n = len(self.model.freqs) if self.model is not None else 0
        if g.get("fe_modes") is not None and n:
            self._auto, self.basis = False, [k - 1 for k in g["fe_modes"] if 1 <= k <= n]

    def _try(self, fn):
        try:
            fn()
        except Exception as e:
            QMessageBox.warning(self, "Save", f"Not saved: {e}")

    # ------------------------------------------------------------------ sensors
    def _modes(self) -> Optional[Dict]:
        """points, shapes, f, zeta of the test modes in use."""
        if self.saved is not None:
            return self.saved
        q = self.source.fit
        return None if q is None else {"points": q.points, "shapes": q.shapes, "f": q.f, "zeta": q.zeta}

    def _source_changed(self, *_):
        q = self.saved if self.saved is not None else self.source.fit
        if self.isVisible() and q is not self._seen:
            self._seen = q
            self._everything(fill=True)

    def _placed(self, s: fe.Sensor) -> bool:
        return s.fe is not None or s.xyz is not None

    def _set_sensors(self, sensors: List[fe.Sensor]):
        self.sensors = sensors
        self._everything(fill=True)

    def _new_frame(self) -> str:
        return fe.NORMAL_X if self.model is not None else fe.GLOBAL

    def _place(self, fe_nodes: Sequence[int]):
        """Sensors at FE nodes: first the test nodes without a place, then new numbers."""
        used = {s.fe for s in self.sensors}
        free = sorted((s for s in self.sensors if not self._placed(s)), key=lambda s: s.node)
        for n in fe_nodes:
            if n in used:
                continue
            if free:
                s = free.pop(0)
            else:
                s = fe.Sensor(max((q.node for q in self.sensors), default=0) + 1)
                self.sensors.append(s)
            s.fe, s.frame = int(n), fe.NORMAL_X
        self._everything()

    def _fill_add_menu(self):
        m = self.m_add
        m.clear()
        if self.model is not None:
            for name, nodes in self.model.groups.items():
                m.addAction(f"Group {name}: {len(nodes)}", lambda k=nodes: self._add_group(k))
            if self.model.groups:
                m.addSeparator()
            m.addAction("FE node numbers…", self._add_ids)
        else:
            m.addAction("Node", self._add_empty)
        m.addAction("Paste coordinates", self._paste).setToolTip(
            "From a spreadsheet or text: node, x, y, z in every row (Ctrl+V in the table)")

    def _add_group(self, nodes: np.ndarray):
        if len(nodes) > 200 and QMessageBox.question(
                self, "Add group", f"Place a sensor at each of the {len(nodes)} nodes?") != QMessageBox.Yes:
            return
        self._place(self.model.ids[nodes].tolist())

    def _add_ids(self):
        text, ok = QInputDialog.getText(self, "FE node numbers", "Numbers and ranges, e.g. 1, 5, 10-20")
        if not ok or not text.strip():
            return
        try:
            nodes = [k + 1 for k in fe.parse_modes(text, int(self.model.ids.max()))]
        except ValueError as e:
            QMessageBox.warning(self, "FE node numbers", str(e).replace("mode number", "node number").replace(
                "the modes are", "the nodes are"))
            return
        there = [n for n in nodes if self.model.index(n) >= 0]
        if len(there) < len(nodes):
            QMessageBox.information(self, "FE node numbers", f"{len(nodes) - len(there)} of these nodes are not in the "
                                    "imported mesh.")
        self._place(there)

    def _add_empty(self):
        self.sensors.append(fe.Sensor(max((q.node for q in self.sensors), default=0) + 1, frame=self._new_frame()))
        self._everything()
        self.t_sens.scrollToBottom()

    def _paste(self):
        rows = []
        for line in QGuiApplication.clipboard().text().splitlines():
            v = [x for x in re.split(r"[;\t\s]+" if "," not in line or ";" in line or "\t" in line else r"[,\s]+",
                                     line.strip()) if x]
            try:
                if len(v) >= 4:
                    rows.append((int(float(v[0])), tuple(float(x.replace(",", ".")) for x in v[1:4])))
            except ValueError:                          # a header
                pass
        if not rows:
            QMessageBox.information(self, "Paste coordinates", "Copy rows with four columns first: node, x, y, z.")
            return
        at = {s.node: s for s in self.sensors}
        moved = 0.0
        for node, xyz in rows:
            if node not in at:
                at[node] = fe.Sensor(node, frame=self._new_frame())
                self.sensors.append(at[node])
            at[node].xyz, at[node].fe = xyz, None
            if self.model is not None:
                moved = max(moved, self._snap(at[node]))
        self._everything()
        if self.model is None:
            self._bounds()

    def _fill_sensors(self):
        t = self.t_sens
        row, size = t.currentRow(), self._size()
        chosen = {i.row() for i in t.selectedIndexes()}
        t.blockSignals(True)
        t.setColumnHidden(FE, self.model is None)
        t.setRowCount(len(self.sensors))
        for r, s in enumerate(self.sensors):
            p = self._pos[r]
            p = np.where(np.abs(p) < 1e-9 * size, 0.0, p)
            texts = {NODE: str(s.node), FE: "" if s.fe is None else str(s.fe),
                     **{X + k: "" if np.isnan(p[k]) else f"{p[k]:.6g}" for k in range(3)}}
            for c, text in texts.items():
                it = QTableWidgetItem(text)
                it.setTextAlignment(Qt.AlignCenter)
                t.setItem(r, c, it)
            it = QTableWidgetItem()
            it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable
                        | (Qt.ItemIsUserCheckable if s.frame in fe.FRAMES[:3] else Qt.NoItemFlags))
            if s.frame in fe.FRAMES[:3]:
                it.setCheckState(Qt.Checked if s.flip else Qt.Unchecked)
            t.setItem(r, FLIP, it)
            box = t.cellWidget(r, AXES)
            if box is None:
                box = QComboBox()
                box.addItems(fe.FRAMES)
                box.setItemText(len(fe.FRAMES) - 1, "Custom…")
                box.setFocusPolicy(Qt.StrongFocus)
                box.installEventFilter(t)
                box.activated.connect(lambda i, b=box: self._frame_chosen(b, i))
                t.setCellWidget(r, AXES, box)
            box.setCurrentIndex(fe.FRAMES.index(s.frame))
            if self._axes[r] is not None:
                box.setToolTip("<br>".join(f"Local {a} = ({', '.join(f'{v:.3f}' for v in self._axes[r][k])})"
                                           for k, a in enumerate("XYZ")))
            else:
                box.setToolTip("No surface normal here")
        if chosen and row < len(self.sensors):
            sel = t.selectionModel()
            sel.clearSelection()
            for r in chosen:
                if r < len(self.sensors):
                    sel.select(t.model().index(r, 0), sel.SelectionFlag.Select | sel.SelectionFlag.Rows)
        t.blockSignals(False)
        t.refresh()

    def _frame_chosen(self, box: QComboBox, i: int):
        r = next(r for r in range(self.t_sens.rowCount()) if self.t_sens.cellWidget(r, AXES) is box)
        s = self.sensors[r]
        if fe.FRAMES[i] == fe.CUSTOM:
            d = _AxesDialog(self, self._axes[r] if self._axes[r] is not None else np.eye(3), f"Axes of node {s.node}")
            if not d.exec():
                box.setCurrentIndex(fe.FRAMES.index(s.frame))
                return
            s.axes = d.axes.tolist()
        s.frame = fe.FRAMES[i]
        self._everything()

    def _sensor_edited(self, it: QTableWidgetItem):
        s, c, text = self.sensors[it.row()], it.column(), it.text().strip()
        new = False
        try:
            if c == NODE:
                n = int(text)
                other = next((q for q in self.sensors if q.node == n and q is not s), None)
                if other is not None:
                    other.node = s.node
                s.node = n
            elif c == FE:
                if text and self.model.index(int(text)) >= 0:
                    s.fe = int(text)
                elif not text:
                    s.fe = None
            elif c == FLIP:
                s.flip = it.checkState() == Qt.Checked
            elif c >= X:
                p = self._pos[it.row()].copy()
                new = bool(np.isnan(p).all())
                p[c - X] = float(text.replace(",", "."))
                s.xyz, s.fe = tuple(float(v) for v in np.nan_to_num(p)), None
                if self.model is not None:
                    self._snap(s)
        except ValueError:
            pass                                        # the old value comes back
        QTimer.singleShot(0, lambda: self._after_edit(new))     # the cell editor is still open now

    def _after_edit(self, new: bool):
        self._everything()
        if new and self.model is None:
            self._bounds()

    def _chosen(self) -> List[int]:
        rows = self.t_sens.chosen()
        return rows if len(rows) > 1 else list(range(len(self.sensors)))

    def _set_frames(self, name: str):
        for r in self._chosen():
            self.sensors[r].frame = name
        self._everything()

    def _flip(self):
        for r in self._chosen():
            self.sensors[r].flip = not self.sensors[r].flip
        self._everything()

    # undo
    def _record(self):
        if self.view is None or not self.view.dragging:         # a drag is one step
            key = [(s.node, s.fe, s.xyz, s.frame, s.flip, str(s.axes)) for s in self.sensors if self._placed(s)]
            text = (self.lines.text(), self.faces.text(), self.inputs.text())
            self.history.record((key, *text), ([replace(s) for s in self.sensors], *text))
        self.t_sens.set_history(self.history)

    def _undo(self, back: bool):
        state = self.history.step(back)
        if state is None:
            return
        self.t_sens.a_click.setChecked(False)
        self.t_sens.clearSelection()
        self._trace = []
        self.lines.setText(state[1])
        self.faces.setText(state[2])
        self.inputs.setText(state[3])
        self._set_sensors([replace(s) for s in state[0]])

    def _forget(self):
        """Another model: nothing to go back to."""
        self.history.clear()
        self._record()

    # selecting and moving in the 3-D view
    def _grabbed(self, k: int):
        if not self.t_sens.a_click.isChecked():
            self.t_sens.grabbed(int(self._handles[k]))

    def _tapped(self, k: int):
        r = int(self._handles[k])
        if self.t_sens.a_click.isChecked():
            self.t_sens.tapped(r)
        elif self.b_pick.isChecked():
            self._remove_sensors([r])
        elif self.b_input.isChecked():
            self._ask_input(self.sensors[r])

    def _moved(self, k: int):
        rows, n = self.t_sens.chosen(), int(self.model.ids[self._pick_index[k]])
        if len(rows) == 1 and not any(s.fe == n for s in self.sensors):
            s = self.sensors[rows[0]]
            s.fe, s.xyz = n, None
            self._everything()

    # order
    def _order_mode(self, on: bool):
        """Number the sensors by clicking on them."""
        if on:
            self.b_pick.setChecked(False)
            self.b_input.setChecked(False)
            self._draw_off()
            self._show(GEOMETRY)
            if self.view is not None:
                self.view.setFocus()                    # for Esc and Backspace
        self._draw()

    def _relabel(self, new: Dict[int, Optional[int]]):
        """Lines and faces after a change of the node numbers; None: the node is gone."""
        self._trace = []
        for edit in (self.lines, self.faces):
            try:
                chains = fe.parse_chains(edit.text())
            except ValueError:
                continue                                # shown below the tables
            out = []
            for c in chains:
                closed = len(c) > 3 and c[0] == c[-1]
                d = [n for n in (new.get(x, x) for x in (c[:-1] if closed else c)) if n is not None]
                if closed and len(d) > 2:
                    d.append(d[0])
                if len(d) > 1:
                    out.append(d)
            if out != chains:
                edit.setText(fe.format_chains(out))
        try:
            old = fe.parse_inputs(self.inputs.text())
        except ValueError:
            return
        out = [(new.get(n, n), d) for n, d in old if new.get(n, n) is not None]
        if out != old:
            self.inputs.setText(fe.format_inputs(out))

    def _close_gaps(self):
        new = {s.node: k + 1 for k, s in enumerate(self.sensors)}
        for s in self.sensors:
            s.node = new[s.node]
        self._relabel(new)
        self._everything(fill=True)

    def _renumber(self, order: List[int], rows: Sequence[int] = ()):
        """Give the numbers of these rows, ascending, in the new order."""
        for r, n in zip(order, sorted(self.sensors[r].node for r in order)):
            self.sensors[r].node = n
        self._everything()
        self.t_sens.select(rows)

    def _remove_sensors(self, rows: Sequence[int]):
        """The test nodes among them stay in the list, without a place."""
        gone = {self.sensors[r].node: None for r in rows}
        q = self._modes()
        for p in q["points"] if q is not None else ():
            gone.pop(int(p["node"]), None)
        self.t_sens.clearSelection()
        self._relabel(gone)
        self._set_sensors([s for r, s in enumerate(self.sensors) if r not in rows])

    def _loop(self):
        n = sorted(s.node for s in self.sensors if self._placed(s))
        if len(n) > 1:
            self.lines.setText("-".join(map(str, n + n[:1] if len(n) > 2 else n)))
            self._everything()

    def _pick_mode(self, on: bool):
        if on:
            self._draw_off()
            self.b_input.setChecked(False)
            self.t_sens.a_click.setChecked(False)
            self._show(GEOMETRY)
        self._draw()

    def _draw_off(self):
        for b in (self.b_line, self.b_face):
            b.setChecked(False)

    def _draw_mode(self, button: QPushButton, on: bool):
        """Draw lines or faces by clicking on the test nodes."""
        self._trace = []
        if on:
            self.t_sens.a_click.setChecked(False)
            for b in (self.b_pick, self.b_input, self.b_line, self.b_face):
                if b is not button:
                    b.setChecked(False)
            self._show(GEOMETRY)
            if self.view is not None:
                self.view.setFocus()                    # for Esc and Backspace
        self._draw()

    def _chains_typed(self):
        self._trace = []
        self._everything()

    def _trace_changed(self, chains: List[List[int]], trace: List[int]):
        """chains: the finished ones. A line is part of the text from its second node on, a face when closed."""
        self._trace = trace
        edit = self.lines if self.b_line.isChecked() else self.faces
        edit.setText(fe.format_chains(chains + ([trace] if self.b_line.isChecked() and len(trace) > 1 else [])))
        self._everything()

    def _finished(self) -> Optional[List[List[int]]]:
        """The chains in the text field without the one being drawn; None if the text has an error."""
        line = self.b_line.isChecked()
        try:
            c = fe.parse_chains((self.lines if line else self.faces).text())
        except ValueError:                              # shown below the tables; do not overwrite the text
            return None
        return c[:-1] if line and len(self._trace) > 1 and c and c[-1] == self._trace else c

    def _node_clicked(self, n: int):
        t, chains = self._trace, self._finished()
        if chains is None:
            return
        if not t:
            self._trace_changed(chains, [n])
        elif self.b_face.isChecked():
            if n == t[0] and len(t) > 2:
                self._trace_changed(chains + [t], [])
            elif n not in t:
                self._trace_changed(chains, t + [n])
        elif n == t[-1]:
            self._end_trace()
        else:
            rest = fe.cut(chains + [t], t[-1], n)
            if rest is not None:                        # there was this line: remove it
                self._trace_changed(rest, [n])
            elif n == t[0]:                             # a closed loop
                self._trace_changed(chains + [t + [n]], [])
            else:
                self._trace_changed(chains, t + [n])

    def _end_trace(self):
        """Finish the line; if none is started, stop drawing."""
        if self.t_sens.a_click.isChecked():
            self.t_sens.a_click.setChecked(False)
            return
        t, chains = self._trace, self._finished()
        if not t or chains is None:
            self._draw_off()
        else:
            least = 2 if self.b_line.isChecked() else 3
            self._trace_changed(chains + ([t] if len(t) >= least else []), [])

    def _undo_trace(self):
        if self.t_sens.a_click.isChecked():
            self.t_sens.untap()
            return
        chains = self._finished()
        if self._trace and chains is not None:
            self._trace_changed(chains, self._trace[:-1])

    def _view_clicked(self, k: int):
        if self.b_line.isChecked() or self.b_face.isChecked():
            self._node_clicked(self.sensors[self._pick_index[k]].node)
        else:
            self._mesh_clicked(k)

    def _mesh_clicked(self, k: int):
        if self.model is None:
            return
        n = int(self.model.ids[self._pick_index[k]])
        if self.b_input.isChecked():                    # a new node; it gets its place with the direction
            self._ask_input(next((s for s in self.sensors if s.fe == n), None)
                            or fe.Sensor(max((q.node for q in self.sensors), default=0) + 1, n, frame=fe.NORMAL_X))
            return
        if not self.b_pick.isChecked():
            return
        if not any(s.fe == n for s in self.sensors):
            self._place([n])

    # ------------------------------------------------------------------ inputs
    def _input_mode(self, on: bool):
        if on:
            self.b_pick.setChecked(False)
            self._draw_off()
            self.t_sens.a_click.setChecked(False)
            self._show(GEOMETRY)
        self._draw()

    def _ask_input(self, s: fe.Sensor):
        """Menu with the directions of the force at a test node."""
        try:
            now = fe.parse_inputs(self.inputs.text())
        except ValueError:                              # shown below the tables; do not overwrite the text
            return
        m = QMenu(self)
        m.setAttribute(Qt.WA_DeleteOnClose)
        m.addSection(f"Force at node {s.node}, local axes")
        for a in ("-X", "+X", "-Y", "+Y", "-Z", "+Z"):
            x = m.addAction(a.replace("-", "−"), lambda a=a: self._set_input(s, a))
            x.setCheckable(True)
            x.setChecked((s.node, a) in now)
        if any(n == s.node for n, _ in now):
            m.addSeparator()
            m.addAction("Remove input", lambda: self._set_input(s, None))
        m.popup(QCursor.pos())

    def _set_input(self, s: fe.Sensor, direction: Optional[str]):
        now = [x for x in fe.parse_inputs(self.inputs.text()) if x[0] != s.node]
        if direction is not None:
            now.append((s.node, direction))
            if s not in self.sensors:
                self.sensors.append(s)
        self.inputs.setText(fe.format_inputs(now))
        self._everything()

    def _references(self) -> List[tuple]:
        """Inputs according to the labels of the measurement."""
        q = self.saved if self.saved is not None else self.source.data
        refs = (q.get("references", []) if isinstance(q, dict) else q.references) if q is not None else []
        out = [(int(r["node"]), ("-" if r["direction"][0] == "-" else "+") + r["direction"][-1]) for r in refs
               if str(r.get("direction", ""))[-1:] in tuple("XYZ")]
        return list(dict.fromkeys(out))

    def _find_inputs(self) -> str:
        """self._inputs: [(row of the sensor, global unit vector)], to show and save. self._forces: the same, but also
        with many references, like the points of a roving hammer. Returns what is wrong."""
        self._inputs, lost, bare = [], [], []
        self._forces = []
        refs = self._references()
        few = len(refs) <= 3
        self.inputs.setPlaceholderText("1-X, 5+Z" if not refs else f"{fe.format_inputs(refs)} (measured)" if few else
                                       f"{len(refs)} references (measured)")
        try:
            wanted = fe.parse_inputs(self.inputs.text())
        except ValueError as e:
            return f" {e}"
        at = {s.node: k for k, s in enumerate(self.sensors) if self._placed(s)}
        for n, d in wanted or refs:
            k = at.get(n)
            v = None if k is None else fe.input_axis(d, self._axes[k])
            if v is not None:
                self._forces.append((k, v))
            elif wanted:
                (lost if k is None else bare).append(n)
        if wanted or few:
            self._inputs = self._forces
        return (f" Input at node {', '.join(map(str, lost))} without a place." if lost else "") + \
            (f" Input at node {', '.join(map(str, bare))} without local axes." if bare else "")

    # ------------------------------------------------------------------ node lists
    def entries(self) -> List[nodelist.Entry]:
        def place(k):
            s = self.sensors[k]
            return s.fe if self.model is not None else None, tuple(self._pos[k].tolist())
        out = []
        for k, s in enumerate(self.sensors):
            if self._placed(s):
                axes = s.frame + (", flipped" if s.flip else "") if s.frame != fe.CUSTOM else \
                    "Custom: " + " ".join(f"{x:.9g}" for x in np.ravel(self._axes[k]))
                out.append(nodelist.Entry(nodelist.SENSOR, s.node, *place(k), local_axes=axes))
        for j, (k, v) in enumerate(self._inputs):
            n = self._normals[self._rows[k]] if self.model is not None and self._rows[k] >= 0 else np.zeros(3)
            name = next((("-" if s < 0 else "") + a for a, e in zip(("Normal", "X", "Y", "Z"), (n, *np.eye(3)))
                         for s in (1, -1) if s * (e @ v) > 0.9999), "Custom")
            out.append(nodelist.Entry(nodelist.INPUT, j + 1, *place(k), name, tuple((v + 0.0).tolist())))
        return out

    def _save_list(self):
        base = os.path.splitext(self.model.path)[0] if self.model is not None else os.path.join(self._dir(), "test")
        p, _ = QFileDialog.getSaveFileName(self, "Save node list", base + "_nodes.csv", "CSV (*.csv)")
        if p:
            self._try(lambda: nodelist.save(p if p.lower().endswith(".csv") else p + ".csv", self.entries()))

    def _browse_list(self):
        p, _ = QFileDialog.getOpenFileName(self, "Load node list", self._dir(), "Node list (*.csv *.txt);;All files (*)")
        if p:
            self.load_list(p)

    def load_list(self, path: str):
        try:
            found = nodelist.load(path)
            if self.model is None and all(e.xyz is None for e in found):
                raise ValueError("It has only FE node numbers. Open the FE result first.")
            self.take_list(found)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Load node list", f"{os.path.basename(path)} could not be read.\n\n{e}")

    def take_list(self, entries: Sequence[nodelist.Entry], clear: bool = False):
        """Sensors and inputs of a file or of the placement tab, instead of the ones here (Undo brings them back).
        A list without sensors only sets the inputs. clear: remove the lines."""
        m, lost, moved = self.model, 0, 0.0
        size = m.size if m is not None else 1.0
        sensors, inputs, forces = [], [], []            # inputs: (sensor, entry)
        fresh = any(e.kind == nodelist.SENSOR for e in entries)
        if not fresh:
            sensors = [replace(s) for s in self.sensors]
        for e in sorted(entries, key=lambda e: e.kind == nodelist.INPUT):
            node, xyz = None, e.xyz
            if m is not None:
                k, d = nodelist.locate(e, m)
                if k < 0:
                    lost += 1
                    continue
                node, xyz, moved = int(m.ids[k]), None, max(moved, d)
            elif xyz is None:
                lost += 1
                continue
            new = fe.Sensor(e.number, node, xyz, fe.NORMAL_X if m is not None and (
                e.direction.endswith("Normal") or not (e.direction or e.local_axes)) else fe.GLOBAL)
            frame, _, rest = e.local_axes.partition(":")
            name, _, flip = frame.partition(",")
            if name in fe.FRAMES[:-1]:
                new.frame, new.flip = name, "flipped" in flip
            elif name == "Custom":
                try:
                    a = np.array([float(x) for x in rest.split()]).reshape(3, 3)
                    if np.allclose(a @ a.T, np.eye(3), atol=1e-3):
                        new.frame, new.axes = fe.CUSTOM, a.tolist()
                except ValueError:
                    pass
            if e.kind == nodelist.INPUT:
                old = next((s for s in sensors if self._placed(s) and s.fe == node and (
                    xyz is None or np.allclose(s.xyz, xyz, atol=1e-6 * (np.abs(xyz).max() or 1)))), None)
                if old is None:
                    new.node = max((s.node for s in sensors), default=0) + 1
                    sensors.append(new)
                inputs.append((old or new, e))
            else:
                if any(s.node == new.node for s in sensors):
                    new.node = max(s.node for s in sensors) + 1
                sensors.append(new)
        if not sensors:
            raise ValueError("None of these nodes is in this FE model.")
        self.t_sens.clearSelection()
        self.t_sens.a_click.setChecked(False)
        self._trace = []
        if clear:
            self.lines.setText("")
        normals = m.surface.normals(m.points) if m is not None else None
        for s, e in inputs:
            normal = normals[m.index(s.fe)] if m is not None else None
            v = np.array(e.vector) if e.vector and any(e.vector) else None
            if v is None and e.direction:
                a = e.direction.lstrip("-")
                v = normal if a == "Normal" else np.eye(3)["XYZ".index(a)] if a in tuple("XYZ") else None
                v = -v if v is not None and e.direction[0] == "-" else v
            if v is None or not np.linalg.norm(v) > 0:
                forces.append((s.node, "-X"))
            else:
                forces.append((s.node, fe.name_input(v / np.linalg.norm(v), fe.sensor_axes(s, normal))))
        if fresh or forces:
            self.inputs.setText(fe.format_inputs(forces))
        self._set_sensors(sensors)
        if lost or moved > 1e-3 * size:
            self._geometry_note += (f" {lost} node(s) of the list are not in this model." if lost else "") + (
                f" Moved to the nearest FE node, by up to {moved:.3g}." if moved > 1e-3 * size else "")
            self._show_notes()
        if m is None:
            self._bounds()
        self._show(GEOMETRY)

    # ------------------------------------------------------------------ calculation
    def _everything(self, *_, fill: bool = False):
        """Positions, axes, measured directions, expansion; then all displays. fill: add the test nodes that
        have no row yet and drop empty rows that are not in the test."""
        q = self._modes()
        if fill and q is not None:
            want = sorted({int(p["node"]) for p in q["points"] if fe.is_displacement(p)})
            self.sensors = [s for s in self.sensors if self._placed(s) or s.node in want]
            have = {s.node for s in self.sensors}
            self.sensors += [fe.Sensor(n, frame=self._new_frame()) for n in want if n not in have]
        self.sensors.sort(key=lambda s: s.node)
        self._record()
        m, note = self.model, ""
        self._pos = np.full((len(self.sensors), 3), np.nan)
        rows = {}                                       # sensor -> node of the mesh
        for k, s in enumerate(self.sensors):
            if s.fe is not None and m is not None:
                i = m.index(s.fe)
                if i < 0:
                    s.fe = None
                else:
                    self._pos[k], rows[k] = m.points[i], i
            elif s.xyz is not None:
                self._pos[k] = s.xyz
        at = {s.node: k for k, s in enumerate(self.sensors) if self._placed(s)}

        def chains(edit: QLineEdit, least: int) -> List[List[int]]:
            nonlocal note
            try:
                c = fe.parse_chains(edit.text())
            except ValueError as e:
                note += f" {e}"
                return []
            unknown = sorted({n for x in c for n in x if n not in at})
            if unknown:
                note += f" Node{'s' if len(unknown) > 1 else ''} {', '.join(map(str, unknown[:8]))} without a place."
            c = [[at[n] for n in x if n in at] for x in c]
            return [x for x in c if len(x) >= least]
        self._lines = np.array([p for c in chains(self.lines, 2) for p in zip(c, c[1:])], int).reshape(-1, 2)
        self.face_row.setVisible(m is None)
        if m is not None:
            self._normals = m.surface.normals(m.points)
            normal = [self._normals[rows[k]] if k in rows else None for k in range(len(self.sensors))]
            self._surface = None
        else:
            f = [x[:-1] if x[0] == x[-1] else x for x in chains(self.faces, 3)]
            p = np.nan_to_num(self._pos)
            self._surface = fe.polygon_surface(p, [x for x in f if len(x) > 2])
            normal = list(self._surface.normals(p))
        self._axes = [fe.sensor_axes(s, normal[k]) if self._placed(s) else None for k, s in enumerate(self.sensors)]
        lost = [s.node for k, s in enumerate(self.sensors) if self._placed(s) and self._axes[k] is None]
        if lost:
            note += (f" No surface normal at node{'s' if len(lost) > 1 else ''} {', '.join(map(str, lost[:8]))}: "
                     + ("choose global or custom axes." if m is not None else "type faces, or choose global or custom axes."))
        self._rows = np.array([rows.get(k, -1) for k in range(len(self.sensors))], int)
        note += self._find_inputs()
        self._geometry_note = note
        self.test = None
        if q is not None and len(q["f"]):
            self.test = fe.test_dofs(q["points"], q["shapes"], q["f"], q["zeta"], self.sensors, self._axes)
        self._fill_sensors()
        self._expand()

    def _expand(self):
        """SEREP with the chosen basis."""
        m, t = self.model, self.test
        self.exp = self._mac = None
        has_fe = m is not None and m.phi is not None
        n_dof = 0 if t is None else len(t.sensor)
        if has_fe and self._auto:
            self.basis = fe.default_basis(m.freqs, n_dof) if n_dof else []
        elif not has_fe:
            self.basis = []
        self._expand_note = ""
        if has_fe and n_dof and self.basis:
            self.exp = fe.serep(m.phi, self.basis, self._rows[t.sensor], t)
            self._expand_note = self.exp.note
            self._mac = self.exp.mac(self._gram)
        self._fill_modes()
        self._show_notes()
        self._draw_mac()
        self._draw()

    def _excitation(self) -> Optional[np.ndarray]:
        """How well the inputs excite every FE mode, as in the placement tab; None without an input on the model."""
        m = self.model
        at = [(int(self._rows[k]), v) for k, v in self._forces if self._rows[k] >= 0]
        if m is None or m.phi is None or not at:
            return None
        if self._peak[0] is not m.phi:
            use = np.flatnonzero(m.on_surface) if m.on_surface.any() else np.arange(len(m.points))
            self._peak = (m.phi, placement.peaks(m.phi, use))
        drives = [placement.Drive(n, "Custom", tuple(v)) for n, v in at]
        return placement.excitation(m.phi, self._peak[1], drives, self._normals).max(axis=0)

    def _set_basis(self, modes):
        if self.model is None:
            return
        self._auto = modes is None
        if modes is not None:
            self.basis = sorted(modes)
        self._expand()

    def _basis_typed(self):
        if self.model is None or self.e_basis.text().replace("–", "-") == fe.format_modes(self.basis).replace("–", "-"):
            return
        try:
            self._set_basis(fe.parse_modes(self.e_basis.text(), len(self.model.freqs)))
        except ValueError as e:
            self.note.setText(f"<span style='color:{C.red}'>{e}</span>")
            self.note.show()

    def _basis_ticked(self, it: QTableWidgetItem):
        if it.column() == 0:
            self._set_basis([r for r in range(self.t_fe.rowCount()) if self.t_fe.item(r, 0).checkState() == Qt.Checked])

    # ------------------------------------------------------------------ tables and notes
    def _fill_modes(self):
        t, m, x = self.t_test, self.model, self.exp
        n = 0 if self.test is None else len(self.test.f)
        has_fe = m is not None and m.phi is not None

        def fill(table, count, cells, tick=None):
            row = max(0, min(table.currentRow(), count - 1))
            table.blockSignals(True)
            table.setRowCount(count)
            for r in range(count):
                for c, text in enumerate(cells(r)):
                    it = QTableWidgetItem(text)
                    it.setTextAlignment(Qt.AlignCenter)
                    if c == 0 and tick is not None:
                        it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                        it.setCheckState(Qt.Checked if r in tick else Qt.Unchecked)
                    table.setItem(r, c, it)
            if count:
                with keep_scroll(table):
                    table.setCurrentCell(row, 1)
                    table.selectRow(row)
            table.blockSignals(False)

        def test_row(r):
            out = [str(r + 1), f"{self.test.f[r]:.2f}"]
            if x is not None:
                b = int(np.argmax(self._mac[r]))
                out += [f"{x.match[r]:.2f}", str(b + 1), f"{self._mac[r, b]:.2f}"]
            return out + [""] * (5 - len(out))
        fill(t, n, test_row)
        for c in (2, 3, 4):
            t.setColumnHidden(c, not has_fe)
        e = self._excited = self._excitation()

        def fe_row(r):
            return (str(r + 1), f"{m.freqs[r] + 0.0:.2f}".replace("-0.00", "0.00"),
                    "" if e is None else f"{100 * e[r]:.0f} %")
        fill(self.t_fe, len(m.freqs) if has_fe else 0, fe_row, set(self.basis))
        self.t_fe.setColumnHidden(2, e is None)
        for a in self.a_excited:
            a.setEnabled(e is not None)
        if e is not None:
            self.t_fe.blockSignals(True)
            for r in np.flatnonzero(e < placement.WEAK):
                self.t_fe.item(int(r), 2).setForeground(QColor(C.red if r in self.basis else C.gray))
            self.t_fe.blockSignals(False)
            n_in, measured = len(self._forces), not self.inputs.text().strip()
            self.t_fe.horizontalHeaderItem(2).setToolTip(
                f"How well {'the input excites' if n_in == 1 else f'the best of the {n_in} inputs excites'} the mode: its "
                "motion there along the force,\nin percent of its largest motion. Below "
                f"{100 * placement.WEAK:.0f} % the test hardly contains the mode: rather leave it out of the basis.\n"
                + ("Inputs: the references of the measurement." if measured else "Inputs: as given above."))
        self.e_basis.setText(fe.format_modes(self.basis))
        self.fe_modes.setVisible(has_fe)
        self._enable()

    def _enable(self):
        m, t = self.model, self.test
        shapes = t is not None and len(t.sensor) > 0
        for k, on in ((TEST, shapes), (EXPANDED, self.exp is not None), (OVERLAY, self.exp is not None),
                      (FEM, m is not None and m.phi is not None)):
            self.display.button(k).setEnabled(on)
        if not self.display.checkedButton().isEnabled():
            self.display.button(TEST if shapes else GEOMETRY).setChecked(True)
        placed = sum(self._placed(s) for s in self.sensors)
        for b, least in ((self.b_line, 2), (self.b_face, 3)):
            b.setEnabled(self.view is not None and placed >= least)
        self.b_pick.setEnabled(m is not None)
        self.b_input.setEnabled(self.view is not None and (m is not None or placed > 0))
        if not self.b_input.isEnabled():
            self.b_input.setChecked(False)
        self.a_list.setEnabled(placed > 0)
        if m is None:
            self.b_pick.setChecked(False)
        for a in (self.a_modes, self.a_close):
            a.setEnabled(m is not None)
        self.a_as_mesh.setEnabled(m is not None and not m.solid)
        self.a_live.setEnabled(self.saved is not None)
        self.a_exp.setEnabled(self.exp is not None)
        self.a_test.setEnabled(shapes)
        self.b_play.setEnabled(self.display.checkedId() != GEOMETRY)

    def _show_notes(self):
        m, t = self.model, self.test
        if m is None:
            self.fe_info.setText("No FE model: type the coordinates of the test nodes below.")
        else:
            kind = "surface of a solid" if m.kept is not None else "solid mesh" if m.solid else "shell mesh" \
                if len(m.surface.tris) else "mesh"
            modes = f"{len(m.freqs)} modes" if m.phi is not None else "no mode shapes (More → Add FE modes…)"
            self.fe_info.setText(f"<b>{os.path.basename(m.path)}</b> · {kind}, {len(m.points):,} nodes · {modes}. {m.note}")
        q = self._modes()
        where = "Modes of tab 5" if self.saved is None else os.path.basename(self.saved["path"])
        if q is None or t is None:
            text = "<b>Modes</b> · none yet: pick poles in tab 5, or open saved modes (More)."
        else:
            text = f"<b>{where}</b> · {len(t.f)} modes, {len(t.sensor)} measured directions placed"
            if t.missing:
                text += (f". <span style='color:{C.orange}'>Without a place: node{'s' if len(t.missing) > 1 else ''} "
                         f"{', '.join(map(str, t.missing[:12]))}{'…' if len(t.missing) > 12 else ''}</span>")
        self.test_info.setText(text)
        note = f"{self._geometry_note} {self._expand_note}".strip()
        self.note.setText(f"<span style='color:{C.orange}'>{note}</span>")
        self.note.setVisible(bool(note))

    def _test_selected(self):
        if self.display.checkedId() in (GEOMETRY, FEM):
            self._show(OVERLAY if self.exp is not None else TEST)
        else:
            self._draw()

    def _fe_selected(self):
        if self.display.checkedId() != FEM and self.t_fe.hasFocus():
            self._show(FEM)
        else:
            self._draw()

    # ------------------------------------------------------------------ MAC
    def _draw_mac(self, *_):
        t, m = self.test, self.model
        has_fe = m is not None and m.phi is not None
        kind = self.mac_kind.currentIndex() if has_fe else 2
        self.mac_kind.setVisible(has_fe)
        a = None
        if t is not None and len(t.sensor):
            if kind == 0:
                a = self._mac
            elif kind == 1 and has_fe:
                a = fe.mac(t.phi, fe.at_dofs(m.phi, self._rows[t.sensor], t.direction))
            elif kind == 2:
                a = fe.mac(t.phi, t.phi)
        self.mac_box.setVisible(self.b_mac.isChecked() and t is not None and len(t.sensor) > 0)
        for x in self.mac_text:
            self.p_mac.removeItem(x)
        self.mac_text = []
        self._mac_test = kind == 2
        self.p_mac.setVisible(a is not None)
        self._mac_shown = a
        if a is None:
            return
        cmap = pg.colormap.get("viridis")
        self.mac_img.setImage(a, levels=(0, 1))
        self.mac_img.setLookupTable(cmap.getLookupTable(nPts=256))
        self.mac_img.setRect(0.5, 0.5, a.shape[1], a.shape[0])
        self.p_mac.setXRange(0.5, a.shape[1] + 0.5, padding=0)
        self.p_mac.setYRange(0.5, a.shape[0] + 0.5, padding=0)
        cols = t.f if kind == 2 else m.freqs
        self.p_mac.setLabel("bottom", "Test mode" if kind == 2 else "FE mode")
        for ax, n, f in (("bottom", a.shape[1], cols), ("left", a.shape[0], t.f)):
            step = max(1, n // 14)
            self.p_mac.getAxis(ax).setTicks([[(k + 1, f"{k + 1}") for k in range(0, n, step)]])
        if a.size <= 150:
            for r, c in np.argwhere(a >= 0.1):
                x = pg.TextItem(f"{a[r, c]:.2f}".lstrip("0") if a[r, c] < 0.995 else "1", anchor=(0.5, 0.5),
                                color="#010101" if a[r, c] > 0.6 else "#fefefe")
                x.setPos(c + 1, r + 1)
                self.p_mac.addItem(x)
                self.mac_text.append(x)

    def _mac_clicked(self, ev):
        a = self._mac_shown
        if a is None:
            return
        p = self.p_mac.getPlotItem().vb.mapSceneToView(ev.scenePos())
        c, r = int(round(p.x())) - 1, int(round(p.y())) - 1
        if 0 <= r < a.shape[0] and 0 <= c < a.shape[1]:
            if not self._mac_test:
                self.t_fe.selectRow(c)
            self.t_test.selectRow(r)
            self._draw()

    # ------------------------------------------------------------------ 3-D view
    def _show(self, k: int):
        if self.display.button(k).isEnabled():
            self.display.button(k).setChecked(True)
            self._display_clicked(k)

    def _display_clicked(self, k: int):
        if k != GEOMETRY:
            self.b_pick.setChecked(False)
            self._draw_off()
        self.b_play.setEnabled(k != GEOMETRY)
        self._play()
        self._draw()

    def _play(self, *_):
        on = self.b_play.isChecked()
        self.b_play.setText("⏸ Pause" if on else "▶ Play")
        if self.view is not None:
            self.view.play(on and self.isVisible() and self.display.checkedId() != GEOMETRY)
            if not on:
                self.view.phase = 0.0

    def _look(self, key: Optional[str]):
        if self.view is not None:
            self.view.look(key) if key else self.view.fit()

    def _bounds(self):
        if self.view is not None:
            p = self.model.points if self.model is not None else self._pos[~np.isnan(self._pos).any(axis=1)]
            self.view.set_bounds(p)

    def _size(self) -> float:
        p = self.model.points if self.model is not None else self._pos[~np.isnan(self._pos).any(axis=1)]
        return (float(np.linalg.norm(np.ptp(p, axis=0))) if len(p) else 0.0) or 1.0

    def _draw(self, *_):
        v = self.view
        if v is None:
            return
        self._enable()
        k = self.display.checkedId()
        m, t = self.model, self.test
        r, j = max(0, self.t_test.currentRow()), max(0, self.t_fe.currentRow())
        size = self._size()
        v.clear()
        v.handles, v.pick_points = np.zeros((0, 3)), np.zeros((0, 3))
        at = np.flatnonzero(~np.isnan(self._pos).any(axis=1))
        pos = self._pos[at]
        points = m.points if m is not None else np.nan_to_num(self._pos)
        surf = m.surface if m is not None else self._surface
        mesh = sens = fit = None                        # displacements of the mesh and of the sensors
        title = ""
        if k in (TEST, OVERLAY) and t is not None:
            sens = t.vectors(len(self.sensors))[r]
        if k in (EXPANDED, OVERLAY) and self.exp is not None:
            mesh = self.exp.shape(m.phi, r)
            title = f"Test mode {r + 1} · {t.f[r]:.2f} Hz, expanded with FE modes {fe.format_modes(self.basis)}"
        elif k == TEST and t is not None:
            title = f"Test mode {r + 1} · {t.f[r]:.2f} Hz · ζ {100 * t.zeta[r]:.3f} %"
            mesh = sens if m is None else None
        elif k == FEM:
            mesh = m.phi[j]
            title = f"FE mode {j + 1} · {m.freqs[j]:.2f} Hz"
        if k == OVERLAY and self.exp is not None:
            q = fe.TestShapes(t.f[[r]], t.zeta[[r]], self.exp.fitted[:, [r]], t.sensor, t.direction, [])
            fit = q.vectors(len(self.sensors))[0]
            title += f"\nOrange: measured · blue: expansion in the measured directions · match {self.exp.match[r]:.2f}"
        big = max((float(np.linalg.norm(x, axis=1).max()) for x in (mesh, sens) if x is not None and len(x)), default=0)
        v.scale = 0.01 * self.amp.value() * size / big if big > 0 else 1.0
        v.text = title
        base = QColor("#59616a" if C.dark else "#c3ccd4")
        edge = QColor("#15171a" if C.dark else "#3b4652")

        drawing = k == GEOMETRY and (self.b_line.isChecked() or self.b_face.isChecked())

        if mesh is not None:
            mag = np.linalg.norm(mesh, axis=1)
            color = pg.colormap.get("viridis").map(mag / (mag.max() or 1), mode="float")
        if surf is not None and len(surf.tris):
            i = surf.tris.ravel()
            if mesh is None:
                v.set_layer("surface", TRIANGLES, points[i], base, alpha=0.35 if k == TEST or drawing else 1.0)
            else:
                v.set_layer("surface", TRIANGLES, points[i], color[i], mesh[i])
        still = mesh is None and (k == TEST or drawing)
        for name, pairs in (("edges", surf.edges if surf is not None and self.edges.isChecked() else None),
                            ("beams", m.lines if m is not None else None)):
            if pairs is not None and len(pairs):
                i = pairs.ravel()
                v.set_layer(name, LINES, points[i], edge, None if mesh is None else mesh[i],
                            size=1.0 if name == "edges" else 2.0, alpha=(0.12 if still else 0.4) if name == "edges" else 1.0,
                            pull=1e-4)
        if len(self._lines):
            i = self._lines.ravel()
            if sens is not None:
                v.set_layer("rest", LINES, self._pos[i], C.gray, alpha=0.5, pull=1e-4)
            move = sens
            if sens is None and mesh is not None:       # expanded or FE shape: the lines go with the mesh
                move = np.where((self._rows >= 0)[:, None], mesh[self._rows], 0)
            v.set_layer("lines", LINES, self._pos[i], C.orange if sens is not None else C.ink if move is None else C.red,
                        None if move is None else move[i], size=2.0 if move is None else 3.0,
                        pull=2e-4 if m is None else 0.012)      # straight lines cut through a curved surface
        if len(at) and k != FEM and k != EXPANDED:
            d = None if sens is None else sens[at]
            rows = self.t_sens.chosen() if k == GEOMETRY else ()
            done = self.t_sens.numbered() if k == GEOMETRY else ()
            col = np.array([QColor(C.ok if i in done else C.red if i in rows else C.orange).getRgbF() for i in at])
            v.set_layer("sensors", POINTS, pos, col, d, size=10, pull=6e-4)
            if d is not None:                           # measured displacement as a line from the rest position
                stick, move = np.repeat(pos, 2, axis=0), np.repeat(d, 2, axis=0)
                move[::2] = 0
                v.set_layer("sticks", LINES, stick, C.orange, move, size=2.0, pull=3e-4)
            if fit is not None:
                v.set_layer("fit", POINTS, pos, C.blue, fit[at], size=7, pull=8e-4)
            v.labels = [(self._pos[i], None if sens is None else sens[i], str(self.sensors[i].node), "red")
                        for i in at] if len(at) <= 300 else []
        if self._inputs:
            rows = np.array([r for r, _ in self._inputs])
            seg = []
            for r, d in self._inputs:
                normal = self._normals[self._rows[r]] if m is not None and self._rows[r] >= 0 else None
                seg.append(arrow(self._pos[r], d, normal, 0.16 * size))
            d = sens[rows] if sens is not None else np.where((self._rows[rows] >= 0)[:, None], mesh[self._rows[rows]], 0) \
                if mesh is not None else None
            v.set_layer("forces", LINES, np.concatenate(seg), C.blue, None if d is None else np.repeat(d, 10, axis=0),
                        size=4.0, pull=1.2e-3)
            v.labels = list(v.labels) + [(arrow_label(self._pos[rows[j]], g), None if d is None else d[j], f"F{j + 1}" if len(seg) > 1 else "F", "blue")
                                         for j, g in enumerate(seg)]
        if k == GEOMETRY:
            has = [i for i in at if self._axes[i] is not None]
            for a, name in enumerate(("red", "ok", "blue")):
                if has:
                    p = np.array([[self._pos[i], self._pos[i] + 0.07 * size * self._axes[i][a]] for i in has])
                    v.set_layer(f"axis{a}", LINES, p.reshape(-1, 3), getattr(C, name), size=2.0, pull=5e-4)
        ordering = k == GEOMETRY and self.t_sens.a_click.isChecked()
        if k == GEOMETRY and not drawing:
            self._handles, v.handles = at, pos
        if k == GEOMETRY and not drawing and not ordering and m is not None:       # sensors can be dragged on the mesh
            self._pick_index = np.flatnonzero(m.on_surface)
            new = np.full(len(points), -1)
            new[self._pick_index] = np.arange(len(self._pick_index))
            v.pick_points, v.pick_tris = points[self._pick_index], new[surf.tris]
            v.reach = 40.0
            v.setCursor(Qt.CrossCursor if self.b_pick.isChecked() or self.b_input.isChecked() else Qt.OpenHandCursor)
        if ordering:
            v.text = ("Click the sensor for the next number · Backspace: undo · "
                      "Esc or right-click: finish")
            v.setCursor(Qt.CrossCursor)
        elif k == GEOMETRY and self.b_pick.isChecked() and m is not None:
            free = min((s.node for s in self.sensors if not self._placed(s)),
                       default=max((s.node for s in self.sensors), default=0) + 1)
            v.text = f"Click on the mesh to place node {free}"
        elif k == GEOMETRY and self.b_input.isChecked():
            v.text = "Click where the shaker or hammer acts, then choose the direction"
        elif drawing:
            self._pick_index, v.reach = at, 25.0
            v.pick_points, v.pick_tris = pos, np.zeros((0, 3), int)      # the mesh is transparent meanwhile
            v.setCursor(Qt.CrossCursor)
            face = self.b_face.isChecked()
            where = {s.node: self._pos[i] for i, s in enumerate(self.sensors) if self._placed(s)}
            t = [where[n] for n in self._trace if n in where]
            if len(t) > 1:
                v.set_layer("trace", LINES, np.repeat(np.array(t), 2, axis=0)[1:-1], C.red, size=3.0, pull=4e-4)
            if not t:
                v.text = "Click the first corner of the surface" if face else "Click the node where the line starts"
            else:
                v.text = f"From node {self._trace[-1]}: click the next one · " + (
                    "click the first corner again to close" if face else "Esc or right-click ends the line") + \
                    " · Backspace takes back"
        elif k != GEOMETRY or m is None:
            v.setCursor(Qt.OpenHandCursor)
        v.drawing = drawing or ordering
        v.rubber = t[-1] if drawing and t else None
        v.setMouseTracking(v.rubber is not None)
        v.update()

    # ------------------------------------------------------------------ saving
    def _ask_full(self) -> Optional[bool]:
        """Expanded shapes of a solid: on the full model (True) or on the surface? None: cancelled."""
        m = self.model
        if not m.solid:
            return m.kept is None
        box = QMessageBox(QMessageBox.Question, "Save expanded shapes", "Save the expanded shapes on the full model?",
                          QMessageBox.Cancel, self.window())
        box.setInformativeText(
            f"Full model: all {m.n_file:,} nodes; .vtu files also get the volume elements"
            + (". The FE file is read again for this." if m.kept is not None else ".")
            + f"\nSurface only: {int(m.on_surface.sum()):,} nodes, a smaller file.")
        full = box.addButton("Full model", QMessageBox.YesRole)
        skin = box.addButton("Surface only", QMessageBox.NoRole)
        box.setDefaultButton(full if m.kept is None else skin)
        box.exec()
        return {full: True, skin: False}.get(box.clickedButton())

    def _save_shapes(self, what: str):
        full = self._ask_full() if what == "expanded" else False
        if full is None or self._job is not None:
            return
        base = os.path.splitext(self._dir() and self.model.path if self.model else "")[0]
        p, kind = QFileDialog.getSaveFileName(self, f"Save {what} shapes", f"{base}_{what}.vtu" if base else
                                              os.path.join(self._dir(), f"{what}_shapes.vtu"),
                                              "ParaView (*.vtu);;UFF 15, 82, 55 (*.uff)")
        if p:
            if not p.lower().endswith((".vtu", ".uff", ".unv")):
                p += ".uff" if "uff" in kind else ".vtu"
            if what == "expanded":
                m, e, t = self.model, self.exp, self.test
                self._run(lambda progress: fe.save_expanded(p, m, e, t.f, t.zeta, full, progress), lambda _: None, True)
            else:
                self._try(lambda: self.save_shapes(p, what))

    def save_shapes(self, path: str, what: str = "expanded", full: Optional[bool] = None):
        """full: expanded shapes on the whole mesh; None: as it was imported."""
        t, m = self.test, self.model
        if what == "expanded":
            fe.save_expanded(path, m, self.exp, t.f, t.zeta, m.kept is None if full is None else full)
            return
        at = np.flatnonzero(~np.isnan(self._pos).any(axis=1))
        new = np.full(len(self.sensors), -1)
        new[at] = np.arange(len(at))
        tris = self._surface.tris if self._surface is not None else np.zeros((0, 3), int)
        fe.save_shapes(path, self._pos[at], np.array([self.sensors[k].node for k in at]), new[tris], new[self._lines],
                       t.vectors(len(self.sensors))[:, at], t.f, t.zeta, "test nodes")

    def _save_picture(self):
        if self.view is None:
            return
        p, _ = QFileDialog.getSaveFileName(self, "Save picture", os.path.join(self._dir(), "mode_shape.png"), "PNG (*.png)")
        if p and not self.view.grab().save(p if p.lower().endswith(".png") else p + ".png"):
            QMessageBox.warning(self, "Save", "The picture could not be saved.")
