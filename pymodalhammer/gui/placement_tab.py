# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 The pymodalhammer authors
# This file is part of pymodalhammer; see the LICENSE file for the full GPL v3 terms. It comes from the
# companion program pymodalshaker (https://github.com/Nidish96/pymodalshaker).

"""Sensor Placement tab (tab 0, Tools menu): estimate good sensor places on an FE model before the test, look at
them, and move, add or delete them. The FE model is the one of the Mode Shapes tab. The methods are in
``placement.py``."""

from __future__ import annotations

import os
import re
from dataclasses import replace
from typing import List, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QPoint, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QFrame, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QMenu, QMessageBox, QPushButton,
                               QSlider, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from .. import fe, nodelist, placement
from ..placement import NORMAL, TRIAX, WEAK, Drive, Spot
from . import view3d
from .colors import C
from .modal_fit import _Cancelled, _FillButton, _Job
from .sensor_table import History, SensorTable, keep_scroll
from .widget_state import restore, values
from .view3d import LINES, POINTS, TRIANGLES, View3D, arrow, arrow_label

LIST_FILTER = "Node list (*.csv *.txt);;All files (*)"
NUM, NODE, DIR, KEEP, SHARE = range(5)                          # columns of the sensor table

HELP = """<p><b>Colour grid (AutoMAC)</b><br>Can your sensors tell two modes apart? Each cell compares two modes using only what
the sensors see: <b>1</b> (yellow) = they look the same, <b>0</b> (dark) = clearly different. The diagonal is each mode with
itself, always 1. <b>You want everything else dark.</b></p>
<p><b>Max. AutoMAC curve</b><br>The worst cell off the diagonal, for different numbers of sensors. Lower is better; where it
gets flat, more sensors hardly help. Red diamond: your sensors now. Dashed line: the number set on the left.</p>
<p><b>Colours on the model (benefit map)</b><br>Where one more sensor would help: yellow = most, dark = little. In the
<i>FE mode</i> display they show how much the mode moves instead. On the <i>Inputs</i> page they show the score: how well a
shaker or hammer there excites all modes to measure together (geometric mean of their motions). Dark places move little or
are near node lines of several modes. Modes that are hardly excited are listed below the inputs. The bar beside the model
gives the values. <i>Top 10 %</i> marks the best nodes in pink.</p>"""

TOP = 0.1                                                       # share of the nodes marked by "Top 10 %"
SCALE = ["0", "0.25", "0.5", "0.75", "1"]                       # labels of a relative colour bar


def percent(low: float, high: float) -> List[str]:
    """Labels of a colour bar from `low` to `high` (0…1) in percent."""
    n = 0 if high - low >= 0.1 else 1 if high - low >= 0.01 else 2
    return [f"{100 * x:.{n}f} %" for x in np.linspace(low, high, 5)]


class PlacementTab(QWidget):
    show_shapes = Signal()                              # the sensors were handed to the Mode Shapes tab

    def __init__(self, shapes, parent=None):
        """shapes: the Mode Shapes tab. It reads the FE files and holds the model for both."""
        super().__init__(parent)
        self.shapes = shapes
        self.model: Optional[fe.FEModel] = None
        self.spots: List[Spot] = []
        self.drives: List[Drive] = []                   # inputs: shaker or hammer
        self.target: List[int] = []                     # FE modes to measure
        self.excluded = np.zeros(0, bool)               # nodes that cannot carry a sensor
        self.quality: Optional[placement.Quality] = None
        self.plan: Optional[placement.Plan] = None
        self._phi = self._normals = None
        self._pick = np.zeros(0, int)
        self._note = ""
        self._job: Optional[_Job] = None
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self.view: Optional[View3D] = None
        self._camera: Optional[dict] = None             # of a workspace, until the view exists
        self.history = History()

        split = QSplitter(Qt.Horizontal)
        split.addWidget(self._build_left())
        split.addWidget(self._build_right())
        split.setStretchFactor(1, 1)
        split.setSizes([370, 1030])
        QVBoxLayout(self).addWidget(split)
        self.setAcceptDrops(True)
        self._tick_boxes()
        shapes.model_changed.connect(self._model_changed)
        shapes.loading.connect(self._loading)
        shapes.load_progress.connect(self.b_fe.set_progress)
        self._model_changed()

    # ------------------------------------------------------------------ construction
    @staticmethod
    def _row(*widgets) -> QHBoxLayout:
        h = QHBoxLayout()
        h.setSpacing(5)
        for w in widgets:
            h.addWidget(QLabel(w) if isinstance(w, str) else w)
        return h

    @staticmethod
    def _table(headers) -> QTableWidget:
        t = QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.verticalHeader().hide()
        t.verticalHeader().setDefaultSectionSize(24)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        return t

    def _build_left(self) -> QWidget:
        self.b_fe = _FillButton("Open FE result…")
        self.b_fe.setToolTip("Mesh and mode shapes from a MED file (.rmed, .med) of Code_Aster / Salome-Meca, or drop it "
                             "here.\nThe model is shared with tab 6.")
        self.b_fe.clicked.connect(lambda: self.shapes._browse_fe(self))
        self.b_modes = QPushButton("Add FE modes…")
        self.b_modes.setToolTip("Mode shapes of this mesh from another file")
        self.b_modes.clicked.connect(lambda: self.shapes._browse_modes(self))
        self.info = QLabel(wordWrap=True)

        self.t_modes = t = self._table(["FE", "f (Hz)", "Input"])
        t.setToolTip("Tick the modes the test has to measure")
        t.horizontalHeaderItem(2).setToolTip("How well the inputs excite the mode: its motion at the best input along the "
                                             "force,\nin percent of its largest motion. Near 0 the test will not see it.")
        t.setColumnHidden(2, True)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        t.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        t.itemChanged.connect(self._mode_ticked)
        t.itemSelectionChanged.connect(self._mode_selected)
        self.e_modes = QLineEdit()
        self.e_modes.setPlaceholderText("7-14")
        self.e_modes.editingFinished.connect(self._modes_typed)
        elastic = QPushButton("All elastic")
        elastic.clicked.connect(lambda: self._set_target(range(fe.rigid_body_modes(self.model.freqs),
                                                               len(self.model.freqs))))

        self.count = QSpinBox()
        self.count.setRange(1, 999)
        self.count.setToolTip("All sensors, the kept ones included. Fewer measured directions than modes cannot tell all\n"
                              "modes apart; about 1.5 times as many is a good start. The curve on the right shows what more would give.")
        self.count.valueChanged.connect(self._draw_curve)
        self.direction = QComboBox()
        self.direction.addItems(["Along the surface normal", "Global X", "Global Y", "Global Z", placement.BEST,
                                 "Triaxial"])
        self.direction.setToolTip("What the sensors measure. 'Best of X, Y, Z' chooses one axis for every place.")
        self.direction.currentIndexChanged.connect(lambda: self._draw())
        self.where = QComboBox()
        self.where.setToolTip("Where sensors can be mounted: the whole surface or a group of the FE model")
        self.where.currentIndexChanged.connect(lambda: self._draw())
        self.distance = QDoubleSpinBox(decimals=1, suffix=" % of size")
        self.distance.setRange(0, 50)
        self.distance.setValue(5)
        self.distance.setToolTip("Smallest distance between two sensors, in percent of the model size")
        self.method = QComboBox()
        self.method.addItems(list(placement.METHODS))
        for i, k in enumerate(placement.METHODS.values()):
            self.method.setItemData(i, placement.METHOD_TIPS[k], Qt.ToolTipRole)
        self.method.setToolTip("<br>".join(f"<b>{n}</b>: {placement.METHOD_TIPS[k]}" for n, k in placement.METHODS.items()))
        self.b_run = _FillButton("Estimate sensor locations", "QPushButton { padding: 6px; font-weight: bold } ",
                                 "QPushButton:enabled", filled=True)
        self.b_run.setToolTip("Sensors with a tick at 'Keep' stay; the others are placed anew. Click again to stop.")
        self.b_run.clicked.connect(self._estimate)

        self.t_spots = t = SensorTable(["No.", "FE node", "Measures", "Keep", "Weight"], self._places)
        for c, tip in ((NUM, "Drag a row to give the sensor another number"),
                       (NODE, "Type another node number, or drag the sensor on the model"),
                       (KEEP, "The estimation does not change this sensor. Ticked when you add or move it yourself."),
                       (SHARE, "How much depends on this sensor: 1 = the modes cannot be told apart without it, "
                               "near 0 = it adds little")):
            t.horizontalHeaderItem(c).setToolTip(tip)
        t.horizontalHeader().setSectionResizeMode(DIR, QHeaderView.Stretch)
        t.itemChanged.connect(self._spot_edited)
        t.itemSelectionChanged.connect(self._draw)
        t.remove.connect(self._delete)
        t.reordered.connect(self._reorder)
        t.undo.connect(self._undo)
        t.ordering.connect(self._order_mode)
        t.install(self)
        self.b_add = QPushButton("Add by click")
        self.b_add.setCheckable(True)
        self.b_add.setToolTip("Click on the model to add sensors")
        self.b_add.toggled.connect(lambda on: self._add_mode(on, self.b_add_in))
        self.b_not = QPushButton("Not here")
        self.b_not.setToolTip("Nothing can be mounted there: delete the selected sensors and keep the estimation away from\n"
                              "these places (within the smallest distance)")
        self.b_not.clicked.connect(self._exclude)
        self.b_allow = QPushButton()
        self.b_allow.setFlat(True)
        self.b_allow.setToolTip("Allow the excluded places again")
        self.b_allow.clicked.connect(self._allow)
        self._build_inputs()
        self.b_use = QPushButton("Use in tab 6 →")
        self.b_use.setToolTip("Take these sensors and inputs over as the test nodes of the Mode Shapes tab")
        self.b_use.clicked.connect(self._use)
        self.b_csv = QPushButton("💾 Save list…")
        self.b_csv.setToolTip("Sensors and inputs with node numbers, coordinates and directions as CSV")
        self.b_csv.clicked.connect(self._save)
        self.b_load = QPushButton("Load list…")
        self.b_load.setToolTip("A list saved here or in tab 6, or a text file with FE node numbers or with node, x, y, z.\n"
                               "You can also drop it on the tab.")
        self.b_load.clicked.connect(self._browse_list)
        self.note = QLabel(wordWrap=True)

        form = QFormLayout()
        form.setVerticalSpacing(5)
        form.addRow("Sensors", self.count)
        form.addRow("Measure", self.direction)
        form.addRow("Place on", self.where)
        form.addRow("Distance ≥", self.distance)
        form.addRow("Method", self.method)
        top = QWidget()
        v = QVBoxLayout(top)
        v.setContentsMargins(0, 0, 4, 0)
        v.addWidget(QLabel("<b>1 · FE model</b>"))
        v.addLayout(self._row(self.b_fe, self.b_modes))
        v.addWidget(self.info)
        v.addWidget(QLabel("<b>2 · Modes to measure</b>"))
        v.addWidget(self.t_modes, 1)
        v.addLayout(self._row(self.e_modes, elastic))
        low = QWidget()
        v = QVBoxLayout(low)
        v.setContentsMargins(0, 0, 4, 0)
        v.addWidget(QLabel("<b>3 · Estimate</b>"))
        v.addLayout(form)
        v.addWidget(self.b_run)
        v.addWidget(self.note)
        page = QWidget()
        q = QVBoxLayout(page)
        q.setContentsMargins(4, 4, 4, 4)
        q.addLayout(self.t_spots.heading("Adjust"))
        q.addWidget(self.t_spots, 1)
        q.addWidget(self.b_allow)
        q.addLayout(self._row(self.b_add, self.b_not))
        self.pages = QTabWidget()
        self.pages.addTab(page, "4 · Sensors")
        self.pages.addTab(self.inputs_page, "5 · Inputs")
        self.pages.currentChanged.connect(self._page_changed)
        v.addWidget(self.pages, 1)
        v.addLayout(self._row(self.b_use, self.b_load, self.b_csv))
        self._steps = (elastic, self.e_modes, self.t_modes, self.count, self.direction, self.where, self.distance,
                       self.method, self.b_run, self.b_add, self.b_add_in, self.b_load)
        s = QSplitter(Qt.Vertical)
        s.setChildrenCollapsible(False)
        s.addWidget(top)
        s.addWidget(low)
        s.setSizes([260, 520])
        s.setMinimumWidth(350)
        return s

    def _build_inputs(self):
        self.t_in = t = SensorTable(["No.", "FE node", "Force", "Score"], lambda: self.model.points[
            [d.node for d in self.drives]] if self.drives else np.zeros((0, 3)))
        for c, tip in ((NODE, "Type another node number, or drag the input on the model"),
                       (DIR, "Direction of the force. Normal: outwards, -Normal: into the part"),
                       (3, "How well this input alone excites the modes to measure: geometric mean of their motions at the input,\n"
                           "each in percent of its largest motion. Point at a value to see the weakest mode.")):
            t.horizontalHeaderItem(c).setToolTip(tip)
        t.horizontalHeader().setSectionResizeMode(DIR, QHeaderView.Stretch)
        t.itemChanged.connect(self._drive_edited)
        t.itemSelectionChanged.connect(self._draw)
        t.remove.connect(self._delete_drives)
        t.reordered.connect(self._reorder_drives)
        t.undo.connect(self._undo)
        self.b_add_in = QPushButton("Add by click")
        self.b_add_in.setCheckable(True)
        self.b_add_in.setToolTip("Click on the model to add shaker or hammer positions")
        self.b_add_in.toggled.connect(lambda on: self._add_mode(on, self.b_add))
        self.b_dp = QPushButton("Sensor at input")
        self.b_dp.setToolTip("Put a sensor at the selected inputs (or all) that measures along the force: a drive point.\n"
                             "Without one the mode shapes cannot be scaled to unit modal mass.")
        self.b_dp.clicked.connect(self._drive_points)
        self.in_note = QLabel(wordWrap=True)
        self.inputs_page = QWidget()
        v = QVBoxLayout(self.inputs_page)
        v.setContentsMargins(4, 4, 4, 4)
        v.addLayout(t.heading("Shaker, hammer", order=False))
        v.addWidget(t, 1)
        v.addWidget(self.in_note)
        v.addLayout(self._row(self.b_add_in, self.b_dp))

    def _build_right(self) -> QWidget:
        self.display = QButtonGroup(self)
        h = QHBoxLayout()
        h.setSpacing(0)
        for k, (text, tip) in enumerate((("Sensors", "The sensors with their directions"),
                                         ("FE mode", "The selected FE mode, with the sensors on it"))):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setStyleSheet("QPushButton:checked { background: palette(highlight); color: palette(highlighted-text) } "
                            "QPushButton { padding: 4px 12px }")
            self.display.addButton(b, k)
            h.addWidget(b)
        self.display.button(0).setChecked(True)
        self.display.idClicked.connect(self._display_changed)
        self.benefit = QCheckBox("Benefit map")
        self.benefit.setChecked(True)
        self.benefit.setToolTip("Colour of the surface: how much one more sensor would add there (yellow = most).\n"
                                "On the Inputs page: how well an input there would excite all modes to measure.")
        self.benefit.toggled.connect(self._draw)
        self.b_top = QPushButton("Top 10 %")
        self.b_top.setCheckable(True)
        self.b_top.setToolTip("Mark the best tenth of the possible nodes for the next sensor (on the Inputs page: for an input).\n"
                              "The marks follow every sensor you add, move or delete.")
        self.b_top.setStyleSheet("QPushButton:checked { background: palette(highlight); color: palette(highlighted-text) } "
                                 "QPushButton { padding: 4px 10px }")
        self.b_top.toggled.connect(self._draw)
        self.amp = QSlider(Qt.Horizontal)
        self.amp.setRange(1, 50)
        self.amp.setValue(12)
        self.amp.setFixedWidth(110)
        self.amp.setToolTip("Largest displacement of the FE mode, in percent of the model size")
        self.amp.valueChanged.connect(self._draw)
        b_view = QPushButton("View")
        m = QMenu(b_view)
        for text, key in (("Fit", None), ("Isometric", "iso"), ("From +X", "X"), ("From −X", "-X"), ("From +Y", "Y"),
                          ("From −Y", "-Y"), ("From +Z", "Z"), ("From −Z", "-Z")):
            m.addAction(text, lambda k=key: self.view and (self.view.look(k) if k else self.view.fit()))
        b_view.setMenu(m)
        h.addSpacing(10)
        h.addWidget(self.benefit)
        h.addSpacing(8)
        h.addWidget(self.b_top)
        h.addSpacing(10)
        self.amp_label = QLabel("Amplitude ")
        h.addWidget(self.amp_label)
        h.addWidget(self.amp)
        for x in (self.amp_label, self.amp):
            x.hide()
        h.addStretch(1)
        b_help = QPushButton("What am I looking at?")
        b_help.clicked.connect(lambda: self._explain(b_help))
        h.addWidget(b_help)
        h.addWidget(b_view)

        def plot(left, bottom):
            p = pg.PlotWidget()
            p.setMenuEnabled(False)
            p.setMouseEnabled(False, False)
            p.hideButtons()
            p.setLabel("left", left)
            p.setLabel("bottom", bottom)
            return p
        self.p_mac = plot("FE mode", "FE mode")
        self.p_mac.setToolTip("AutoMAC of the FE modes at the sensors. Off the diagonal it should be small: a large value means "
                              "that the test cannot tell these two modes apart.")
        self.mac_img = pg.ImageItem(axisOrder="row-major")
        self.p_mac.addItem(self.mac_img)
        self.mac_bar = pg.ColorBarItem(values=(0, 1), colorMap="viridis", width=12, interactive=False,
                                       label="AutoMAC (1 = look the same)")
        self.mac_bar.setImageItem(self.mac_img, insert_in=self.p_mac.getPlotItem())
        self.p_mac.getPlotItem().layout.setContentsMargins(1, 9, 1, 1)      # room for the top label of the bar
        self.mac_text: List[pg.TextItem] = []
        self.p_num = plot("Max. AutoMAC", "Number of sensors")
        self.p_num.getAxis("left").enableAutoSIPrefix(False)
        self.p_num.setToolTip("Largest off-diagonal AutoMAC: what the same method reaches with other numbers of sensors. Click to choose a number.")
        self.p_num.showGrid(x=True, y=True, alpha=0.3)
        self.curve = self.p_num.plot([], [], pen=pg.mkPen(C.blue, width=2), symbol="o", symbolSize=6,
                                     symbolBrush=pg.mkBrush(C.blue), symbolPen=None)
        self.now = self.p_num.plot([], [], pen=None, symbol="d", symbolSize=13, symbolBrush=pg.mkBrush(C.red),
                                   symbolPen=None)
        self.at = pg.InfiniteLine(angle=90, pen=pg.mkPen(C.gray, style=Qt.DashLine))
        self.p_num.addItem(self.at)
        self.p_num.scene().sigMouseClicked.connect(self._curve_clicked)
        self.verdict = QLabel(wordWrap=True)
        side = QWidget()
        v = QVBoxLayout(side)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.verdict)
        v.addWidget(self.p_mac, 3)
        v.addWidget(self.p_num, 2)
        self.side = side
        box = QWidget()
        self.view_lay = QVBoxLayout(box)
        self.view_lay.setContentsMargins(0, 0, 0, 0)
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.addWidget(box)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setSizes([680, 350])
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(4, 0, 0, 0)
        v.addLayout(h)
        v.addWidget(split, 1)
        return w

    def _explain(self, button: QPushButton):
        """Short help on the plots, closed by the next click."""
        box = QFrame(self, Qt.Popup)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.setFrameShape(QFrame.StyledPanel)
        text = QLabel(HELP, wordWrap=True)
        text.setFixedWidth(390)
        v = QVBoxLayout(box)
        v.setContentsMargins(14, 10, 14, 10)
        v.addWidget(text)
        box.adjustSize()
        y = button.mapToGlobal(button.rect().bottomLeft()).y() + 4      # beside the plots, not on them
        box.move(self.side.mapToGlobal(self.side.rect().topLeft()).x() - box.width() - 8, y)
        box.show()

    # ------------------------------------------------------------------ events
    def showEvent(self, ev):
        super().showEvent(ev)
        if self.view is None and not self.view_lay.count():
            if view3d.available():
                self.view = View3D()
                self.view.empty = ("Open an FE result with mode shapes (.rmed), or drop it here.\n\nThe wizard then finds "
                                   "places where few sensors tell the modes apart.")
                self.view.clicked.connect(self._clicked)
                self.view.grabbed.connect(self._grabbed)
                self.view.tapped.connect(self._tapped)
                self.view.finished.connect(lambda: self.t_spots.a_click.setChecked(False))
                self.view.undone.connect(self.t_spots.untap)
                self.view.deleted.connect(lambda: self._table_in_use().delete())
                self.view.menu.connect(self._view_menu)
                self.view.moved.connect(self._moved)
                self.view.dropped.connect(lambda: self._changed())
                self.view_lay.addWidget(self.view)
                if self.model is not None:
                    self.view.set_bounds(self.model.points)
                if self._camera:
                    self.view.set_camera(self._camera)
                    self._camera = None
            else:
                self.view_lay.addWidget(QLabel("The 3-D view needs OpenGL, which this computer does not offer.\n"
                                               "The estimation still works.", alignment=Qt.AlignCenter))
        self._draw()
        self._play()

    def hideEvent(self, ev):
        super().hideEvent(ev)
        if self.view is not None:
            self.view.play(False)

    def changeEvent(self, ev):
        super().changeEvent(ev)
        if ev.type() == QEvent.PaletteChange and hasattr(self, "p_num"):
            self._tick_boxes()
            QTimer.singleShot(0, self._show_quality)
            QTimer.singleShot(0, self._draw)

    def _tick_boxes(self):
        for t in (self.t_modes, self.t_spots):          # see ModeShapesTab._tick_boxes
            p = QPalette()
            if C.dark:
                p.setColor(QPalette.Window, QColor("#9aa0a8"))
            t.setPalette(p)

    def dragEnterEvent(self, ev):
        if any(u.toLocalFile().lower().endswith((".rmed", ".med", ".mmed", ".csv", ".txt")) for u in ev.mimeData().urls()):
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        path = ev.mimeData().urls()[0].toLocalFile()
        QTimer.singleShot(0, lambda: self.load_list(path) if path.lower().endswith((".csv", ".txt")) else
                          self.shapes.open_fe(path))

    def shutdown(self):
        self._stop()
        self._pool.waitForDone(5000)
        if self.view is not None:
            self.view.release()

    # ------------------------------------------------------------------ workspace
    def _controls(self) -> dict:
        return {"count": self.count, "direction": self.direction, "where": self.where, "distance": self.distance,
                "method": self.method}

    def _look(self) -> dict:
        return {"page": self.pages, "display": self.display, "benefit": self.benefit, "top": self.b_top, "amplitude": self.amp}

    def state(self) -> dict:
        m, p = self.model, self.plan
        d = {"controls": values(self._controls()), "target": list(map(int, self.target)), "spots": [], "drives": [],
             "excluded": [], "plan": None, "look": {**values(self._look()), "mode": self.t_modes.currentRow(),
                                                    "camera": self.view.camera() if self.view is not None else self._camera}}
        if m is not None:
            d["spots"] = [[int(m.ids[s.node]), s.direction, s.keep] for s in self.spots]
            d["drives"] = [[int(m.ids[x.node]), x.direction, None if x.vector is None else list(map(float, x.vector))]
                           for x in self.drives]
            d["excluded"] = m.ids[self.excluded].tolist()
        if p is not None:
            d["plan"] = {k: np.asarray(getattr(p, k), float).tolist() for k in ("counts", "worst", "cond")}
        return d

    def set_state(self, d: dict):
        """For the model of the Mode Shapes tab, which is there already."""
        m = self.model
        if m is None or m.phi is None:
            return
        def at(rows):
            return [(k, r) for k, r in ((m.index(r[0]), r) for r in rows) if k >= 0]
        self._stop()
        for t in (self.t_spots, self.t_in):
            t.clearSelection()
        self.spots = [Spot(k, r[1], bool(r[2])) for k, r in at(d["spots"])]
        self.drives = [Drive(k, r[1], None if r[2] is None else tuple(r[2])) for k, r in at(d["drives"])]
        self.excluded = np.zeros(len(m.points), bool)
        self.excluded[[k for k, _ in at([[i] for i in d["excluded"]])]] = True
        self._set_target([k for k in d["target"] if k < len(m.freqs)])
        restore(self._controls(), d["controls"], quiet=True)
        if d["plan"]:
            self.plan = placement.Plan(list(self.spots), *(np.array(d["plan"][k]) for k in ("counts", "worst", "cond")))
        look = d.get("look", {})
        restore(self._look(), look, quiet=True)
        self.benefit.setText("Input map" if self.pages.currentIndex() else "Benefit map")
        if 0 <= look.get("mode", -1) < self.t_modes.rowCount():
            self.t_modes.blockSignals(True)
            self.t_modes.selectRow(look["mode"])
            self.t_modes.blockSignals(False)
        if look.get("camera"):
            if self.view is not None:
                self.view.set_camera(look["camera"])
            else:
                self._camera = look["camera"]
        self.history.clear()
        self._changed()
        self._draw_curve()
        self._play()

    # ------------------------------------------------------------------ FE model
    def _loading(self, on: bool):
        for b in (self.b_fe, self.b_modes):
            b.setEnabled(not on)
        self.b_fe.start() if on else self.b_fe.finish()

    def _model_changed(self):
        """The Mode Shapes tab has another model, or its modes or normals changed."""
        m = self.shapes.model
        new = m is not self.model
        self._stop()
        self.model, self._note = m, ""
        ready = m is not None and m.phi is not None
        if new:
            self.spots, self.drives, self.plan, self._phi = [], [], None, None
            self.excluded = np.zeros(len(m.points) if m is not None else 0, bool)
            self.where.blockSignals(True)
            self.where.clear()
            self.where.addItem("Whole surface")
            for name, nodes in (m.groups.items() if m is not None else ()):
                self.where.addItem(f"Group {name}: {len(nodes)}", name)
            self.where.blockSignals(False)
            if self.view is not None and m is not None:
                self.view.set_bounds(m.points)
        self._normals = m.surface.normals(m.points) if m is not None else None
        if ready:
            self._peak = placement.peaks(m.phi, np.flatnonzero(m.on_surface) if m.on_surface.any() else
                                         np.arange(len(m.points)))
        if m is not None and not len(m.surface.tris) and self.direction.currentIndex() == 0:
            self.direction.setCurrentIndex(4)           # beams have no surface normal
        for w in self._steps:
            w.setEnabled(ready)
        self.b_modes.setVisible(m is not None and m.phi is None)
        if m is None:
            text = "Open an FE result with mode shapes. If tab 6 has one, it is used here as well."
        else:
            text = (f"<b>{os.path.basename(m.path)}</b> · {len(m.points):,} nodes · "
                    + (f"{len(m.freqs)} modes" if ready else f"<span style='color:{C.orange}'>no mode shapes</span>"))
        self.info.setText(text)
        r = fe.rigid_body_modes(m.freqs) if ready else 0
        if new or not ready or (self.target and self.target[-1] >= len(m.freqs)) or not self.target:
            self._set_target(range(r, min(len(m.freqs), r + 10)) if ready else [])
        else:
            self._set_target(self.target)
        if new:                                         # nothing to go back to
            self.history.clear()
            self._record()

    # ------------------------------------------------------------------ target modes
    def _set_target(self, modes):
        old = len(self.target)
        self.target = sorted(modes)
        m = self.model
        self.plan = None                                # its curve belongs to the previous modes
        t = self.t_modes
        row = t.currentRow()
        t.blockSignals(True)
        n = len(m.freqs) if m is not None and m.phi is not None else 0
        fresh = t.rowCount() != n
        t.setRowCount(n)
        for r in range(n):
            for c, text in enumerate((str(r + 1), f"{abs(m.freqs[r]):.2f}")):
                it = QTableWidgetItem(text)
                it.setTextAlignment(Qt.AlignCenter)
                if c == 0:
                    it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                    it.setCheckState(Qt.Checked if r in self.target else Qt.Unchecked)
                t.setItem(r, c, it)
        if n:
            if fresh or not 0 <= row < n:
                row = (self.target or [0])[0]
                t.selectRow(row)
                t.scrollToItem(t.item(row, 0))
            else:
                with keep_scroll(t):
                    t.selectRow(row)
        t.blockSignals(False)
        self.e_modes.setText(fe.format_modes(self.target))
        self._phi = None
        if n and self.target:
            use = np.flatnonzero(m.on_surface) if m.on_surface.any() else np.arange(len(m.points))
            self._phi = placement.unit_modes(m.phi[self.target], use)
        if len(self.target) != old and self.target and not self.spots:
            self.count.setValue(int(np.ceil(1.5 * len(self.target))))
        self._changed()

    def _mode_ticked(self, it: QTableWidgetItem):
        if it.column() == 0:
            self._set_target([r for r in range(self.t_modes.rowCount())
                              if self.t_modes.item(r, 0).checkState() == Qt.Checked])

    def _modes_typed(self):
        text = self.e_modes.text().replace("–", "-")
        if self.model is None or text == fe.format_modes(self.target).replace("–", "-"):
            return
        try:
            self._set_target(fe.parse_modes(text, len(self.model.freqs)))
        except ValueError as e:
            self._message(str(e), C.red)

    def _mode_selected(self):
        if self.t_modes.hasFocus() and self.display.checkedId() == 0:
            self.display.button(1).setChecked(True)
            self._play()
        self._draw()

    # ------------------------------------------------------------------ estimation
    def _direction(self) -> str:
        return (NORMAL, "X", "Y", "Z", placement.BEST, TRIAX)[self.direction.currentIndex()]

    def _candidates(self) -> np.ndarray:
        m = self.model
        ok = ~self.excluded & (m.on_surface if m.on_surface.any() else True)
        name = self.where.currentData()
        if name:
            inside = np.zeros(len(ok), bool)
            inside[m.groups[name]] = True
            ok &= inside
        return np.flatnonzero(ok)

    def _stop(self):
        if self._job is not None:
            self._job.cancel = True
            self._job = None
            self.b_run.finish()

    def _estimate(self):
        if self._job is not None:
            self._stop()
            return
        if self._phi is None:
            self._message("Tick at least one mode to measure.", C.red)
            return
        m = self.model
        self._job = job = _Job(placement.estimate, dict(
            points=m.points, normals=self._normals, phi=self._phi, freqs=m.freqs[self.target],
            candidates=self._candidates(), count=self.count.value(), direction=self._direction(),
            method=placement.METHODS[self.method.currentText()], distance=self.distance.value() / 100 * m.size,
            keep=[Spot(s.node, s.direction, True) for s in self.spots if s.keep]))
        job.signals.progress.connect(self._progress, Qt.QueuedConnection)
        job.signals.done.connect(self._estimated, Qt.QueuedConnection)
        self.b_run.start()
        self._pool.start(job)

    def _progress(self, x: float):
        if self._job is not None and self.sender() is self._job.signals:
            self.b_run.set_progress(x)

    def _estimated(self, res):
        if self._job is None or self.sender() is not self._job.signals:
            return                                      # stopped, or for another model
        self._job = None
        self.b_run.finish()
        if isinstance(res, _Cancelled):
            return
        if isinstance(res, Exception):
            self._message(str(res), C.red)
            return
        self.plan, self.spots = res, list(res.spots)
        self.t_spots.clearSelection()
        self.t_spots.a_click.setChecked(False)
        self.b_add.setChecked(False)
        self.display.button(0).setChecked(True)
        self._play()
        self._changed(note=res.note)

    def _message(self, text: str, color: str = ""):
        self.note.setText(f"<span style='color:{color or C.orange}'>{text}</span>" if text else "")
        self.note.setVisible(bool(text))

    # ------------------------------------------------------------------ adjusting
    def _changed(self, note: str = ""):
        """Sensors or target modes changed."""
        self._stop()                                    # its kept sensors are outdated
        self.quality = None
        if self._phi is not None and self.spots:
            self.quality = placement.quality(placement.rows(self._phi, self.spots, self._normals))
        self._message(note)
        self._record()
        self._fill_spots()
        self._fill_drives()
        self._show_quality()
        self._draw()

    def _record(self):
        if self.view is None or not self.view.dragging:         # a drag is one step
            self.history.record(([(s.node, s.direction, s.keep) for s in self.spots], self.excluded.tobytes(),
                                 [(d.node, d.direction, d.vector) for d in self.drives]),
                                ([replace(s) for s in self.spots], self.excluded.copy(), [replace(d) for d in self.drives]))
        for t in (self.t_spots, self.t_in):
            t.set_history(self.history)

    def _undo(self, back: bool):
        state = self.history.step(back)
        if state is not None:
            self.t_spots.a_click.setChecked(False)
            self.t_spots.clearSelection()
            self.t_in.clearSelection()
            self.spots, self.excluded = [replace(s) for s in state[0]], state[1].copy()
            self.drives = [replace(d) for d in state[2]]
            self._changed()

    def _places(self) -> np.ndarray:
        return self.model.points[[s.node for s in self.spots]] if self.spots else np.zeros((0, 3))

    def _reorder(self, order: List[int], rows: List[int]):
        self.spots = [self.spots[r] for r in order]
        self._changed()
        self.t_spots.select(rows)

    def _order_mode(self, on: bool):
        """Number the sensors by clicking on them."""
        if on:
            self.b_add.setChecked(False)
            self.b_add_in.setChecked(False)
            self.pages.setCurrentIndex(0)
            self.display.button(0).setChecked(True)
            self._play()
            if self.view is not None:
                self.view.setFocus()                    # for Esc and Backspace
        self._draw()

    def _tapped(self, r: int):
        if self.t_spots.a_click.isChecked() and r < len(self.spots):
            self.t_spots.tapped(r)

    def _fill_spots(self):
        t, chosen = self.t_spots, self.t_spots.chosen()
        t.blockSignals(True)
        t.setRowCount(len(self.spots))
        for r, s in enumerate(self.spots):
            share = f"{self.quality.share[r]:.2f}" if self.quality is not None else ""
            for c, text in ((NUM, str(r + 1)), (NODE, str(self.model.ids[s.node])), (KEEP, ""), (SHARE, share)):
                it = QTableWidgetItem(text)
                it.setTextAlignment(Qt.AlignCenter)
                if c != NODE:
                    it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable
                                | (Qt.ItemIsUserCheckable if c == KEEP else Qt.NoItemFlags))
                if c == KEEP:
                    it.setCheckState(Qt.Checked if s.keep else Qt.Unchecked)
                t.setItem(r, c, it)
            box = t.cellWidget(r, DIR)
            if box is None:
                box = QComboBox()
                box.addItems(placement.DIRECTIONS)
                box.setFocusPolicy(Qt.StrongFocus)
                box.installEventFilter(t)
                box.activated.connect(lambda _, b=box: self._direction_chosen(b))
                t.setCellWidget(r, DIR, box)
            box.setCurrentText(s.direction)
        with keep_scroll(t):
            t.select(chosen)
        t.blockSignals(False)
        t.refresh()
        n = int(self.excluded.sum())
        self.b_allow.setText(f"{n} node(s) excluded · allow again")
        self.b_allow.setVisible(n > 0)
        for b in (self.b_use, self.b_csv):
            b.setEnabled(bool(self.spots or self.drives))

    def _direction_chosen(self, box: QComboBox):
        r = next(r for r in range(self.t_spots.rowCount()) if self.t_spots.cellWidget(r, DIR) is box)
        s = self.spots[r]
        if box.currentText() == NORMAL and not np.linalg.norm(self._normals[s.node]) > 0:
            box.setCurrentText(s.direction)
            self._message("There is no surface normal at this node.")
            return
        s.direction, s.keep = box.currentText(), True
        self._changed()

    def _spot_edited(self, it: QTableWidgetItem):
        s, note = self.spots[it.row()], ""
        if it.column() == KEEP:
            s.keep = it.checkState() == Qt.Checked
            self._record()
            return
        if it.column() != NODE:
            return
        try:
            k = self.model.index(int(it.text()))
        except ValueError:
            k = -1
        if k < 0:
            note = f"The mesh has no node {it.text()}."
        elif any(q.node == k for q in self.spots if q is not s):
            note = f"There is a sensor at node {it.text()} already."
        else:
            self._put(s, k)
        QTimer.singleShot(0, lambda: self._changed(note))       # the cell editor is still open now

    def _put(self, s: Spot, node: int):
        s.node, s.keep = int(node), True
        if s.direction == NORMAL and not np.linalg.norm(self._normals[node]) > 0:
            s.direction = TRIAX

    def _add_mode(self, on: bool, other: QPushButton):
        if on:
            other.setChecked(False)
            self.t_spots.a_click.setChecked(False)
            self.display.button(0).setChecked(True)
            self._play()
        self._draw()

    def _clicked(self, k: int):
        """A click on the mesh, not on a sensor."""
        node = int(self._pick[k])
        if self.b_add_in.isChecked():
            self._add_drive(node)
            return
        if not self.b_add.isChecked() or any(s.node == node for s in self.spots):
            return
        d = self._direction()
        if d == placement.BEST:                         # the axis that adds most here
            parts = placement.rows(self._phi, self.spots, self._normals) if self._phi is not None else []
            d = max("XYZ", key=lambda a: float(np.sum((placement.axes(a, None) @ self._phi[:, node].T) ** 2))
                    if not parts else placement.quality(parts + placement.rows(
                        self._phi, [Spot(node, a)], self._normals)).share[-1]) if self._phi is not None else "Z"
        s = Spot(node, d)
        self._put(s, node)
        self.spots.append(s)
        self._changed()

    def _grabbed(self, r: int):
        if self.t_spots.a_click.isChecked():
            return
        self.pages.setCurrentIndex(int(r >= len(self.spots)))
        self._table_in_use().grabbed(r - len(self.spots) if r >= len(self.spots) else r)

    def _view_menu(self, r: int, at: QPoint):
        self.pages.setCurrentIndex(int(r >= len(self.spots)))
        self._table_in_use().view_menu(r - len(self.spots) if r >= len(self.spots) else r, at)

    def _moved(self, k: int):
        rows, node = self._table_in_use().chosen(), int(self._pick[k])
        if self.pages.currentIndex() == 1:
            if len(rows) == 1 and self.drives[rows[0]].node != node:
                self.drives[rows[0]].node = node
                self._valid(self.drives[rows[0]])
                self._changed()
            return
        if len(rows) == 1 and not any(s.node == node for s in self.spots):
            self._put(self.spots[rows[0]], node)
            self._changed()

    def _delete(self, rows: List[int]):
        self.t_spots.clearSelection()
        self.spots = [s for r, s in enumerate(self.spots) if r not in rows]
        self._changed()

    def _exclude(self):
        p, radius = self.model.points if self.model is not None else None, 0.0
        rows = self.t_spots.chosen()
        if p is None or not rows:
            return
        radius = max(self.distance.value() / 100, 0.01) * self.model.size
        for r in rows:
            self.excluded |= np.linalg.norm(p - p[self.spots[r].node], axis=1) < radius
        self._delete(rows)

    def _allow(self):
        self.excluded[:] = False
        self._changed()

    # ------------------------------------------------------------------ inputs
    def _table_in_use(self) -> SensorTable:
        return (self.t_spots, self.t_in)[self.pages.currentIndex()]

    def _page_changed(self, k: int):
        (self.b_add if k else self.b_add_in).setChecked(False)
        if k:
            self.t_spots.a_click.setChecked(False)
        self.benefit.setText("Input map" if k else "Benefit map")
        self._draw()

    def _valid(self, d: Drive):
        """Without a surface normal another direction is needed: the axis that moves most."""
        if d.direction.endswith(NORMAL) and not np.linalg.norm(self._normals[d.node]) > 0:
            move = np.abs(self._phi[:, d.node]).sum(axis=0) if self._phi is not None else np.array([0, 0, 1])
            d.direction = "XYZ"[int(np.argmax(move))]

    def _add_drive(self, node: int):
        if not any(d.node == node for d in self.drives):
            self.drives.append(Drive(node))
            self._valid(self.drives[-1])
            self._changed()

    def _delete_drives(self, rows: List[int]):
        self.t_in.clearSelection()
        self.drives = [d for r, d in enumerate(self.drives) if r not in rows]
        self._changed()

    def _reorder_drives(self, order: List[int], rows: List[int]):
        self.drives = [self.drives[r] for r in order]
        self._changed()
        self.t_in.select(rows)

    def _drive_edited(self, it: QTableWidgetItem):
        if it.column() != NODE:
            return
        try:
            k = self.model.index(int(it.text()))
        except ValueError:
            k = -1
        note = "" if k >= 0 else f"The mesh has no node {it.text()}."
        if k >= 0:
            self.drives[it.row()].node = k
            self._valid(self.drives[it.row()])
        QTimer.singleShot(0, lambda: self._changed(note))       # the cell editor is still open now

    def _force_chosen(self, box: QComboBox):
        r = next(r for r in range(self.t_in.rowCount()) if self.t_in.cellWidget(r, DIR) is box)
        d, name, note = self.drives[r], placement.DRIVE_DIRECTIONS[box.currentIndex()], ""
        if name == "Custom":
            old = placement.drive_axis(d, self._normals[d.node])
            text, ok = QInputDialog.getText(self, f"Force of input F{r + 1}", "Global direction x, y, z (any length):",
                                            text=", ".join(f"{v:.4g}" for v in old))
            try:
                v = tuple(float(x) for x in re.split(r"[,;\s]+", text.strip())) if ok else None
                if v is not None and (len(v) != 3 or not np.isfinite(v).all() or not any(v)):
                    raise ValueError
            except ValueError:
                v, note = None, "The direction needs three numbers, like 0, 1, -1."
            if v is not None:
                d.direction, d.vector = name, v
        elif name.endswith(NORMAL) and not np.linalg.norm(self._normals[d.node]) > 0:
            note = "There is no surface normal at this node."
        else:
            d.direction, d.vector = name, None
        self._changed(note)

    def _drive_points(self):
        for r in self.t_in.chosen() or range(len(self.drives)):
            d = self.drives[r]
            if placement.drive_point(self.spots, d, self._normals):
                continue
            name = d.direction.lstrip("-")
            s = next((s for s in self.spots if s.node == d.node), None)
            if s is None:
                self.spots.append(Spot(d.node, TRIAX if name == "Custom" else name, True))
            else:                                       # it measures another direction
                s.direction, s.keep = TRIAX, True
        self._changed()

    def _fill_drives(self):
        """Inputs, and how well they excite the modes."""
        m, t = self.model, self.t_in
        chosen, n = t.chosen(), len(self.drives)
        has = m is not None and m.phi is not None
        e = placement.excitation(m.phi, self._peak, self.drives, self._normals) if has and n else np.zeros((0, 0))
        t.blockSignals(True)
        t.setRowCount(n)
        for r, d in enumerate(self.drives):
            rate = weak = ""
            if len(e) and self.target:
                j = self.target[int(np.argmin(e[r, self.target]))]
                rate = f"{100 * placement.score(e[r, self.target]):.0f} %"
                weak = f"Weakest: mode {j + 1} ({100 * e[r, j]:.0f} %)"
            for c, text in ((NUM, f"F{r + 1}"), (NODE, str(m.ids[d.node])), (3, rate)):
                it = QTableWidgetItem(text)
                it.setToolTip(weak if c == 3 else "")
                it.setTextAlignment(Qt.AlignCenter)
                if c != NODE:
                    it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                t.setItem(r, c, it)
            box = t.cellWidget(r, DIR)
            if box is None:
                box = QComboBox()
                box.addItems([x.replace("-", "−") for x in placement.DRIVE_DIRECTIONS[:-1]] + ["Custom…"])
                box.setFocusPolicy(Qt.StrongFocus)
                box.installEventFilter(t)
                box.activated.connect(lambda _, b=box: self._force_chosen(b))
                t.setCellWidget(r, DIR, box)
            box.setCurrentIndex(placement.DRIVE_DIRECTIONS.index(d.direction))
            box.setToolTip("Global direction ({:.3f}, {:.3f}, {:.3f})".format(*placement.drive_axis(d, self._normals[d.node])))
        with keep_scroll(t):
            t.select(chosen)
        t.blockSignals(False)
        t.refresh()
        for k, x in enumerate((self.spots, self.drives)):
            self.pages.setTabText(k, ("4 · Sensors", "5 · Inputs")[k] + (f" ({len(x)})" if x else ""))
        self.b_dp.setEnabled(n > 0)

        best = e.max(axis=0) if len(e) else np.zeros(0)
        q = self.t_modes
        q.setColumnHidden(2, not len(best))
        q.blockSignals(True)
        for r, v in enumerate(best):
            it = QTableWidgetItem(f"{100 * v:.0f} %")
            it.setTextAlignment(Qt.AlignCenter)
            if v < WEAK and r in self.target:
                it.setForeground(QColor(C.red))
            q.setItem(r, 2, it)
        q.blockSignals(False)
        if not n:
            text = "Where the shaker or hammer acts. Yellow on the model: best place for all modes to measure together."
        elif not len(best) or not self.target:
            text = ""
        else:
            lost = [j for j in self.target if best[j] < WEAK]
            j = self.target[int(np.argmin(best[self.target]))]
            text = f"Score {100 * placement.score(best[self.target]):.0f} %. " + (
                    f"<span style='color:{C.red}'>Hardly excited: mode{'s' if len(lost) > 1 else ''} "
                    f"{fe.format_modes(lost)}.</span> Move the input or add one." if lost else
                    f"<span style='color:{C.ok}'>All modes to measure are excited</span>, mode {j + 1} least "
                    f"({100 * best[j]:.0f} %).")
        bare = [f"F{r + 1}" for r, d in enumerate(self.drives) if not placement.drive_point(self.spots, d, self._normals)]
        if n and len(bare) == n:                        # one drive point is enough for the scaling
            text += f" <span style='color:{C.orange}'>No sensor at an input.</span>"
        self.in_note.setText(text)

    # ------------------------------------------------------------------ quality
    def _show_quality(self, *_):
        q = self.quality
        for x in self.mac_text:
            self.p_mac.removeItem(x)
        self.mac_text = []
        self.side.setVisible(self._phi is not None)
        self.p_mac.setVisible(q is not None)
        if q is None:
            self.verdict.setText("The quality of the sensor set appears here after the estimation.")
            self._draw_curve()
            return
        n = len(self.target)
        self.mac_img.setImage(q.automac, levels=(0, 1))
        self.mac_img.setRect(-0.5, -0.5, n, n)
        self.p_mac.setXRange(-0.5, n - 0.5, padding=0)
        self.p_mac.setYRange(-0.5, n - 0.5, padding=0)
        step = max(1, n // 14)
        ticks = [[(k, str(self.target[k] + 1)) for k in range(0, n, step)]]
        for ax in ("left", "bottom"):
            self.p_mac.getAxis(ax).setTicks(ticks)
        if n <= 12:
            for r, c in np.argwhere(q.automac >= 0.1):
                x = pg.TextItem("1" if r == c else f"{q.automac[r, c]:.2f}".lstrip("0"), anchor=(0.5, 0.5),
                                color="#010101" if q.automac[r, c] > 0.6 else "#fefefe")
                x.setPos(c, r)
                self.p_mac.addItem(x)
                self.mac_text.append(x)
        a, b = (self.target[k] + 1 for k in q.pair)
        if not np.isfinite(q.cond):
            color, word = C.red, "Not enough"
            why = (f"{q.n_dof} measured directions cannot tell {n} modes apart. Add sensors." if q.n_dof < n else
                   "some modes cannot be told apart, or do not move at the sensors.")
        else:
            level = 0 if q.worst <= 0.1 and q.cond < 5 else 1 if q.worst <= 0.25 and q.cond < 20 else 2
            color, word = (C.ok, C.orange, C.red)[level], ("Good", "Usable", "Poor")[level]
            why = (f"largest off-diagonal AutoMAC {q.worst:.2f}" + (f" (modes {a} and {b})" if n > 1 else "")
                   + f", condition number {q.cond:.1f}")
        self.verdict.setText(f"<b style='color:{color}'>{word}</b> · {len(self.spots)} sensors, {q.n_dof} directions: {why}")
        self._draw_curve()

    def _draw_curve(self, *_):
        p, q = self.plan, self.quality
        self.p_num.setVisible(p is not None)
        if p is None:
            return
        self.curve.setData(p.counts, p.worst)
        self.now.setData([len(self.spots)], [q.worst]) if q is not None else self.now.setData([], [])
        self.at.setValue(self.count.value())
        self.p_num.setYRange(0, max(0.12, float(p.worst.max()), q.worst if q is not None else 0) * 1.08, padding=0)
        self.p_num.setXRange(min(p.counts[0], len(self.spots) or 999) - 0.5, max(p.counts[-1], len(self.spots)) + 0.5, padding=0)

    def _curve_clicked(self, ev):
        if self.plan is not None:
            x = self.p_num.getPlotItem().vb.mapSceneToView(ev.scenePos()).x()
            self.count.setValue(int(np.clip(round(x), self.plan.counts[0], self.plan.counts[-1])))
            self._estimate()

    # ------------------------------------------------------------------ 3-D view
    def _display_changed(self, k: int):
        if k == 1:
            self.b_add.setChecked(False)
            self.b_add_in.setChecked(False)
            self.t_spots.a_click.setChecked(False)
        self._play()
        self._draw()

    def _play(self):
        mode = self.display.checkedId() == 1            # each display shows its own controls
        self.benefit.setVisible(not mode)
        self.b_top.setVisible(not mode)
        for x in (self.amp_label, self.amp):
            x.setVisible(mode)
        if self.view is not None:
            self.view.play(self.isVisible() and self.display.checkedId() == 1 and self._phi is not None)

    def _draw(self, *_):
        v, m = self.view, self.model
        if v is None:
            return
        v.clear()
        v.text, v.handles, v.pick_points = "", np.zeros((0, 3)), np.zeros((0, 3))
        if m is None:
            v.update()
            return
        mode = self.display.checkedId() == 1 and m.phi is not None and self.t_modes.currentRow() >= 0
        points, size, disp, color, top = m.points, m.size, None, None, ()
        cmap = pg.colormap.get("viridis")
        if mode:
            j = self.t_modes.currentRow()
            disp = m.phi[j]
            mag = np.linalg.norm(disp, axis=1)
            v.scale = 0.01 * self.amp.value() * size / (mag.max() or 1)
            color = cmap.map(mag / (mag.max() or 1), mode="float")
            v.text = f"FE mode {j + 1} · {abs(m.freqs[j]):.2f} Hz" + ("" if j in self.target else " · not a mode to measure")
            v.bar = ("Motion (1 = largest of this mode)", SCALE)
        elif (self.benefit.isChecked() or self.b_top.isChecked()) and self._phi is not None:
            useful = True
            if self.pages.currentIndex() == 1:
                g, v.text, v.bar, useful = self._input_map()
            else:
                g = placement.gain(self._phi, placement.rows(self._phi, self.spots, self._normals), self._direction(),
                                   self._normals)
                v.text = "Yellow: one more sensor adds most"
                v.bar = ("Benefit of one more sensor (1 = best place)", SCALE)
            if self.b_top.isChecked() and useful:
                top = self._top(g)
            if self.benefit.isChecked():
                color = cmap.map(g, mode="float")
                ok = np.zeros(len(points), bool)
                ok[self._candidates()] = True
                color[~ok, :3] = QColor(C.gray).getRgbF()[:3]
                if not ok[m.on_surface].all():
                    v.text += " · grey: not possible"
            else:
                v.bar = None
                if useful:
                    v.text = ""
        base = np.array(QColor("#59616a" if C.dark else "#c3ccd4").getRgbF())
        edge = QColor("#15171a" if C.dark else "#3b4652")
        for name, kind, idx in (("surface", TRIANGLES, m.surface.tris), ("edges", LINES, m.surface.edges),
                                ("beams", LINES, m.lines)):
            if len(idx):
                i = idx.ravel()
                v.set_layer(name, kind, points[i], edge if name == "edges" else np.tile(base, (len(i), 1)) if color is None
                            else color[i], None if disp is None else disp[i], size=3.0 if name == "beams" else 1.0,
                            alpha=0.25 if name == "edges" else 1.0, pull=0.0 if kind == TRIANGLES else 1e-4)
        if len(top):
            v.set_layer("top", POINTS, points[top], C.pink, size=9, pull=8e-4)
        if self.spots:
            at = np.array([s.node for s in self.spots])
            chosen, done = self.t_spots.chosen(), self.t_spots.numbered()
            col = np.array([QColor(C.ok if r in done else C.red if r in chosen else C.orange).getRgbF() for r in range(len(at))])
            d = None if disp is None else disp[at]
            v.set_layer("sensors", POINTS, points[at], col, d, size=14, pull=1e-3)
            sticks, move = [], []
            for r, s in enumerate(self.spots):
                for a in placement.axes(s.direction, self._normals[s.node]):
                    sticks += [points[s.node], points[s.node] + 0.08 * size * a]
                    move += [disp[s.node]] * 2 if disp is not None else []
            v.set_layer("directions", LINES, np.array(sticks), C.red, np.array(move) if move else None, size=3.0, pull=8e-4)
            v.labels = [(points[n], None if d is None else d[r], str(r + 1), "red") for r, n in enumerate(at)]
        if self.drives:
            at = np.array([d.node for d in self.drives])
            seg = np.concatenate([arrow(points[d.node], placement.drive_axis(d, self._normals[d.node]),
                                        self._normals[d.node], 0.16 * size) for d in self.drives])
            move = None if disp is None else np.repeat(disp[at], 10, axis=0)
            v.set_layer("forces", LINES, seg, C.blue, move, size=4.0, pull=1.2e-3)
            chosen = self.t_in.chosen() if self.pages.currentIndex() == 1 else ()
            col = np.array([QColor(C.red if r in chosen else C.blue).getRgbF() for r in range(len(at))])
            v.set_layer("inputs", POINTS, points[at], col, None if disp is None else disp[at], size=10, pull=1.4e-3)
            v.labels = list(v.labels) + [(arrow_label(points[n], seg[10 * r:]), None if disp is None else disp[n], f"F{r + 1}", "blue")
                                         for r, n in enumerate(at)]
        self._pick = np.flatnonzero(m.on_surface) if m.on_surface.any() else np.arange(len(points))
        if not mode and m.phi is not None:
            new = np.full(len(points), -1)
            new[self._pick] = np.arange(len(self._pick))
            v.pick_points, v.pick_tris = points[self._pick], new[m.surface.tris]
            nodes = [s.node for s in self.spots] + [d.node for d in self.drives]
            v.handles = points[nodes] if nodes else np.zeros((0, 3))
            if self.b_add_in.isChecked():
                v.text = "Click where the shaker or hammer acts · drag an input to move it"
            if self.b_add.isChecked():
                v.text = "Click on the model to add a sensor · drag a sensor to move it"
        ordering = not mode and self.t_spots.a_click.isChecked()
        if ordering:
            v.pick_points = np.zeros((0, 3))            # dragging rotates
            v.text = (f"Click sensor number {self.t_spots.clicked_count + 1} · Backspace: undo · "
                      "Esc or right-click: finish")
        elif len(top):
            v.text += (" · " if v.text else "") + f"Pink: the best 10 % of the nodes ({len(top)})"
        v.drawing = ordering
        v.setCursor(Qt.CrossCursor if self.b_add.isChecked() or self.b_add_in.isChecked() or ordering else Qt.OpenHandCursor)
        v.update()

    def _top(self, g: np.ndarray) -> np.ndarray:
        """The best tenth of the possible nodes in the map `g`; places in use do not count."""
        if self.pages.currentIndex() == 1:              # a single selected input is the one to be moved
            rows = self.t_in.chosen()
            used = [d.node for r, d in enumerate(self.drives) if len(rows) != 1 or r != rows[0]]
        else:
            used = [s.node for s in self.spots]
        free = np.setdiff1d(self._candidates(), used)
        best = free[np.argsort(-g[free], kind="stable")[:int(np.ceil(TOP * len(free)))]]
        return best[g[best] > 0]

    def _input_map(self):
        """Colours of the Inputs page: a further input, or another place for the selected one. Returns the values, the
        text, the colour bar, and whether an input helps at all."""
        rows = self.t_in.chosen()
        one = self.drives[rows[0]] if len(rows) == 1 else Drive(0, "-Normal" if len(self.model.surface.tris) else "Z")
        rest = [d for r, d in enumerate(self.drives) if len(rows) != 1 or r != rows[0]]
        there = placement.excitation(self.model.phi, self._peak, rest, self._normals)[:, self.target] if rest else \
            np.zeros((0, 0))
        g = placement.drive_map(self.model.phi[self.target], self._peak[self.target], one, there, self._normals)
        what = f"input F{rows[0] + 1}" if len(rows) == 1 else "one more input" if rest else "an input"
        name = one.direction.replace("-", "−")
        title = "Score: excitation of all modes together"
        if not rest:
            top = float(g.max()) or 1.0
            return g / top, f"Yellow: {what} there ({name}) excites the modes to measure best", (title, percent(0, top)), True
        low = float(placement.score(there.max(axis=0)))  # without it
        if g.max() - low < 0.02:
            low = min(low, 0.98)
            return (g - low) / (1 - low), f"The other input{'s excite' if len(rest) > 1 else ' excites'} the modes as well without " \
                          f"{what} ({name})", (title, percent(low, 1)), False
        return (g - low).clip(0) / (g.max() - low), f"Yellow: {what} there ({name}) raises the score most", \
            (title, percent(low, float(g.max()))), True

    # ------------------------------------------------------------------ results
    def _use(self):
        placed = sum(self.shapes._placed(s) for s in self.shapes.sensors)
        if placed and QMessageBox.question(self, "Use in tab 6", f"Replace the {placed} sensors placed in tab 6 with these "
                                           f"{len(self.spots)}?") != QMessageBox.Yes:
            return
        self.shapes.take_list(self.entries(), clear=True)
        self.show_shapes.emit()

    def entries(self) -> List[nodelist.Entry]:
        """The sensors and inputs as a list for tab 6 or for a file."""
        def entry(kind, k, s, vector):
            return nodelist.Entry(kind, k + 1, int(self.model.ids[s.node]), tuple(self.model.points[s.node].tolist()),
                                  s.direction, None if vector is None else tuple((np.asarray(vector) + 0.0).tolist()))
        return [entry(nodelist.SENSOR, k, s, None if s.direction == TRIAX else
                      placement.axes(s.direction, self._normals[s.node])[0]) for k, s in enumerate(self.spots)] + \
            [entry(nodelist.INPUT, k, d, placement.drive_axis(d, self._normals[d.node])) for k, d in enumerate(self.drives)]

    def _save(self):
        base = os.path.splitext(self.model.path)[0]
        p, _ = QFileDialog.getSaveFileName(self, "Save list", base + "_nodes.csv", "CSV (*.csv)")
        if p:
            try:
                nodelist.save(p if p.lower().endswith(".csv") else p + ".csv", self.entries())
            except OSError as e:
                QMessageBox.warning(self, "Save", f"Not saved: {e}")

    def _browse_list(self):
        p, _ = QFileDialog.getOpenFileName(self, "Load list", os.path.dirname(self.model.path), LIST_FILTER)
        if p:
            self.load_list(p)

    def load_list(self, path: str):
        """Sensors and inputs from a file. They replace the ones here; Undo brings those back."""
        m = self.model
        if m is None or m.phi is None:
            QMessageBox.information(self, "Load list", "Open an FE result with mode shapes first.")
            return
        try:
            found = nodelist.load(path)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Load list", f"{os.path.basename(path)} could not be read.\n\n{e}")
            return
        spots, drives, lost, twice, moved = [], [], 0, 0, 0.0
        for e in found:
            k, d = nodelist.locate(e, m)
            if k < 0:
                lost += 1
                continue
            moved = max(moved, d)
            normal = np.linalg.norm(self._normals[k]) > 0
            if e.kind == nodelist.INPUT:
                name = e.direction if e.direction in placement.DRIVE_DIRECTIONS else "Custom" if e.vector else "-Normal"
                if name == "Custom" and not (e.vector and any(e.vector)) or name.endswith(NORMAL) and not normal:
                    name = "-Normal"
                drives.append(Drive(k, name, e.vector if name == "Custom" else None))
                self._valid(drives[-1])
            elif any(s.node == k for s in spots):
                twice += 1
            else:
                name = e.direction.lstrip("-")
                if name not in placement.DIRECTIONS:    # from tab 6, or no direction in the list
                    d = self._direction()
                    name = NORMAL if e.local_axes.startswith("Normal") else TRIAX if e.local_axes or e.vector or \
                        d == placement.BEST else d
                spots.append(Spot(k, name if name != NORMAL or normal else TRIAX, True))
        if not spots and not drives:
            QMessageBox.warning(self, "Load list", "None of these nodes is in this FE model.")
            return
        for t in (self.t_spots, self.t_in):
            t.clearSelection()
        self.t_spots.a_click.setChecked(False)
        if spots:
            self.spots = spots
            self.count.setValue(max(self.count.value(), len(spots)))
        if drives:
            self.drives = drives
        self.display.button(0).setChecked(True)
        self._play()
        note = [f"{lost} node(s) of the list are not in this FE model."] * (lost > 0) + \
            [f"{twice} sensor(s) would share a node and were left out."] * (twice > 0) + \
            [f"Moved to the nearest FE node, by up to {moved:.3g}."] * (moved > 1e-3 * m.size)
        self._changed(note=" ".join(note))
