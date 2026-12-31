# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 The pymodalhammer authors
# This file is part of pymodalhammer; see the LICENSE file for the full GPL v3 terms. It comes from the
# companion program pymodalshaker (https://github.com/Nidish96/pymodalshaker).

"""Modal Fitting tab: choose an FRF data set, a frequency band on its mode indicator function, a pole
solver, and pick poles in the stabilization diagram drawn on the same plot. The synthesized FRFs, the
table of frequencies and damping ratios and the mode shapes follow every click. The numerics are in
``modal.py``."""

from __future__ import annotations

import datetime as _dt
import os
from typing import Dict, List, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QAction, QColor, QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QFrame, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMenu, QMessageBox,
                               QPushButton, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QToolButton,
                               QVBoxLayout, QWidget)

from .. import modal
from ..results import find_runs, is_run, scan_run
from .colors import SOLID, C
from .modal_labels import LabelDialog
from .plots import export_dialog
from .widget_state import restore, values

AXIS_W, RIGHT_W = 66, 46              # equal axis widths keep the x axes of all plots aligned
FILL_REST = "#6f7f78"                 # the part of the button that is not filled yet
PICK_RADIUS = 14                      # px: how close a click has to be to a pole
TIPS = """<style>p { margin: 0 0 7px 0 }</style>
<p><b>1 · Check the data first.</b> Fit only where the coherence is good. A peak at 50/60 Hz or a multiple may be mains
hum.</p>
<p><b>2 · Strongest mode first.</b> Fit the highest CMIF peak, then the next highest, and so on. After each pick the red
dashed curve should move closer to the measured one; where it still misses, a mode is missing.</p>
<p><b>3 · Small bands.</b> A few modes at a time, with the band limits in the valleys, never on a peak. Picked modes stay
when you move the band.</p>
<p><b>4 · Pick from straight columns.</b> A real mode is a vertical column of green circles. Pick where the column has just
settled, not at the very top: high orders also fit noise. No column? Raise the maximum order or narrow the band.</p>
<p><b>5 · Close modes.</b> With several references, two CMIF curves peaking together mean two modes. Zoom in with
Shift+drag and look for two columns side by side.</p>
<p><b>6 · Doubtful mode?</b> Try a second method. A mode that both find, with similar damping, is most likely real.</p>
<p><b>7 · Look at several responses</b> (◀ ▶), not only the best one. The valleys between the peaks should match
too.</p>
<p><b>8 · Keep both residuals on.</b> They stand for the modes outside the band.</p>
<p><b>9 · Watch the MPC.</b> With light damping it should be close to 1. A low value points to noise, a poor pole or a close
mode that was missed.</p>
<p><b>10 · Refine last,</b> once every visible mode in the band is picked. If a mode then moves a lot, one is probably
missing: unrefine and look again.</p>
<p><b>11 · Damping needs resolution.</b> A peak is about 2·ζ·f wide (1 % at 100 Hz: 2 Hz). With fewer than about 5
frequency lines across it, measure again with longer blocks.</p>"""
TYPES = {"Auto (from units)": None, "Acceleration": 2, "Velocity": 1, "Displacement": 0}


class _Signals(QObject):
    done = Signal(object)             # the result, or the exception
    progress = Signal(float)          # 0…1


class _Cancelled(Exception):
    pass


class _Job(QRunnable):
    """Runs fn(**kwargs, progress=...) in the background."""

    def __init__(self, fn, kwargs: Dict):
        super().__init__()
        self.setAutoDelete(False)
        self.fn, self.kwargs, self.signals = fn, kwargs, _Signals()
        self.cancel = False                     # set to stop at the next step

    def _progress(self, x: float):
        if self.cancel:
            raise _Cancelled
        self.signals.progress.emit(x)

    def run(self):
        try:
            res = self.fn(**self.kwargs, progress=self._progress)
        except Exception as e:
            res = e
        try:
            self.signals.done.emit(res)
        except RuntimeError:          # the window was closed meanwhile
            pass


class _FillButton(QPushButton):
    """Button that fills from left to right while its calculation runs. `idle`: style sheet when it does not
    run; `selector`: the state that is filled."""

    FILL = "{} {{ background: {}; color: white; border: 1px solid #2c6e49; border-radius: 3px }}"
    DELAY = 200                                 # ms: no flicker for quick calculations

    def __init__(self, text: str, base: str = "", selector: str = "QPushButton", filled: bool = False):
        super().__init__(text)
        self._base, self._selector = base, selector
        self._idle = base + (self.FILL.format(selector, SOLID["go"]) if filled else "")
        self._text, self._x, self._target = text, 0.0, 0.0
        self._wait = QTimer(self, singleShot=True, interval=self.DELAY)
        self._wait.timeout.connect(self._move)
        self._anim = QVariantAnimation(self, duration=250)
        self._anim.valueChanged.connect(self._paint)
        self.setStyleSheet(self._idle)

    def set_text(self, text: str):
        self._text = text
        self.setText(text)

    def start(self):
        self.finish()
        self._x = self._target = 0.0
        self.setMinimumHeight(self.sizeHint().height())     # the filled style is a little lower
        self._wait.start()

    def set_progress(self, x: float):
        self._target = x
        if not self._wait.isActive():
            self._move()

    def finish(self):
        self._wait.stop()
        self._anim.stop()
        self.setText(self._text)
        self.setStyleSheet(self._idle)

    def _move(self):
        self._anim.stop()
        self._anim.setStartValue(self._x)
        self._anim.setEndValue(self._target)
        self._anim.start()

    def _paint(self, x: float):
        self._x = x
        a = min(max(x, 0.0), 0.998)
        self.setText(f"{self._text} · {100 * x:.0f} %")
        self.setStyleSheet(self._base + self.FILL.format(
            self._selector, f"qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {SOLID['go']}, stop:{a:.4f} {SOLID['go']}, "
            f"stop:{a + 0.001:.4f} {FILL_REST}, stop:1 {FILL_REST})"))


class _RangeZoomBox(pg.ViewBox):
    """Shift + left drag zooms the x axis to the dragged range; everything else as usual."""

    def mouseDragEvent(self, ev, axis=None):
        if ev.button() != Qt.LeftButton or not ev.modifiers() & Qt.ShiftModifier or axis is not None:
            super().mouseDragEvent(ev, axis)
            return
        ev.accept()
        a, b = ev.buttonDownPos(), ev.pos()
        if not ev.isFinish():
            self.updateScaleBox(pg.Point(a.x(), 0), pg.Point(b.x(), self.height()))
            return
        self.rbScaleBox.hide()
        x0, x1 = sorted(self.mapToView(pg.Point(p)).x() for p in (a, b))
        if abs(a.x() - b.x()) > 5:
            self.setXRange(x0, x1, padding=0)


def _has_frfs(folder: str) -> bool:
    """A saved point with a hammer and at least one response (not time data only)."""
    try:
        run = scan_run(folder)
    except Exception:
        return False
    return run.ok and run.ref_i >= 0 and len(run.channels) > 1


def _same(a: Dict, b: Dict) -> bool:
    return a["method"] == b["method"] and a["order"] == b["order"] and abs(a["f_pole"] - b["f_pole"]) < 1e-9 * b["f_pole"]


class ModalFitTab(QWidget):
    fit_changed = Signal()              # self.fit is new (or None)
    model_opened = Signal()             # saved modes were opened to continue with them

    def __init__(self, parent=None):
        super().__init__(parent)
        self.data: Optional[modal.FRFData] = None
        self.poles: Optional[modal.Poles] = None
        self.picks: List[Dict] = []             # f, zeta, L, order, method, band, f_pole; sorted by f
        self.fit: Optional[modal.Fit] = None
        self._labels: Dict[str, tuple] = {}     # edited (responses, references) of these data sets
        self._stash: Dict[str, List[Dict]] = {}  # picks of the data sets opened in this session
        self._key = ""
        self._files: Dict[str, str] = {}        # where the modes of these data sets were saved or opened
        self._pending = ""                      # folder to open when the tab is shown next
        self._hover: Optional[tuple] = None     # ("pick" | "pole", index)
        self._busy = self._again = False
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(2)         # one pole fit and one refinement
        self._ref_job: Optional[_Job] = None
        self._tips: Optional[QDialog] = None
        self._timer = QTimer(self, singleShot=True, interval=150)
        self._timer.timeout.connect(self._start_job)

        lay = QVBoxLayout(self)
        lay.addLayout(self._build_top())
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self._build_left())
        split.addWidget(self._build_plots())
        split.setStretchFactor(1, 1)
        split.setSizes([330, 1070])
        lay.addWidget(split, 1)
        self.setAcceptDrops(True)
        for v in self.findChildren(pg.GraphicsView):        # let drops on the plots reach the tab
            v.setAcceptDrops(False)
        self._show_modes()
        self._set_ready(False)
        self._message("Choose a results folder (all its measurement points, or one), or drop a UFF file with FRFs or saved modes (.json) here.")

    # ------------------------------------------------------------------ construction
    def _build_top(self) -> QHBoxLayout:
        self.folder = QLineEdit()
        self.folder.setPlaceholderText("A run folder, a folder containing run folders, or a UFF file with FRFs")
        self.folder.returnPressed.connect(self.rescan)
        browse = QToolButton(text="…")
        browse.clicked.connect(self._browse)
        scan = QPushButton("↻ Scan")
        scan.clicked.connect(self.rescan)
        uff = QPushButton("UFF file…")
        uff.setToolTip("Open the FRFs (dataset 58) of any UFF file; several references are supported")
        uff.clicked.connect(self._browse_uff)
        self.run_sel = QComboBox()
        self.run_sel.setToolTip("Runs with FRFs. Harmonic and phase-quadrature runs have none and are not listed.")
        self.run_sel.currentIndexChanged.connect(self._load_selected)
        self.est = QComboBox()
        self.est.setToolTip("FRF estimator to fit")
        self.est.currentIndexChanged.connect(self._data_changed)
        self.resp_btn = QToolButton(popupMode=QToolButton.InstantPopup)
        self.resp_btn.setToolTip("Responses used for the indicator functions and the fit")
        self.resp_menu = QMenu(self)
        self.resp_btn.setMenu(self.resp_menu)
        h = QHBoxLayout()
        h.addWidget(QLabel("<b>Folder</b>"))
        h.addWidget(self.folder, 1)
        for w in (browse, scan, uff, QLabel("Run")):
            h.addWidget(w)
        h.addWidget(self.run_sel, 1)
        h.addWidget(self.est)
        h.addWidget(self.resp_btn)
        self.b_labels = QPushButton("Labels…")
        self.b_labels.setToolTip("Change names, node IDs and directions of the responses and references")
        self.b_labels.clicked.connect(self._edit_labels)
        h.addWidget(self.b_labels)
        self.b_tips = QPushButton("Tips/Tricks")
        self.b_tips.setCheckable(True)
        self.b_tips.setToolTip("Good practice for modal fitting. The window can stay open while you work.")
        self.b_tips.toggled.connect(self._show_tips)
        h.addWidget(self.b_tips)
        return h

    def hideEvent(self, ev):
        super().hideEvent(ev)
        if not ev.spontaneous():                            # another tab, or the program closes (not minimised)
            self.b_tips.setChecked(False)

    def _show_tips(self, on: bool):
        if self._tips is None:
            self._tips = d = QDialog(self)
            d.setWindowTitle("Tips for modal fitting")
            text = QLabel(TIPS, wordWrap=True)
            text.setFixedWidth(430)
            QVBoxLayout(d).addWidget(text)
            d.finished.connect(lambda: self.b_tips.setChecked(False))
            d.adjustSize()
            at = self.b_tips.mapToGlobal(self.b_tips.rect().bottomRight())
            d.move(at.x() - d.width(), at.y() + 6)
        self._tips.setVisible(on)

    def _spin(self, lo, hi, val, step=1.0, dec=None, suffix="", tip="", slot=None):
        s = QSpinBox() if dec is None else QDoubleSpinBox(decimals=dec)
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setValue(val)
        s.setSuffix(suffix)
        s.setToolTip(tip)
        s.setKeyboardTracking(False)
        if slot:
            s.valueChanged.connect(slot)
        return s

    @staticmethod
    def _row(*widgets) -> QHBoxLayout:
        h = QHBoxLayout()
        h.setSpacing(5)
        for w in widgets:
            if isinstance(w, str):
                h.addWidget(QLabel(w))
            else:
                h.addWidget(w, 0 if isinstance(w, QCheckBox) else 1)
        return h

    def _build_left(self) -> QWidget:
        self.f_lo = self._spin(0, 1e6, 0, 1, 2, " Hz", "Lower band limit (or drag the line on the plot)",
                               self._band_from_spins)
        self.f_hi = self._spin(0, 1e6, 0, 1, 2, " Hz", "Upper band limit (or drag the line on the plot)",
                               self._band_from_spins)
        self.method = QComboBox()
        self.method.addItems(list(modal.METHODS))
        self.method.setToolTip("<br>".join(f"<b>{n}</b>: {modal.METHOD_TIPS[k]}" for n, k in modal.METHODS.items())
                               + "<br>If two methods agree on a mode, it is most likely real.")
        for i, k in enumerate(modal.METHODS.values()):
            self.method.setItemData(i, modal.METHOD_TIPS[k], Qt.ToolTipRole)
        self.max_order = self._spin(2, 200, 40, 2, tip="Highest model order. An order n describes up to n/2 modes "
                                    "(PolyMAX and PTD: per reference).", slot=self._refit)
        self.step = self._spin(1, 20, 2, 1, tip="Increment of the model order", slot=self._refit)
        self.f_tol = self._spin(0.01, 20, 1, 0.1, 2, " %", "Frequency change to the next lower order", self._refit)
        self.z_tol = self._spin(0.1, 100, 5, 1, 1, " %", "Damping change to the next lower order (relative)",
                                self._refit)
        self.z_max = self._spin(0.1, 100, 20, 1, 1, " %", "Hide poles with more damping than this", self._draw_poles)
        self.show_unstable = QCheckBox("unstable")
        self.show_unstable.setChecked(True)
        self.show_unstable.setToolTip("Also show poles that are not stable in both frequency and damping")
        self.show_unstable.toggled.connect(self._draw_poles)
        self.frf_type = QComboBox()
        self.frf_type.addItems(list(TYPES))
        self.frf_type.setToolTip("What the motion responses measure. Auto reads it from the units (g, m/s², m/s, mm, …).")
        self.shape_type = QComboBox()
        self.shape_type.addItems(["Complex", "Real (normal)"])
        self.shape_type.setToolTip("Complex: general viscous damping. Real: proportional damping, normal modes.")
        self.res_lo, self.res_hi = QCheckBox("low"), QCheckBox("high")
        for cb, what in ((self.res_lo, "below"), (self.res_hi, "above")):
            cb.setChecked(True)
            cb.setToolTip(f"Residual term for the modes {what} the band")
            cb.toggled.connect(self._update_fit)
        self.method.currentIndexChanged.connect(self._refit)
        self.frf_type.currentIndexChanged.connect(self._data_changed)
        self.shape_type.currentIndexChanged.connect(self._update_fit)

        self.stab = _FillButton("Stabilization diagram", "QPushButton { padding: 6px; font-weight: bold } ",
                                "QPushButton:checked", filled=True)
        self.stab.setCheckable(True)
        self.stab.setToolTip("Fit poles of increasing order in the band and show them on the plot.\n"
                             "While it is on, the diagram follows every change of the band and the settings.")
        self.stab.toggled.connect(self._stab_toggled)

        form = QFormLayout()
        form.setVerticalSpacing(5)
        form.addRow("Band", self._row(self.f_lo, "–", self.f_hi))
        form.addRow("Fit", self.method)
        form.addRow("Order", self._row("max", self.max_order, "step", self.step))
        form.addRow("Stable if", self._row("Δf <", self.f_tol, "Δζ <", self.z_tol))
        form.addRow("Show", self._row("ζ <", self.z_max, self.show_unstable))
        form.addRow(self.stab)
        line = QFrame(frameShape=QFrame.HLine, frameShadow=QFrame.Sunken)
        form.addRow(line)
        form.addRow("FRF type", self.frf_type)
        form.addRow("Shapes", self.shape_type)
        form.addRow("Residuals", self._row(self.res_lo, self.res_hi, ""))

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Mode", "f (Hz)", "ζ (%)", "MPC", "Order"])
        self.table.horizontalHeaderItem(3).setToolTip("Modal phase collinearity: 1 = all points move in or out of "
                                                      "phase; low values point to noise or a poor pole")
        self.table.horizontalHeaderItem(4).setToolTip("Model order the pole was picked at; * = refined")
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setMinimumHeight(120)
        self.table.itemSelectionChanged.connect(self._mode_selected)
        self.table.cellDoubleClicked.connect(self._zoom_mode)
        QShortcut(QKeySequence.Delete, self.table, self._remove_selected, context=Qt.WidgetShortcut)
        self.b_del = QPushButton("Remove")
        self.b_del.setToolTip("Remove the selected mode (Delete), or click its pole again")
        self.b_del.clicked.connect(self._remove_selected)
        self.b_clear = QPushButton("Clear")
        self.b_clear.clicked.connect(self._clear)
        self.b_refine = _FillButton("Refine")
        self.b_refine.setToolTip("Adjust frequency and damping of all picked modes together so that the synthesized FRFs "
                                 "match the measured ones best (nonlinear least squares).\nImproves the damping of noisy "
                                 "data. Pick every visible mode in the band first. Click again to stop it, or afterwards to undo it.")
        self.b_refine.clicked.connect(self._refine)
        self.b_save = QPushButton("💾 Save modes…")
        self.b_save.setToolTip("Save frequencies, damping and mode shapes as JSON, CSV and UFF 55")
        self.b_save.clicked.connect(self._save)
        self.b_open = QPushButton("Open modes…")
        self.b_open.setToolTip("Open saved modes (.json) with their FRFs, band and settings, and continue with them")
        self.b_open.clicked.connect(self._browse_model)
        self.hint = QLabel(wordWrap=True)

        self.p_shape = pg.PlotWidget()
        self.p_shape.setMinimumHeight(110)
        self.p_shape.setMaximumHeight(170)
        self.p_shape.setMouseEnabled(x=False, y=False)
        self.p_shape.setMenuEnabled(False)
        self.p_shape.hideButtons()
        self.p_shape.setYRange(-1.05, 1.05)
        self.p_shape.showGrid(y=True, alpha=0.3)
        self.p_shape.getAxis("left").setWidth(34)
        self.p_shape.setToolTip("Mode shape of the selected mode: real part at every response, largest = ±1 "
                                "(per unit when units are mixed)")
        self.bars = pg.BarGraphItem(x=[0], height=[0], width=0.6, brush=pg.mkBrush(C.blue), pen=pg.mkPen(None))
        self.p_shape.addItem(self.bars)

        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 4, 0)
        v.addLayout(form)
        v.addWidget(self.table, 1)
        v.addLayout(self._row(self.b_refine, self.b_del, self.b_clear))
        v.addLayout(self._row(self.b_save, self.b_open))
        v.addWidget(self.hint)
        v.addWidget(self.p_shape)
        w.setMinimumWidth(300)
        return w

    def _build_plots(self) -> QWidget:
        # ---------------- MIF + stabilization diagram
        self.p_mif = pg.PlotWidget(viewBox=_RangeZoomBox())
        pi = self.p_mif.getPlotItem()
        pi.setMouseEnabled(x=True, y=False)                 # wheel and drag work along the frequency axis
        pi.vb.setAutoVisible(y=True)
        self.region = pg.LinearRegionItem(brush=self._tint(C.blue, 26), hoverBrush=self._tint(C.blue, 26),
                                          pen=pg.mkPen(C.blue, width=3), hoverPen=pg.mkPen(C.orange, width=5))
        self.region.movable = False                         # the lines move, the area between them pans
        self.region.setZValue(-10)
        self.region.sigRegionChanged.connect(self._band_dragged)
        self.region.sigRegionChangeFinished.connect(self._band_changed)
        self.p_mif.addItem(self.region, ignoreBounds=True)
        self.vb2 = pg.ViewBox(enableMenu=False)             # poles: frequency vs. model order
        self.vb2.setZValue(-200)                            # below the main view, which gets the mouse
        self.vb2.setXLink(pi.vb)
        pi.scene().addItem(self.vb2)
        pi.vb.sigResized.connect(self._sync_views)
        right = pi.getAxis("right")
        right.linkToView(self.vb2)
        right.enableAutoSIPrefix(False)
        self.mif_curves: List[pg.PlotDataItem] = []
        kw = dict(pen=None, symbolBrush=None, pxMode=True)
        self.pole_items = {
            modal.UNSTABLE: pg.PlotDataItem([], [], symbol="x", symbolSize=6, symbolPen=pg.mkPen(C.muted), **kw),
            modal.FREQ_STABLE: pg.PlotDataItem([], [], symbol="t1", symbolSize=8, symbolPen=pg.mkPen(C.amber), **kw),
            modal.STABLE: pg.PlotDataItem([], [], symbol="o", symbolSize=9, symbolPen=pg.mkPen(C.ok, width=1.5), **kw)}
        self.pick_item = pg.PlotDataItem([], [], pen=None, symbol="d", symbolSize=15, symbolPen=pg.mkPen(C.plot_bg),
                                         symbolBrush=pg.mkBrush(C.red))
        self.hover_item = pg.PlotDataItem([], [], pen=None, symbol="o", symbolSize=19, symbolBrush=None,
                                          symbolPen=pg.mkPen(C.red, width=2))
        for it in (*self.pole_items.values(), self.pick_item, self.hover_item):
            self.vb2.addItem(it)
        self.vb2.setMouseEnabled(x=False, y=False)
        pi.scene().sigMouseMoved.connect(self._mouse_moved)
        pi.scene().sigMouseClicked.connect(self._mouse_clicked)

        # ---------------- measured and synthesized FRF
        self.p_mag, self.p_ph = pg.PlotWidget(), pg.PlotWidget()
        self.p_mag.setLogMode(y=True)
        self.p_mag.getPlotItem().vb.setAutoVisible(y=True)
        self.p_ph.setLabel("left", "Phase", "°")
        self.p_ph.setYRange(-180, 180)
        self.p_ph.getAxis("left").setTicks([[(a, f"{a}") for a in (-180, -90, 0, 90, 180)]])
        self.p_ph.setLabel("bottom", "Frequency", "Hz")
        self.p_mag.addLegend(offset=(-10, 10))
        self.c_mag = self.p_mag.plot(pen=pg.mkPen(C.blue, width=1.5), name="measured")
        self.c_mag_s = self.p_mag.plot(pen=pg.mkPen(C.red, width=2, style=Qt.DashLine), name="synthesized")
        self.c_ph = self.p_ph.plot(pen=pg.mkPen(C.blue, width=1.2))
        self.c_ph_s = self.p_ph.plot(pen=pg.mkPen(C.red, width=2, style=Qt.DashLine))
        for c in (self.c_mag_s, self.c_ph_s):
            c.opts["connect"] = "finite"
        self.mode_lines: List[tuple] = []                   # (plot, InfiniteLine, pick number)
        for p in (self.p_mif, self.p_mag, self.p_ph):
            p.showGrid(x=True, y=True, alpha=0.3)
            p.getAxis("bottom").enableAutoSIPrefix(False)
            p.getAxis("left").enableAutoSIPrefix(False)
            p.getAxis("left").setWidth(AXIS_W)
            p.getPlotItem().showAxis("right")
            p.getAxis("right").setWidth(RIGHT_W)
            p.getAxis("right").setStyle(showValues=False)
        for p in (self.p_mag, self.p_ph):
            p.setXLink(self.p_mif)
        self.p_mag.getAxis("bottom").setStyle(showValues=False)     # same axis as the phase plot below
        self.p_mif.hideButtons()

        # ---------------- headers
        self.mif_group = QButtonGroup(self)
        h1 = QHBoxLayout()
        seg = QHBoxLayout()
        seg.setSpacing(0)
        for i, (k, tip) in enumerate(modal.MIFS.items()):
            b = QToolButton(text=k, checkable=True)
            b.setToolTip(tip)
            b.setStyleSheet("QToolButton { padding: 4px 11px; border: 1px solid palette(mid); font-weight: bold }"
                            "QToolButton:checked { background: palette(highlight); color: palette(highlighted-text) }")
            self.mif_group.addButton(b, i)
            seg.addWidget(b)
        self.mif_group.button(0).setChecked(True)
        self.mif_group.idClicked.connect(self._draw_mif)
        self.info = QLabel()
        self.info.setMinimumWidth(50)
        tip = "\nChanges only the view, never the band or the poles. Shift+drag on the plot zooms to any range."
        self.b_mode, b_band, b_full = QPushButton("Mode"), QPushButton("Band"), QPushButton("Full")
        self.b_mode.setToolTip("Zoom to the mode selected in the table (or double-click its row)" + tip)
        b_band.setToolTip("Show the whole fit band" + tip)
        b_full.setToolTip("Show the whole frequency range" + tip)
        self.b_mode.setEnabled(False)
        self.b_mode.clicked.connect(self._zoom_mode)
        b_band.clicked.connect(self._zoom_band)
        b_full.clicked.connect(self._zoom_full)
        exp = QPushButton("📷 Export image…")
        exp.clicked.connect(lambda: export_dialog(self, self.plots, self._default_path("modal_fit") + ".png"))
        h1.addLayout(seg)
        h1.addSpacing(8)
        h1.addWidget(self.info, 1)
        for b in (QLabel("Zoom"), self.b_mode, b_band, b_full, exp):
            h1.addWidget(b)

        self.resp_sel, self.ref_sel = QComboBox(), QComboBox()
        self.resp_sel.currentIndexChanged.connect(self._draw_frf)
        self.ref_sel.currentIndexChanged.connect(self._draw_frf)
        prev, nxt = QToolButton(text="◀"), QToolButton(text="▶")
        prev.setToolTip("Previous response")
        nxt.setToolTip("Next response")
        prev.clicked.connect(lambda: self._step_response(-1))
        nxt.clicked.connect(lambda: self._step_response(1))
        self.ref_label = QLabel(" / ")
        self.quality = QLabel()
        h2 = QHBoxLayout()
        h2.addWidget(QLabel("<b>FRF</b>"))
        h2.addWidget(prev)
        h2.addWidget(self.resp_sel, 1)
        h2.addWidget(nxt)
        h2.addWidget(self.ref_label)
        h2.addWidget(self.ref_sel, 1)
        h2.addWidget(self.quality, 2)
        low = QWidget()
        lv = QVBoxLayout(low)
        lv.setContentsMargins(0, 2, 0, 0)
        lv.addLayout(h2)
        inner = QSplitter(Qt.Vertical)
        inner.addWidget(self.p_mag)
        inner.addWidget(self.p_ph)
        inner.setSizes([210, 140])
        lv.addWidget(inner, 1)
        self.plots = QSplitter(Qt.Vertical)
        self.plots.addWidget(self.p_mif)
        self.plots.addWidget(low)
        self.plots.setSizes([420, 370])
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.addLayout(h1)
        v.addWidget(self.plots, 1)
        self._ready_widgets = [self.region, *self.mif_group.buttons(), b_band, b_full, exp, prev, nxt, self.stab,
                               self.f_lo, self.f_hi, self.est, self.resp_btn, self.b_labels, self.resp_sel, self.ref_sel]
        return w

    @staticmethod
    def _tint(color: str, alpha: int):
        q = QColor(color)
        q.setAlpha(alpha)
        return pg.mkBrush(q)

    def _set_ready(self, on: bool):
        for w in self._ready_widgets:
            w.setVisible(on) if w is self.region else w.setEnabled(on)

    # ------------------------------------------------------------------ choosing the data set
    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Results folder", self.folder.text() or os.getcwd())
        if d:
            self.open_folder(d)

    def _browse_uff(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open FRFs", self.folder.text(),
                                           "Universal files (*.uff *.unv *.uf);;All files (*)")
        if p:
            self.open_uff(p)

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls() and ev.mimeData().urls()[0].isLocalFile():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        path = ev.mimeData().urls()[0].toLocalFile()
        ev.acceptProposedAction()
        if os.path.isdir(path):
            self.open_folder(path)
        else:
            self.open_uff(path)

    def open_folder(self, folder: str):
        self.folder.setText(folder)
        self.rescan()

    def offer_run(self, folder: str):
        """A folder to open the next time the tab is shown, unless modes are being picked here."""
        self._pending = folder

    def showEvent(self, ev):
        super().showEvent(ev)
        folder, self._pending = self._pending, ""
        if folder and not self.picks and os.path.isdir(folder):
            QTimer.singleShot(0, lambda: self.open_folder(folder))

    def rescan(self):
        path = self.folder.text().strip().strip('"')
        if os.path.isfile(path):                        # a UFF file typed or pasted instead of a folder
            self.open_uff(path)
            return
        path = os.path.abspath(path) if path else ""    # one name per data set, also in workspaces
        runs = [r for r in find_runs(path) if _has_frfs(r)]
        self.run_sel.blockSignals(True)
        self.run_sel.clear()
        if len(runs) > 1:                               # roving hammer: every point is one reference
            self.run_sel.addItem(f"[all {len(runs)} points] {os.path.basename(os.path.normpath(path))}", path)
            self.run_sel.setItemData(0, "All measurement points of this folder as one FRF matrix: one reference "
                                     "per hammer position (roving hammer), or more responses (roving sensors).",
                                     Qt.ToolTipRole)
        for r in runs:
            self.run_sel.addItem(f"[point] {os.path.basename(os.path.normpath(r))}", r)
        self.run_sel.blockSignals(False)
        if runs:
            self._load_selected()
        else:
            self._no_data("No measurement points with FRFs here (a point needs a hammer and at least one response "
                          "channel). Choose a results folder or a UFF file.")

    def _browse_model(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open saved modes", self.data.folder if self.data else
                                           os.path.dirname(self.folder.text()), "Modal model (*.json)")
        if p:
            self.open_model(p)

    def open_model(self, path: str):
        """Saved modes with their FRFs, labels, band and settings, to continue picking."""
        name = os.path.basename(path)
        try:
            model = modal.load_model(path)
            if model.get("format") not in modal.MODEL_FORMATS or not model["modes"]:
                raise ValueError("no modes")
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            QMessageBox.warning(self, "Open modes", f"{name} is not a file saved with 'Save modes…'.")
            return
        src = modal.find_data(path, model)
        if not src:
            uff = model["source"].get("frfs") == "UFF file"
            QMessageBox.information(self, "Open modes", f"The FRFs of these modes ({model['source'].get('name', '')}) are not "
                                    f"where they were. Please choose the {'UFF file' if uff else 'run folder'}.")
            here = os.path.dirname(path)
            src = QFileDialog.getOpenFileName(self, "FRFs of the saved modes", here,
                                              "Universal files (*.uff *.unv *.uf);;All files (*)")[0] if uff else \
                QFileDialog.getExistingDirectory(self, "Run folder of the saved modes", here)
            if not src:
                return
        key = next((k for k in {self._key, *self._stash} if k and os.path.abspath(k) == os.path.abspath(src)), src)
        old = self.picks if key == self._key else self._stash.get(key, [])
        if old and QMessageBox.question(self, "Open modes", f"Replace the {len(old)} mode(s) picked on these FRFs with the "
                                        f"{len(model['modes'])} saved in {name}?") != QMessageBox.Yes:
            return
        labels = self._labels.pop(key, None)            # the file has its own
        self._open(key)
        if self._key != key:                            # not readable: the reason is shown
            return
        try:
            used = modal.restore(model, self.data)
        except ValueError as e:
            if labels:
                self.set_labels(*labels)
            QMessageBox.warning(self, "Open modes", str(e))
            return
        self._labels[key] = (self.data.responses, self.data.references)
        self._restore_settings(model, used)
        self._fill_dofs()
        self.picks = []
        self._data_changed()
        self.picks = modal.saved_picks(model, self.H, self.deriv, self.data.freqs, self.data.references)
        self._files[key] = path
        self._picks_changed(select=0)
        self.stab.setChecked(True)
        self._refit()
        self._zoom_band()
        self.hint.setText(f"<span style='color:{C.ok}'>Opened {len(self.picks)} mode(s) from {name}.</span> "
                          + (self.fit.note if self.fit is not None else ""))
        self.hint.setVisible(True)
        self.model_opened.emit()

    def _restore_settings(self, model: Dict, used: List[int]):
        """Widgets as they were when the modes were saved, without any calculation."""
        s, modes = model.get("settings", {}), model["modes"]
        last = max(modes, key=lambda q: q["order"], default={"order": 0, "method": None})
        band = s.get("band_Hz") or modes[-1]["band_Hz"]
        combos = ((self.est, model["source"].get("estimator")), (self.frf_type, s.get("frf_type")),
                  (self.method, s.get("method") or last["method"]))
        spins = ((self.max_order, s.get("max_order") or max(self.max_order.value(), last["order"])),
                 (self.step, s.get("order_step")), (self.f_tol, s.get("f_tolerance_percent")),
                 (self.z_tol, s.get("damping_tolerance_percent")), (self.z_max, s.get("max_damping_percent")))
        checks = ((self.res_lo, s.get("lower_residual")), (self.res_hi, s.get("upper_residual")))
        for w in (*(x[0] for x in combos + spins + checks), self.shape_type, self.region, *self._resp_actions()):
            w.blockSignals(True)
        for w, v in combos:
            if v and w.findText(v) >= 0:
                w.setCurrentText(v)
        for w, v in spins:
            if v is not None:
                w.setValue(v)
        for w, v in checks:
            if v is not None:
                w.setChecked(v)
        self.shape_type.setCurrentIndex(int(bool(s.get("real_modes"))))
        for i, (a, r) in enumerate(zip(self._resp_actions(), self.data.responses)):
            a.setChecked(i in used)
            a.setText(self._resp_text(r))
        self.region.setRegion(tuple(band))
        for w in (*(x[0] for x in combos + spins + checks), self.shape_type, self.region, *self._resp_actions()):
            w.blockSignals(False)
        self._spins_from_region()

    def open_uff(self, path: str):
        if path.lower().endswith(".json"):              # dropped or typed like a UFF file
            self.open_model(path)
        else:
            self._open(path)

    def _open(self, path: str):
        """Show a UFF file or a run folder."""
        path = os.path.abspath(path)
        self.run_sel.blockSignals(True)
        if self.run_sel.findData(path) < 0:
            kind = ("point" if is_run(path) else "all points") if os.path.isdir(path) else "UFF"
            self.run_sel.addItem(f"[{kind}] {os.path.basename(os.path.normpath(path))}", path)
        self.run_sel.setCurrentIndex(self.run_sel.findData(path))
        self.run_sel.blockSignals(False)
        self._load_selected()

    def _load_selected(self, *_):
        path = self.run_sel.currentData()
        if not path:
            return
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if not os.path.isdir(path):
                data = modal.load_uff(path)
            elif is_run(path):
                data = modal.load_run(scan_run(path))
            else:
                data = modal.load_runs([scan_run(r) for r in find_runs(path) if _has_frfs(r)])
        except Exception as e:
            self._no_data(f"{os.path.basename(os.path.normpath(path))}: {e}")
            return
        finally:
            QGuiApplication.restoreOverrideCursor()
        self._set_data(path, data)

    def _stash_picks(self):
        if self._key:
            self._stash[self._key] = self.picks

    def _no_data(self, why: str):
        self._stash_picks()
        self._key, self.data, self.poles, self.fit, self.picks = "", None, None, None, []
        self.stab.setChecked(False)
        for c in (self.c_mag, self.c_ph, *self.mif_curves):
            c.setData([], [])
        self.quality.setText("")
        self._set_ready(False)
        self._draw_poles()
        self._show_modes()
        self._message(f"<span style='color:{C.red}'>{why}</span>")

    def _set_data(self, key: str, data: modal.FRFData):
        self._stash_picks()
        self._key, self.data, self.poles = key, data, None
        lab = self._labels.get(key)                     # the file may have changed since a workspace was saved
        if lab and (len(lab[0]), len(lab[1])) != (len(data.responses), len(data.references)):
            del self._labels[key]
        self.picks = self._stash.get(key, [])
        if any(np.size(q["L"]) != len(data.references) for q in self.picks):
            self._repick()
        cur = self.est.currentText()
        self.est.blockSignals(True)
        self.est.clear()
        self.est.addItems(list(data.H))
        self.est.setCurrentText(cur)
        self.est.blockSignals(False)
        if key in self._labels:
            data.responses, data.references = self._labels[key]
        self._fill_responses()
        self._fill_dofs()
        multi = len(data.references) > 1
        self.ref_sel.setVisible(multi)
        self.ref_label.setVisible(multi)
        # band: the picks' last one, else the run's excitation band inside the measured range
        f = data.freqs
        lo, hi = self.picks[-1]["band"] if self.picks else (data.band or (f[0], f[-1]))
        lo, hi = max(lo, f[0]), min(hi, f[-1])
        if hi <= lo:
            lo, hi = f[0], f[-1]
        self.region.blockSignals(True)
        self.region.setBounds((f[0], f[-1]))
        self.region.setRegion((lo, hi))
        self.region.blockSignals(False)
        self._set_ready(True)
        self._spins_from_region()
        self._draw_poles()
        self._data_changed()
        self._zoom_band()

    def _repick(self):
        """Points were added to or removed from the folder: the modes stay, their participation is fitted anew."""
        d, q, n = self.data, self.picks, len(self.picks)
        units = [r["units"] for r in d.responses]
        rows = [i for i, u in enumerate(units) if u == max(units, key=units.count)]
        try:
            L = modal.participation([x["f"] for x in q], [x["zeta"] for x in q], [x["band"] for x in q],
                                    next(iter(d.H.values()))[rows], d.derivatives()[rows], d.freqs)
            self.picks = [{**x, "L": v} for x, v in zip(q, L)]
            note = f"The number of points has changed: the {n} picked mode(s) were kept."
        except (ValueError, IndexError, np.linalg.LinAlgError):
            self.picks = []
            note = f"The points have changed: the {n} picked mode(s) do not fit any more."
        d.note = f"{d.note} {note}".strip()

    def _fill_dofs(self):
        for combo, rows in ((self.resp_sel, self.data.responses), (self.ref_sel, self.data.references)):
            cur = combo.currentIndex()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems([modal.label(r) for r in rows])
            combo.setCurrentIndex(cur if 0 <= cur < len(rows) else 0)
            combo.blockSignals(False)

    @staticmethod
    def _resp_text(r: Dict) -> str:
        return f"{modal.label(r)}  [{r['units']}]"

    def _edit_labels(self):
        if self.data is None:
            return
        dlg = LabelDialog(self, self.data, self.est.currentText())
        if dlg.exec():
            self.set_labels(*dlg.labels())

    def set_labels(self, responses: List[Dict], references: List[Dict]):
        """New names, nodes and directions. Poles, picks and the band stay; the shapes are scaled anew,
        because the drive point can change."""
        self.data.responses, self.data.references = responses, references
        self._labels[self._key] = (responses, references)
        for a, r in zip(self._resp_actions(), responses):
            a.setText(self._resp_text(r))
        self.resp = [responses[i] for i in self.idx]
        self._fill_dofs()
        self._update_fit()

    def _fill_responses(self):
        """Checkable list; by default the largest group of responses with the same units."""
        self.resp_menu.clear()
        units = [r["units"] for r in self.data.responses]
        main = max(dict.fromkeys(units), key=units.count)
        for r in self.data.responses:
            a = QAction(self._resp_text(r), self.resp_menu, checkable=True)
            a.setChecked(r["units"] == main)
            a.toggled.connect(self._responses_toggled)
            self.resp_menu.addAction(a)
        if len(units) > 1:
            self.resp_menu.addSeparator()
            self.resp_menu.addAction("All", lambda: self._check_responses(True))

    def _check_responses(self, on: bool):
        for a in self._resp_actions():
            a.blockSignals(True)
            a.setChecked(on)
            a.blockSignals(False)
        self._data_changed()

    def _resp_actions(self):
        return self.resp_menu.actions()[:len(self.data.responses)]

    def _responses_toggled(self, on: bool):
        if not on and not any(a.isChecked() for a in self._resp_actions()):
            self.sender().setChecked(True)              # keep at least one
            return
        self._data_changed()

    def _data_changed(self, *_):
        """Another data set, estimator, response selection or FRF type."""
        if self.data is None:
            return
        idx = [i for i, a in enumerate(self._resp_actions()) if a.isChecked()]
        self.idx = np.array(idx)
        self.resp_btn.setText(f"{len(idx)} of {len(self.data.responses)} responses ")
        self.H = self.data.H[self.est.currentText()][idx]
        self.deriv = self.data.derivatives(TYPES[self.frf_type.currentText()])[idx]
        self.resp = [self.data.responses[i] for i in idx]
        self.Hb = modal.balance(self.H, [r["units"] for r in self.resp])
        self.fit = None                                 # belongs to the previous data
        self._draw_mif()
        self._update_fit()
        self._refit()
        self._message()

    # ------------------------------------------------------------------ frequency band
    def band(self):
        return tuple(float(x) for x in self.region.getRegion())

    def _spins_from_region(self):
        for s, v in zip((self.f_lo, self.f_hi), self.band()):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)

    def _band_dragged(self):
        self._spins_from_region()

    def _band_from_spins(self, *_):
        if self.data is None:
            return
        lo, hi, (a, b), f = self.f_lo.value(), self.f_hi.value(), self.band(), self.data.freqs
        if lo >= hi:                                    # one limit was moved past the other: shift the band
            lo, hi = (lo, lo + b - a) if self.sender() is self.f_lo else (hi - (b - a), hi)
        lo, hi = max(lo, f[0]), min(hi, f[-1])
        if lo < hi:
            self.region.setRegion((lo, hi))
        self._spins_from_region()

    def _band_changed(self):
        if self.data is None:
            return
        self._adopt_band()
        self._update_fit()
        self._refit()

    def _adopt_band(self):
        """Modes inside the current band are fitted over it; the others keep the band they were picked in."""
        b = self.band()
        for q in self.picks:
            if b[0] <= q["f"] <= b[1]:
                q["band"] = b

    def _zoom_mode(self, *_):
        """The selected mode and its close neighbours: ±10 half-bandwidths (ζ f), at least ±6 lines."""
        r = self.table.currentRow()
        if self.data is None or not 0 <= r < len(self.picks):
            return
        q, f = self.picks[r], self.data.freqs
        i = int(np.clip(np.searchsorted(f, q["f"]), 1, f.size - 1))
        half = max(10 * q["zeta"] * q["f"], 6 * (f[i] - f[i - 1]))
        self.p_mif.setXRange(q["f"] - half, q["f"] + half, padding=0)

    def _zoom_band(self):
        self.p_mif.setXRange(*self.band(), padding=0.06)

    def _zoom_full(self):
        if self.data is not None:
            self.p_mif.setXRange(self.data.freqs[0], self.data.freqs[-1], padding=0.02)

    def _sync_views(self):
        vb = self.p_mif.getPlotItem().vb
        self.vb2.setGeometry(vb.sceneBoundingRect())
        self.vb2.linkedViewChanged(vb, self.vb2.XAxis)

    # ------------------------------------------------------------------ stabilization diagram
    def _stab_toggled(self, on: bool):
        ax = self.p_mif.getAxis("right")
        ax.setStyle(showValues=on)
        ax.setLabel("Model order" if on else "")
        ax.setWidth(RIGHT_W)
        if on:
            self._start_job()
        elif self._busy:                        # switched off: stop the calculation
            self._again = self._job.cancel = True
            self.stab.finish()
        self._draw_poles()
        self._message()

    def _refit(self, *_):
        if self.data is not None and self.stab.isChecked():
            self._timer.start()

    def _start_job(self):
        if self.data is None or not self.stab.isChecked():
            return
        if self._busy:                                  # run again with the newest settings
            self._again = self._job.cancel = True
            return
        self._busy, self._again = True, False
        self._job_key = self._key
        self._job_method = self.method.currentText()
        self._job = _Job(modal.stabilization, dict(freqs=self.data.freqs, H=self.Hb, deriv=self.deriv, band=self.band(),
                                  max_order=self.max_order.value(), step=self.step.value(),
                                  method=modal.METHODS[self._job_method], f_tol=self.f_tol.value() / 100,
                                  z_tol=self.z_tol.value() / 100))
        self._job.signals.done.connect(self._job_done, Qt.QueuedConnection)
        self._job.signals.progress.connect(self.stab.set_progress, Qt.QueuedConnection)
        self.stab.start()
        self._message("Fitting poles…")
        self._pool.start(self._job)

    def _job_done(self, res):
        self._busy = False
        self.stab.finish()
        if self._again or self._job_key != self._key:   # outdated: settings or data set changed meanwhile
            self._start_job()
            return
        failed = isinstance(res, Exception)
        self.poles = None if failed else res
        self.poles_method = self._job_method
        self._draw_poles()
        self._message(f"<span style='color:{C.red}'>{res}</span>" if failed else "")

    def shutdown(self):
        """Wait for a running pole fit (called when the app closes)."""
        self._again = False
        if self._busy:
            self._job.cancel = True
        self._stop_refine()
        self._timer.stop()
        self._pool.waitForDone(10000)

    def _draw_poles(self, *_):
        self._hover = None
        self.hover_item.setData([], [])
        on = self.stab.isChecked() and self.poles is not None
        if on:
            p = self.poles
            self.vis = np.flatnonzero((p.zeta * 100 <= self.z_max.value())
                                      & ((p.status == modal.STABLE) | self.show_unstable.isChecked()))
        else:
            self.vis = np.zeros(0, int)
        for st, item in self.pole_items.items():
            i = self.vis[self.poles.status[self.vis] == st] if on else []
            item.setData(self.poles.f[i], self.poles.order[i].astype(float)) if len(i) else item.setData([], [])
        # picked poles stay visible on the diagram, also those from other bands or settings
        show = self.picks if self.stab.isChecked() else []
        self.pick_item.setData([q["f"] for q in show], [float(q["order"]) for q in show])
        top = max([self.max_order.value(), *(q["order"] for q in show)])
        self.vb2.setYRange(0, 1.06 * top, padding=0)
        self._sync_views()

    # ------------------------------------------------------------------ picking
    def _nearest(self, scene_pos) -> Optional[tuple]:
        vb = self.p_mif.getPlotItem().vb
        rect = vb.sceneBoundingRect()
        if not self.stab.isChecked() or not rect.contains(scene_pos):
            return None
        (x0, x1), (y0, y1) = self.vb2.viewRange()

        def closest(f, o):
            if not len(f):
                return None
            dx = rect.left() + (np.asarray(f) - x0) / (x1 - x0) * rect.width() - scene_pos.x()
            dy = rect.bottom() - (np.asarray(o, float) - y0) / (y1 - y0) * rect.height() - scene_pos.y()
            d = np.hypot(dx, dy)
            i = int(np.argmin(d))
            return (float(d[i]), i) if d[i] <= PICK_RADIUS else None
        a = closest([q["f"] for q in self.picks], [q["order"] for q in self.picks])
        b = closest(self.poles.f[self.vis], self.poles.order[self.vis]) if self.vis.size else None
        if a and (b is None or a[0] <= b[0] + 1.0):         # a picked pole lies on top of its own marker
            return "pick", a[1]
        return ("pole", int(self.vis[b[1]])) if b else None

    def _mouse_moved(self, pos):
        hit = self._nearest(pos)
        if hit == self._hover:
            return
        self._hover = hit
        if hit is None:
            self.hover_item.setData([], [])
            self.p_mif.setCursor(Qt.ArrowCursor)
            self._message()
            return
        if hit[0] == "pick":
            q = self.picks[hit[1]]
            f, z, o, what = q["f"], q["zeta"], q["order"], f"mode {hit[1] + 1}, click to remove"
        else:
            p, i = self.poles, hit[1]
            f, z, o = p.f[i], p.zeta[i], p.order[i]
            what = ("not stable", "frequency stable", "stable")[p.status[i]] + ", click to pick"
        self.hover_item.setData([f], [float(o)])
        self.p_mif.setCursor(Qt.PointingHandCursor)
        self.info.setText(f"<b>{f:.3f} Hz</b> · ζ = <b>{100 * z:.3f} %</b> · order {o} · {what}")

    def _mouse_clicked(self, ev):
        hit = self._nearest(ev.scenePos()) if ev.button() == Qt.LeftButton else None
        if hit is not None:
            ev.accept()
            self._toggle(hit)
            self._mouse_moved(ev.scenePos())                # the pole under the mouse changed its state

    def _toggle(self, hit: tuple):
        if hit[0] == "pick":
            self._remove(hit[1])
            return
        p, i = self.poles, hit[1]
        q = {"f": float(p.f[i]), "f_pole": float(p.f[i]), "zeta": float(p.zeta[i]), "L": p.L[i].copy(), "order": int(p.order[i]),
             "method": self.poles_method, "band": self.band()}
        twin = next((k for k, x in enumerate(self.picks) if _same(q, x)), None)
        if twin is not None:                                # the original pole of a refined mode
            self._remove(twin)
            return
        self.picks.append(q)
        self.picks.sort(key=lambda x: x["f"])
        self._adopt_band()
        self._picks_changed(select=self.picks.index(q))

    def _remove(self, i: int):
        del self.picks[i]
        self._picks_changed(select=min(i, len(self.picks) - 1))

    def _remove_selected(self):
        r = self.table.currentRow()
        if 0 <= r < len(self.picks):
            self._remove(r)

    def _stop_refine(self):
        """Stop a running refinement: by the user, or because the modes or the data changed."""
        if self._ref_job is not None:
            self._ref_job.cancel = True
            self._ref_job = None
            self.b_refine.finish()

    def _refine(self):
        if self._ref_job is not None:
            self._stop_refine()
            return
        if self.fit is None:
            return
        if all(q.get("refined") for q in self.picks):       # undo
            for q in self.picks:
                q["f"], q["zeta"] = q.pop("refined")
            self.picks.sort(key=lambda x: x["f"])
            self._picks_changed(select=self.table.currentRow())
            return
        q = self.picks
        job = self._ref_job = _Job(modal.refine_poles, dict(
            freqs=self.data.freqs, H=self.Hb, deriv=self.deriv, f=[x["f"] for x in q], zeta=[x["zeta"] for x in q],
            L=[x["L"] for x in q], bands=[x["band"] for x in q], real_modes=self.shape_type.currentIndex() == 1,
            lower=self.res_lo.isChecked(), upper=self.res_hi.isChecked()))
        job.signals.progress.connect(self._refine_progress, Qt.QueuedConnection)
        job.signals.done.connect(self._refine_done, Qt.QueuedConnection)
        self.b_refine.start()
        self._pool.start(job)

    def _refine_progress(self, x: float):
        if self._ref_job is not None and self.sender() is self._ref_job.signals:
            self.b_refine.set_progress(x)

    def _refine_done(self, res):
        if self._ref_job is None or self.sender() is not self._ref_job.signals:
            return                                          # stopped or outdated
        self._ref_job = None
        self.b_refine.finish()
        if isinstance(res, Exception):
            self.hint.setText(f"<span style='color:{C.red}'>Refinement failed: {res}</span>")
            self.hint.setVisible(True)
            return
        for x, f, z in zip(self.picks, *res):               # any change of the modes would have stopped the job
            x.setdefault("refined", (x["f"], x["zeta"]))    # the values before, for undo
            x["f"], x["zeta"] = float(f), float(z)
        self.picks.sort(key=lambda x: x["f"])
        self._picks_changed(select=self.table.currentRow())

    def _clear(self):
        self.picks.clear()
        self._picks_changed()

    def _picks_changed(self, select: int = -1):
        self._draw_poles()
        self._update_fit(select=select)

    # ------------------------------------------------------------------ mode shapes and synthesis
    def _update_fit(self, *_, select: Optional[int] = None):
        if self.data is None:
            return
        self._stop_refine()
        self.fit = None
        err = ""
        if self.picks:
            q = self.picks
            try:
                self.fit = modal.fit_modes(self.data.freqs, self.H, self.deriv, [x["f"] for x in q],
                                           [x["zeta"] for x in q], [x["L"] for x in q], [x["band"] for x in q],
                                           self.resp, self.data.references, self.shape_type.currentIndex() == 1,
                                           self.res_lo.isChecked(), self.res_hi.isChecked())
            except Exception as e:
                err = f"<span style='color:{C.red}'>Shape fit failed: {e}</span>"
        self._draw_mif_synth()
        self._draw_frf()
        self._show_modes(select, err)
        self.fit_changed.emit()

    def _twins(self) -> str:
        """Two picks that look like the same mode at two orders."""
        for i, (a, b) in enumerate(zip(self.picks, self.picks[1:])):
            if (abs(a["f"] - b["f"]) < 0.5 * a["zeta"] * a["f"] and abs(a["zeta"] - b["zeta"]) < 0.3 * a["zeta"]
                    and abs(np.vdot(a["L"], b["L"])) ** 2 > 0.9):
                return (f"<span style='color:{C.orange}'>Modes {i + 1} and {i + 2} look like the same mode picked "
                        "twice.</span>")
        return ""

    def _show_modes(self, select: Optional[int] = None, err: str = ""):
        t, n = self.table, len(self.picks)
        cur = t.currentRow() if select is None else select
        t.blockSignals(True)
        t.setRowCount(n)
        for r, q in enumerate(self.picks):
            m = self.fit.mpc[r] if self.fit is not None else float("nan")
            for c, txt in enumerate((f"{r + 1}", f"{q['f']:.3f}", f"{100 * q['zeta']:.3f}", f"{m:.3f}",
                                     f"{q['order']}" + ("*" if q.get("refined") else ""))):
                it = QTableWidgetItem(txt)
                it.setTextAlignment(Qt.AlignCenter)
                t.setItem(r, c, it)
        cur = max(0, min(cur, n - 1))
        t.setCurrentCell(cur if n else -1, 0)
        if n:
            t.selectRow(cur)
        t.blockSignals(False)
        for b in (self.b_del, self.b_clear, self.b_mode):
            b.setEnabled(n > 0)
        self.b_refine.setEnabled(self.fit is not None)
        self.b_refine.set_text("Unrefine" if n and all(q.get("refined") for q in self.picks) else "Refine")
        self.b_save.setEnabled(self.fit is not None)
        note = err or self._twins() or (self.fit.note if self.fit is not None else "")
        self.hint.setText(note)
        self.hint.setVisible(bool(note))
        self._draw_mode_lines()
        self._mode_selected()

    def _draw_mode_lines(self):
        for p, ln, _ in self.mode_lines:
            p.removeItem(ln)
        self.mode_lines = []
        for r, q in enumerate(self.picks):
            for p in (self.p_mif, self.p_mag, self.p_ph):
                kw = dict(label=f"{r + 1}", labelOpts={"position": 0.03, "color": C.red}) if p is self.p_mif else {}
                ln = pg.InfiniteLine(q["f"], angle=90, pen=pg.mkPen(C.red, width=1, style=Qt.DotLine), **kw)
                ln.setZValue(-5)
                p.addItem(ln, ignoreBounds=True)
                self.mode_lines.append((p, ln, r))

    def _mode_selected(self):
        r = self.table.currentRow()
        for _, ln, k in self.mode_lines:
            ln.setPen(pg.mkPen(C.red, width=2 if k == r else 1, style=Qt.SolidLine if k == r else Qt.DotLine))
        ok = self.fit is not None and 0 <= r < len(self.picks)
        self.p_shape.setVisible(ok)
        if not ok:
            return
        phi = self.fit.shapes[:, r]
        phi = np.real(phi * np.exp(-0.5j * np.angle(np.sum(phi ** 2))))      # best real line
        units = np.array(["motion" if modal.is_motion(x) else x["units"] for x in self.fit.points])
        for u in set(units):
            phi[units == u] /= np.max(np.abs(phi[units == u])) or 1.0
        x = np.arange(phi.size)
        self.bars.setOpts(x=x, height=phi, width=0.6)
        self.p_shape.setXRange(-0.6, phi.size - 0.4, padding=0)
        every = max(1, int(np.ceil(phi.size / 9)))
        self.p_shape.getAxis("bottom").setTicks([[(int(i), modal.dof(self.fit.points[i])) for i in x[::every]]])

    # ------------------------------------------------------------------ drawing
    def _mif_kind(self) -> str:
        return self.mif_group.checkedButton().text()

    @staticmethod
    def _mif_floor(kind, v):
        return np.maximum(v, 1e-6 * np.nanmax(v)) if kind in modal.LOG_MIFS else v

    def _draw_mif(self, *_):
        if self.data is None:
            return
        kind = self._mif_kind()
        for c in self.mif_curves:
            self.p_mif.removeItem(c)
        self.mif_curves = []
        self.p_mif.setLogMode(y=kind in modal.LOG_MIFS)
        self.p_mif.getAxis("right").setLogMode(False, False)          # model order
        curves = self._mif_floor(kind, modal.mif(kind, self.Hb, self.deriv))
        cols = [C.blue, C.teal, C.purple, C.gray]
        for i, y in enumerate(curves):
            self.mif_curves.append(self.p_mif.plot(self.data.freqs, y, pen=pg.mkPen(cols[min(i, 3)], width=1.5)))
        units = {r["units"] for r in self.resp} | {r["units"] for r in self.data.references}
        u = "/".join([self.resp[0]["units"], self.data.references[0]["units"]]) if len(units) <= 2 else "scaled"
        self.p_mif.setLabel("left", f"{kind}  [{u}]" if kind in modal.LOG_MIFS else kind)
        self.p_mif.getPlotItem().enableAutoRange(axis=pg.ViewBox.YAxis)
        self._draw_mif_synth()

    def _draw_mif_synth(self):
        """The indicator function of the synthesized FRFs, dashed, on top of the measured one."""
        old = getattr(self, "mif_synth", [])
        for c in old:
            self.p_mif.removeItem(c)
        self.mif_synth = []
        if self.fit is None:
            return
        kind = self._mif_kind()
        ok = np.isfinite(self.fit.synth[0, 0])
        S = self.fit.synth[..., ok]
        if len({r["units"] for r in self.resp}) > 1:         # the measured FRFs' scale factors
            S = S * (np.abs(self.Hb).max(axis=(1, 2)) / np.abs(self.H).max(axis=(1, 2)))[:, None, None]
        m = self._mif_floor(kind, modal.mif(kind, S, self.deriv))
        for row in m:
            y = np.full(ok.size, np.nan)
            y[ok] = row
            self.mif_synth.append(self.p_mif.plot(self.data.freqs, y, connect="finite",
                                                  pen=pg.mkPen(C.red, width=1.5, style=Qt.DashLine)))

    def _step_response(self, d: int):
        n = self.resp_sel.count()
        if n:
            self.resp_sel.setCurrentIndex((self.resp_sel.currentIndex() + d) % n)

    def _draw_frf(self, *_):
        if self.data is None or self.resp_sel.currentIndex() < 0:
            return
        o, i, f = self.resp_sel.currentIndex(), max(0, self.ref_sel.currentIndex()), self.data.freqs
        r, q = self.data.responses[o], self.data.references[i]
        sg = modal.sign(r) * modal.sign(q)                  # as if both were along the positive axes
        H = sg * self.data.H[self.est.currentText()][o, i]
        self.c_mag.setData(f, np.abs(H) + 1e-30)
        self.c_ph.setData(f, np.degrees(np.angle(H)))
        for c in (self.c_mag, self.c_ph):
            c.setSymbol("o" if self.data.points else None)
            c.setSymbolSize(4)
            c.setSymbolBrush(C.blue)
            c.setSymbolPen(None)
        self.p_mag.setLabel("left", f"|{self.est.currentText()}|  [{r['units']}/{q['units']}]")
        j = np.flatnonzero(self.idx == o)
        if self.fit is not None and j.size:
            S = sg * self.fit.synth[j[0], i]
            self.c_mag_s.setData(f, np.abs(S), connect="finite")
            self.c_ph_s.setData(f, np.degrees(np.angle(S)), connect="finite")
            self.quality.setText(f"Fit: <b>{100 * self.fit.quality[j[0], i]:.2f} %</b> this FRF · "
                                 f"<b>{100 * self.fit.total:.2f} %</b> all")
            self.quality.setToolTip("1 − Σ|measured − synthesized|² / Σ|measured|² over the fitted band(s)")
        else:
            self.c_mag_s.setData([], [])
            self.c_ph_s.setData([], [])
            self.quality.setText("This response is not part of the fit." if self.picks and not j.size else "")

    def _message(self, text: str = ""):
        """The line above the plot: the given text, or what to do next."""
        if not text and self.data is not None:
            if self._busy and self.stab.isChecked():
                text = "Fitting poles…"
            elif not self.stab.isChecked():
                text = "Drag the two lines to choose the band, then switch on the stabilization diagram."
            else:
                text = (f"<span style='color:{C.ok}'>○</span> stable &nbsp; <span style='color:{C.amber}'>△</span> "
                        f"frequency stable &nbsp; <span style='color:{C.muted}'>×</span> unstable &nbsp; "
                        f"<span style='color:{C.red}'>◆</span> picked &nbsp;—&nbsp; Shift+drag: zoom")
            if self.data.note:
                text += f" &nbsp; <span style='color:{C.orange}'>{self.data.note}</span>"
        self.info.setText(text)

    # ------------------------------------------------------------------ saving
    def _default_path(self, what: str) -> str:
        if self.data is None:
            return what
        return os.path.join(self.data.folder, f"{self.data.base}_{what}_{_dt.datetime.now():%Y%m%d_%H%M%S}")

    def _save(self):
        if self.fit is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save modes (JSON, with CSV and UFF next to it)",
                                              self._files.get(self._key) or self._default_path("modes") + ".json",
                                              "Modal model (*.json)")
        if path:
            self.save_to(path)

    def _settings(self) -> Dict:
        return {"frf_type": self.frf_type.currentText(), "real_modes": self.shape_type.currentIndex() == 1,
                "lower_residual": self.res_lo.isChecked(), "upper_residual": self.res_hi.isChecked(),
                "band_Hz": list(self.band()), "method": self.method.currentText(), "max_order": self.max_order.value(),
                "order_step": self.step.value(), "f_tolerance_percent": self.f_tol.value(),
                "damping_tolerance_percent": self.z_tol.value(), "max_damping_percent": self.z_max.value()}

    # ------------------------------------------------------------------ workspace
    def _look(self) -> Dict:
        return {"response": self.resp_sel, "reference": self.ref_sel, "indicator": self.mif_group,
                "unstable": self.show_unstable}

    def state(self) -> Dict:
        """Everything to continue here: data sets with their labels and picked modes, settings and view."""
        def pick(q):
            return {**{k: q[k] for k in ("f", "f_pole", "zeta", "order", "method")}, "band": list(q["band"]),
                    "L_re": np.real(q["L"]).tolist(), "L_im": np.imag(q["L"]).tolist(),
                    "refined": list(q["refined"]) if q.get("refined") else None}
        picks = {**self._stash, **({self._key: self.picks} if self._key else {})}
        sets = [{"path": os.path.abspath(k), "picks": [pick(q) for q in picks.get(k, [])],
                 "labels": [[dict(r) for r in x] for x in self._labels[k]] if k in self._labels else None,
                 "saved_as": self._files.get(k, "")} for k in dict.fromkeys([*picks, *self._labels]) if k]
        d = {"folder": self.folder.text(), "pending": self._pending, "sets": sets, "current": None,
             "runs": [[self.run_sel.itemText(i), os.path.abspath(self.run_sel.itemData(i))]
                      for i in range(self.run_sel.count())]}
        if self.data is not None:
            d["current"] = {"path": os.path.abspath(self._key), "estimator": self.est.currentText(),
                            "used": [int(i) for i in self.idx], "settings": self._settings(),
                            "diagram": self.stab.isChecked()}
            d["look"] = {**values(self._look()), "mode": self.table.currentRow(), "range": self.p_mif.viewRange()[0]}
        return d

    def set_state(self, d: Dict):
        """Replaces all data sets and picked modes. Raises ValueError if the current data cannot be read."""
        self._stop_refine()
        self.stab.setChecked(False)
        self._key, self.picks, self._stash, self._labels, self._files = "", [], {}, {}, {}
        self.folder.setText(d["folder"])
        self._pending = d.get("pending", "")
        self.run_sel.blockSignals(True)
        self.run_sel.clear()
        for text, path in d["runs"]:
            if os.path.exists(path):
                self.run_sel.addItem(text, path)
        self.run_sel.setCurrentIndex(-1)
        self.run_sel.blockSignals(False)
        for s in d["sets"]:
            k = s["path"]
            self._stash[k] = [{**{x: q[x] for x in ("f", "f_pole", "zeta", "order", "method")}, "band": tuple(q["band"]),
                               "L": np.array(q["L_re"]) + 1j * np.array(q["L_im"]),
                               **({"refined": tuple(q["refined"])} if q["refined"] else {})} for q in s["picks"]]
            if s["labels"]:
                self._labels[k] = tuple(s["labels"])
            if s["saved_as"]:
                self._files[k] = s["saved_as"]
        c = d["current"]
        if c is None or not os.path.exists(c["path"]):
            self._no_data("" if c is None else f"{c['path']} was not found.")
            if c is None:
                self._message("Choose a folder with measurement points, or drop a UFF file with FRFs or saved modes "
                              "(.json) here.")
            else:
                raise ValueError(f"{c['path']} was not found.")
            return
        self._open(c["path"])
        if self.data is None:
            raise ValueError(f"{c['path']} could not be read.")
        picks = self.picks
        self._restore_settings({"settings": c["settings"], "modes": [], "source": {"estimator": c["estimator"]}},
                               [i for i in c["used"] if i < len(self.data.responses)] or [0])
        self.picks = []                                 # not fitted before everything is in place
        self._data_changed()
        self.picks = picks
        look = d.get("look", {})
        restore(self._look(), look)
        self._draw_mif()
        self._picks_changed(select=look.get("mode", 0))
        self.stab.setChecked(c["diagram"])
        if "range" in look:
            self.p_mif.setXRange(*look["range"], padding=0)

    def save_to(self, path: str):
        settings = self._settings()
        try:
            files = modal.save_model(path, self.data, self.idx, self.est.currentText(), self.fit, self.picks, settings,
                                     self._key)
        except Exception as e:
            QMessageBox.critical(self, "Save modes", f"{type(e).__name__}: {e}")
            return
        self._files[self._key] = files[0]
        self.hint.setText(f"<span style='color:{C.ok}'>Saved {len(self.picks)} mode(s): "
                          f"{', '.join(os.path.basename(p) for p in files)}</span>")
        self.hint.setToolTip(os.path.dirname(files[0]))
        self.hint.setVisible(True)
