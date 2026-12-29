# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 The pymodalhammer authors
# This file is part of pymodalhammer; see the LICENSE file for the full GPL v3 terms. It comes from the
# companion program pymodalshaker (https://github.com/Nidish96/pymodalshaker).

"""Dialog of the Modal Fitting tab to change the names, node IDs and directions of an FRF data set."""

from __future__ import annotations

import copy
import os
from collections import Counter
from typing import Dict, List, Tuple

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QGuiApplication, QKeySequence
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout,
                               QHeaderView, QLabel, QMessageBox, QPushButton, QSpinBox, QTableWidget,
                               QTableWidgetItem, QVBoxLayout)

from .. import modal
from ..config import DIRECTIONS
from .colors import C

NODE, DIR = 2, 3


class LabelDialog(QDialog):
    def __init__(self, parent, data: modal.FRFData, estimator: str):
        super().__init__(parent)
        self.setWindowTitle(f"Labels — {data.name}")
        self.resize(560, 520)
        self.data, self.est = data, estimator
        self.rows: List[Dict] = data.responses + data.references
        self.table = t = QTableWidget(len(self.rows), 5)
        t.setHorizontalHeaderLabels(["", "Name", "Node", "Direction", "Units"])
        t.verticalHeader().hide()
        t.horizontalHeaderItem(DIR).setToolTip(
            "Direction as measured. 1-X is taken as 1+X with the opposite sign: results are along the positive axes.\n"
            "Strain, pressure and voltage keep their sign.")
        t.setSelectionBehavior(QAbstractItemView.SelectItems)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        t.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        for i, r in enumerate(self.rows):
            for c, txt in enumerate(("Response" if i < len(data.responses) else "Reference", r["name"], str(r["node"]),
                                     None, r["units"])):
                if txt is None:
                    continue
                it = QTableWidgetItem(txt)
                if c not in (1, NODE):
                    it.setFlags(Qt.ItemIsEnabled)
                t.setItem(i, c, it)
            d = QComboBox()
            d.addItems(["", *DIRECTIONS])
            if d.findText(r["direction"]) < 0:              # e.g. a rotation from another program
                d.addItem(r["direction"])
            d.setCurrentText(r["direction"])
            d.currentIndexChanged.connect(self._check)
            t.setCellWidget(i, DIR, d)
        t.itemChanged.connect(self._check)
        t.installEventFilter(self)

        self.first, self.step = QSpinBox(), QSpinBox()
        self.first.setRange(0, 99999999)
        self.first.setValue(1)
        self.step.setRange(-9999, 9999)
        self.step.setValue(1)
        number = QPushButton("Number responses")
        number.setToolTip("Number the selected rows, or all responses if fewer than two rows are selected.\n"
                          "References at a renumbered node follow it, so the drive point is kept.")
        number.setAutoDefault(False)
        number.clicked.connect(self._number)
        h = QHBoxLayout()
        for w in (QLabel("From node"), self.first, QLabel("step"), self.step, number):
            h.addWidget(w)
        h.addStretch()
        self.note = QLabel(wordWrap=True)
        self.save = QPushButton("💾 Save relabelled FRFs…")
        self.save.setToolTip(f"Write the {estimator} FRFs with these labels to a new UFF file (dataset 58)")
        self.save.setAutoDefault(False)
        self.save.clicked.connect(self._save)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        self.ok = box.button(QDialogButtonBox.Ok)
        foot = QHBoxLayout()
        foot.addWidget(self.save)
        foot.addWidget(box, 1)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Double-click a cell to edit it, or paste a column of node IDs (Ctrl+V).", wordWrap=True))
        lay.addWidget(t, 1)
        lay.addLayout(h)
        lay.addWidget(self.note)
        lay.addLayout(foot)
        self._check()

    # ------------------------------------------------------------------ editing
    def eventFilter(self, obj, ev):
        if obj is self.table and ev.type() == QEvent.KeyPress and ev.matches(QKeySequence.Paste):
            self._paste()
            return True
        return super().eventFilter(obj, ev)

    def _node(self, i: int):
        """The node ID in row i, or None if it is not a whole number ≥ 0."""
        try:
            n = int(self.table.item(i, NODE).text())
        except ValueError:
            return None
        return n if 0 <= n <= 9999999999 else None

    def _number(self):
        rows = sorted({x.row() for x in self.table.selectedIndexes()})
        if len(rows) < 2:
            rows = range(len(self.data.responses))
        moved: Dict = {}
        for k, i in enumerate(rows):
            new = max(0, self.first.value() + k * self.step.value())
            moved.setdefault(self._node(i), new)
            self.table.item(i, NODE).setText(str(new))
        for i in range(len(self.data.responses), len(self.rows)):       # a reference stays at its drive point
            if i not in rows and self._node(i) in moved:
                self.table.item(i, NODE).setText(str(moved[self._node(i)]))

    def _paste(self):
        """Clipboard cells (tab / newline separated) from the current cell on; names and nodes only."""
        r0, c0 = max(0, self.table.currentRow()), self.table.currentColumn()
        c0 = c0 if c0 in (1, NODE) else NODE
        for i, line in enumerate(QGuiApplication.clipboard().text().splitlines()):
            for j, txt in enumerate(line.split("\t")):
                if r0 + i < len(self.rows) and c0 + j in (1, NODE):
                    self.table.item(r0 + i, c0 + j).setText(txt.strip())

    def _check(self, *_):
        bad = [i + 1 for i in range(len(self.rows)) if self._node(i) is None]
        for b in (self.ok, self.save):
            b.setEnabled(not bad)
        if bad:
            self.note.setText(f"<span style='color:{C.red}'>Row {bad[0]}: the node ID must be a whole number.</span>")
            return
        resp, refs = ([modal.aligned(r) for r in x] for x in self.labels())
        twice = [k for k, n in Counter((modal.dof(r), r["units"]) for r in resp).items() if n > 1]
        drive = [modal.dof(q) for q in refs if any(
            q["node"] == r["node"] and q["direction"] == r["direction"] and q["direction"] for r in resp)]
        if twice:
            txt = f"<span style='color:{C.orange}'>Several responses measure {twice[0][0]}.</span>"
        elif drive:
            txt = f"Drive point: {', '.join(drive)} (mode shapes can be mass-normalised)."
        else:
            txt = "No response at the node and axis of a reference: mode shapes will be scaled to a maximum of 1."
        self.note.setText(txt)

    def labels(self) -> Tuple[List[Dict], List[Dict]]:
        out = copy.deepcopy(self.rows)
        for i, r in enumerate(out):
            r["name"] = self.table.item(i, 1).text().strip() or r["name"]
            r["node"] = self._node(i)
            r["direction"] = self.table.cellWidget(i, DIR).currentText()
        n = len(self.data.responses)
        return out[:n], out[n:]

    # ------------------------------------------------------------------ saving
    def _save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save relabelled FRFs", os.path.join(self.data.folder, f"{self.data.base}_relabelled_{self.est}.uff"),
            "Universal file (*.uff)")
        if path:
            self.save_to(path)

    def save_to(self, path: str):
        d = copy.copy(self.data)
        d.responses, d.references = self.labels()
        try:
            modal.save_frfs(path, d, self.est)
        except Exception as e:
            QMessageBox.critical(self, "Save relabelled FRFs", f"{type(e).__name__}: {e}")
            return
        self.note.setText(f"<span style='color:{C.ok}'>Saved {os.path.basename(path)}</span>")
