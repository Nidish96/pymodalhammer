# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 The pymodalhammer authors
# This file is part of pymodalhammer; see the LICENSE file for the full GPL v3 terms. It comes from the
# companion program pymodalshaker (https://github.com/Nidish96/pymodalshaker).

"""Sensor list of the Sensor Placement and Mode Shapes tabs: a table whose rows can be dragged, moved, put in
order and deleted. It only says what is wanted; the tab changes its sensors and fills the table again."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, List, Optional, Sequence

import numpy as np
from PySide6.QtCore import QEvent, QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QDrag, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QHBoxLayout, QHeaderView, QLabel, QMenu,
                               QTableWidget, QToolButton, QWidget)

from .. import fe
from .colors import C


@contextmanager
def keep_scroll(table: QTableWidget):
    """Filling a table again must not move what the user looks at."""
    bar = table.verticalScrollBar()
    at = bar.value()
    yield
    bar.setValue(at)


class History:
    """States for undo and redo. key: what counts as a change."""

    def __init__(self, limit: int = 100):
        self.limit = limit
        self.clear()

    def clear(self):
        self.past, self.future, self.now = [], [], None

    def record(self, key, state):
        if self.now is not None and self.now[0] != key:
            self.past = (self.past + [self.now])[-self.limit:]
            self.future = []
        self.now = (key, state)

    def step(self, back: bool = True):
        """The state before (or after an undo: the one that was undone), None if there is none."""
        a, b = (self.past, self.future) if back else (self.future, self.past)
        if not a:
            return None
        b.append(self.now)
        self.now = a.pop()
        return self.now[1]


class SensorTable(QTableWidget):
    reordered = Signal(object, object)          # old rows in their new order; rows that are selected then
    remove = Signal(object)                     # rows to delete
    undo = Signal(bool)                         # True: undo, False: redo
    ordering = Signal(bool)                     # numbering by clicks on the model starts or ends

    def __init__(self, headers: Sequence[str], points: Callable[[], np.ndarray]):
        """points(): places of the sensors (n, 3), nan without a place."""
        super().__init__(0, len(headers))
        self._points = points
        self.clicked_count = 0                  # sensors that have their number already, while numbering by clicks
        self._taps = []
        self._drop: Optional[int] = None
        self.setHorizontalHeaderLabels(list(headers))
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(24)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.horizontalHeader().setMinimumSectionSize(30)
        self.setDragDropMode(QAbstractItemView.DragDrop)
        self.setDropIndicatorShown(False)       # paintEvent draws a line over the whole row
        self._build_tools()
        self.itemSelectionChanged.connect(self.refresh)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(lambda p: self.show_menu(self.viewport().mapToGlobal(p)))
        self.refresh()

    # ------------------------------------------------------------------ buttons and menus
    def _build_tools(self):
        def button(text, tip, slot):
            b = QToolButton(text=text, toolTip=tip, autoRaise=False)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(slot)
            return b
        self.b_up = button("▲", "Move the selected sensors up (Alt+Up). You can also drag the rows.", lambda: self.shift(-1))
        self.b_down = button("▼", "Move the selected sensors down (Alt+Down). You can also drag the rows.",
                             lambda: self.shift(1))
        self.b_order = QToolButton(text="Order", toolTip="Number all sensors, or the selected ones")
        self.b_order.setPopupMode(QToolButton.InstantPopup)
        self.b_order.setFocusPolicy(Qt.NoFocus)
        self.m_order = m = QMenu(self.b_order)
        m.setToolTipsVisible(True)
        self.a_click = m.addAction("By clicking on the model")
        self.a_click.setCheckable(True)
        self.a_click.setToolTip("Click the sensors one after the other; they get the numbers in this order")
        self.a_click.toggled.connect(self._click_mode)
        m.addSeparator()
        for k, a in enumerate("XYZ"):
            m.addAction(f"Around {a}", lambda k=k: self.ring(k)).setToolTip(
                f"In the order of the angle around the {a} axis (right-hand rule), starting with the selected sensor")
        for k, a in enumerate("XYZ"):
            m.addAction(f"Along {a}", lambda k=k: self.along(k))
        m.addAction("Reverse", self.reverse).setToolTip("The other way round, starting with the same sensor")
        self.b_order.setMenu(m)
        self.b_del = button("Delete", "Delete the selected sensors (Delete key)", self.delete)
        self.b_undo = button("↶", "Undo (Ctrl+Z)", lambda: self.undo.emit(True))
        self.b_redo = button("↷", "Redo (Ctrl+Shift+Z)", lambda: self.undo.emit(False))

    def heading(self, title: str, order: bool = True) -> QHBoxLayout:
        """Title of the table with the buttons on its right."""
        h = QHBoxLayout()
        h.setSpacing(3)
        h.addWidget(QLabel(title))
        h.addStretch(1)
        for b in (self.b_up, self.b_down, self.b_order, self.b_del, self.b_undo, self.b_redo):
            if b is not self.b_order or order:
                h.addWidget(b)
        return h

    def install(self, tab: QWidget):
        """Undo and redo keys for the whole tab. A text field keeps its own."""
        for keys, back in (("Ctrl+Z", True), ("Ctrl+Shift+Z", False), ("Ctrl+Y", False)):
            QShortcut(QKeySequence(keys), tab, lambda b=back: self.undo.emit(b), context=Qt.WidgetWithChildrenShortcut)

    def install_view(self, view: QWidget):
        """Selecting, deleting and the menu on the sensors of the 3-D view."""
        view.deleted.connect(self.delete)
        view.menu.connect(self.view_menu)

    def set_history(self, h: History):
        self.b_undo.setEnabled(bool(h.past))
        self.b_redo.setEnabled(bool(h.future))

    def refresh(self):
        rows, n = self.chosen(), self.rowCount()
        self.b_del.setEnabled(bool(rows))
        self.b_up.setEnabled(bool(rows) and rows != list(range(len(rows))))
        self.b_down.setEnabled(bool(rows) and rows != list(range(n - len(rows), n)))
        self.b_order.setEnabled(n > 1)

    def show_menu(self, at: QPoint):
        rows, n = self.chosen(), self.rowCount()
        if not n:
            return
        m = QMenu(self)
        for text, slot, on in (("Move up\tAlt+Up", lambda: self.shift(-1), self.b_up.isEnabled()),
                               ("Move down\tAlt+Down", lambda: self.shift(1), self.b_down.isEnabled()),
                               ("Make first", lambda: self.move(0), self.b_up.isEnabled()),
                               ("Make last", lambda: self.move(n), self.b_down.isEnabled()),
                               (None, None, None),
                               (f"Delete {len(rows)}\tDel" if len(rows) > 1 else "Delete\tDel", self.delete, bool(rows)),
                               ("Delete all", lambda: self.remove.emit(list(range(n))), True)):
            if text is None:
                m.addSeparator()
            else:
                m.addAction(text, slot).setEnabled(on)
        m.setAttribute(Qt.WA_DeleteOnClose)
        m.popup(at)

    # ------------------------------------------------------------------ selection
    def chosen(self) -> List[int]:
        return sorted({i.row() for i in self.selectedIndexes()})

    def select(self, rows: Sequence[int]):
        sel, F = self.selectionModel(), self.selectionModel().SelectionFlag
        rows = [r for r in rows if r < self.rowCount()]
        if rows:                                        # for the arrow keys and Shift
            sel.setCurrentIndex(self.model().index(rows[0], 0), F.ClearAndSelect | F.Rows)
        else:
            sel.clearSelection()
        for r in rows[1:]:
            sel.select(self.model().index(r, 0), F.Select | F.Rows)

    def grabbed(self, r: int):
        """A sensor was pressed in the 3-D view: select it, with Ctrl or Shift in addition to the others."""
        if QApplication.keyboardModifiers() & (Qt.ControlModifier | Qt.ShiftModifier):
            self.select(sorted(set(self.chosen()) ^ {r}))
        else:
            self.select([r])
            self.scrollTo(self.model().index(r, 0))

    def keyPressEvent(self, ev):
        if ev.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self.delete()
        elif ev.modifiers() & Qt.AltModifier and ev.key() in (Qt.Key_Up, Qt.Key_Down):
            self.shift(-1 if ev.key() == Qt.Key_Up else 1)
        else:
            super().keyPressEvent(ev)

    def view_menu(self, r: int, at: QPoint):
        if r not in self.chosen():
            self.select([r])
        self.show_menu(at)

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Wheel and isinstance(obj, QComboBox):    # scroll the table, not the choice
            ev.ignore()
            return True
        return super().eventFilter(obj, ev)

    # ------------------------------------------------------------------ order
    def delete(self):
        if self.chosen():
            self.remove.emit(self.chosen())

    def _emit(self, order: List[int], rows: List[int]):
        if order != list(range(len(order))):
            self.reordered.emit(order, [order.index(r) for r in rows])

    def move(self, target: int):
        """Move the selected rows in front of the row `target`."""
        rows = self.chosen()
        rest = [r for r in range(self.rowCount()) if r not in rows]
        k = sum(r < target for r in rest)
        self._emit(rest[:k] + rows + rest[k:], rows)

    def shift(self, step: int):
        rows = self.chosen()
        if rows:
            self.move(max(0, rows[0] - 1) if step < 0 else min(self.rowCount(), rows[-1] + 2))

    def _some(self) -> List[int]:
        """The selected sensors, or all if fewer than two are selected; only those with a place."""
        rows = self.chosen()
        p = self._points()
        return [r for r in (rows if len(rows) > 1 else range(self.rowCount())) if not np.isnan(p[r]).any()]

    def _permute(self, new: List[int], rows: Optional[List[int]] = None):
        """These rows, in this order, share the places in the list they have now."""
        order = list(range(self.rowCount()))
        for slot, r in zip(sorted(new), new):
            order[slot] = r
        self._emit(order, self.chosen() if rows is None else rows)

    def ring(self, axis: int):
        rows, one = self._some(), self.chosen()
        if len(rows) > 1:
            new = [rows[k] for k in fe.ring_order(self._points()[rows], axis)]
            if len(one) == 1 and one[0] in new:
                k = new.index(one[0])
                new = new[k:] + new[:k]
            self._permute(new)

    def along(self, axis: int):
        rows = self._some()
        if rows:
            self._permute([rows[k] for k in np.argsort(self._points()[rows][:, axis], kind="stable")])

    def reverse(self):
        rows = self._some()
        self._permute(rows[:1] + rows[:0:-1])

    # numbering by clicks on the model
    def _click_mode(self, on: bool):
        self.clicked_count, self._taps = 0, []
        self.clearSelection()
        self.ordering.emit(on)

    def _with_place(self) -> List[int]:
        return np.flatnonzero(~np.isnan(self._points()).any(axis=1)).tolist()

    def tapped(self, r: int):
        """Sensor r was clicked: it gets the next number."""
        rows = self._with_place()
        done = rows[:self.clicked_count]
        if r in done or r not in rows:
            return
        self.clicked_count += 1
        if self.clicked_count >= len(rows) - 1:         # the last one has no choice
            QTimer.singleShot(0, lambda: self.a_click.setChecked(False))
        new = done + [r] + [q for q in rows if q not in done and q != r]
        self._taps.append((rows, new))
        self._permute(new, [])
        self.itemSelectionChanged.emit()                # colours, also if the order was right already

    def untap(self):
        """Take back the last click."""
        if self._taps:
            rows, new = self._taps.pop()
            self.clicked_count -= 1
            self._permute([rows[new.index(r)] for r in rows], [])
            self.itemSelectionChanged.emit()

    def numbered(self) -> List[int]:
        """Rows that were clicked already."""
        return self._with_place()[:self.clicked_count] if self.a_click.isChecked() else []

    # ------------------------------------------------------------------ dragging rows
    def startDrag(self, actions):
        if not self.chosen():
            return
        d = QDrag(self)                                 # not the one of Qt: it would delete the rows afterwards
        d.setMimeData(self.model().mimeData(self.selectedIndexes()))
        d.exec(Qt.MoveAction)

    def _target(self, y: int) -> int:
        r = self.rowAt(y)
        if r < 0:
            return self.rowCount()
        return r + (y > self.rowViewportPosition(r) + self.rowHeight(r) / 2)

    def dragEnterEvent(self, ev):
        if ev.source() is self:
            ev.setDropAction(Qt.MoveAction)
            ev.accept()
        else:
            ev.ignore()                                 # files are for the tab

    def dragMoveEvent(self, ev):
        if ev.source() is not self:
            ev.ignore()
            return
        super().dragMoveEvent(ev)                       # scrolls near the border
        ev.setDropAction(Qt.MoveAction)
        ev.accept()
        self._drop = self._target(int(ev.position().y()))
        self.viewport().update()

    def dragLeaveEvent(self, ev):
        super().dragLeaveEvent(ev)
        self._drop = None
        self.viewport().update()

    def dropEvent(self, ev):
        self._drop = None
        self.viewport().update()
        if ev.source() is self:
            target = self._target(int(ev.position().y()))
            ev.setDropAction(Qt.MoveAction)
            ev.accept()
            self.setState(QAbstractItemView.NoState)
            QTimer.singleShot(0, lambda: self.move(target))     # after the drag has ended

    def paintEvent(self, ev):
        super().paintEvent(ev)
        if self._drop is not None and self.rowCount():
            r = min(self._drop, self.rowCount() - 1)
            y = self.rowViewportPosition(r) + (self.rowHeight(r) if self._drop > r else 0)
            p = QPainter(self.viewport())
            p.setPen(QPen(QColor(C.red), 3))
            p.drawLine(0, max(1, y - 1), self.viewport().width(), max(1, y - 1))
