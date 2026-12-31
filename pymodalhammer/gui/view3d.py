# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 The pymodalhammer authors
# This file is part of pymodalhammer; see the LICENSE file for the full GPL v3 terms. It comes from the
# companion program pymodalshaker (https://github.com/Nidish96/pymodalshaker).

"""3-D view of a mesh and its vibration, drawn with Qt's own OpenGL classes (no further packages).

The picture is rendered off-screen and painted into an ordinary widget. A QOpenGLWidget would make Qt rebuild
the whole main window when it appears (it vanishes for a moment), and draw every other tab with OpenGL as well.

A layer is a set of triangles, lines or points. Every vertex has a position, a complex displacement and a
colour; the graphics card moves it by scale · Re(displacement · e^{jθ}), so an animation costs nothing here.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QCursor, QFont, QImage, QLinearGradient, QMatrix4x4, QOffscreenSurface, QOpenGLContext,
                           QPainter, QPen)
from PySide6.QtOpenGL import (QOpenGLBuffer, QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat, QOpenGLShader,
                               QOpenGLShaderProgram, QOpenGLVertexArrayObject)
from PySide6.QtWidgets import QWidget

from .colors import C

_VERTEX = """
attribute highp vec3 pos; attribute highp vec3 re; attribute highp vec3 im; attribute lowp vec4 color;
uniform highp mat4 mv; uniform highp mat4 proj; uniform highp vec2 wave; uniform highp float size; uniform highp float pull;
varying lowp vec4 col; varying highp vec3 eye;
void main() {
    highp vec4 p = mv * vec4(pos + wave.x * re - wave.y * im, 1.0);
    eye = p.xyz; col = color;
    gl_Position = proj * p;
    gl_Position.z -= pull * gl_Position.w;
    gl_PointSize = size;
}
"""
_FRAGMENT = """
varying lowp vec4 col; varying highp vec3 eye;
uniform int kind; uniform highp float alpha;
void main() {
    lowp vec4 c = col;
    if (kind == 0) {
        highp vec3 n = normalize(cross(dFdx(eye), dFdy(eye)));
        c.rgb *= 0.45 + 0.6 * abs(dot(n, normalize(vec3(0.25, 0.35, 1.0))));
    } else if (kind == 2) {
        highp vec2 q = gl_PointCoord - 0.5;
        if (dot(q, q) > 0.25) discard;
        if (dot(q, q) > 0.15) c.rgb *= 0.35;
    }
    gl_FragColor = vec4(c.rgb, c.a * alpha);
}
"""
TRIANGLES, LINES, POINTS = 0, 1, 2
_MODE = {TRIANGLES: 0x0004, LINES: 0x0001, POINTS: 0x0000}
_FLOAT, _DEPTH, _BLEND, _PROGRAM_SIZE, _SPRITE = 0x1406, 0x0B71, 0x0BE2, 0x8642, 0x8861
_STRIDE = 13 * 4
FOV = 28.0                                      # degrees


class _Layer:
    def __init__(self, kind: int, data: np.ndarray, size: float, alpha: float, pull: float, moving: bool):
        self.kind, self.data, self.size, self.alpha, self.pull, self.moving = kind, data, size, alpha, pull, moving
        self.buffer: Optional[QOpenGLBuffer] = None
        self.count = len(data)


def available() -> bool:
    """Whether this computer can draw with OpenGL."""
    return QOpenGLContext().create()


def arrow(p: np.ndarray, d: np.ndarray, normal, length: float) -> np.ndarray:
    """Line segments (10, 3) of a force d at p. It points at p, or away from it if it pulls on the surface: the
    arrow stays outside the part."""
    side = np.cross(d, np.eye(3)[int(np.argmin(np.abs(d)))])
    side = side / (np.linalg.norm(side) or 1)
    tip = p + length * d if normal is not None and d @ normal > 0.01 else p
    head = [q for s in (side, -side, np.cross(d, side), -np.cross(d, side))
            for q in (tip, tip - 0.3 * length * d + 0.12 * length * s)]
    return np.array([tip - length * d, tip] + head)


def arrow_label(p: np.ndarray, segments: np.ndarray) -> np.ndarray:
    """The end of an arrow() that is not at p."""
    return max(segments[:2], key=lambda q: float(np.linalg.norm(q - p)))


class View3D(QWidget):
    clicked = Signal(int)                       # index of the pick point next to the cursor
    grabbed = Signal(int)                       # a handle was pressed; dragging it then moves it
    tapped = Signal(int)                        # a handle was clicked, not dragged
    menu = Signal(int, QPoint)                  # right click on a handle; global position
    moved = Signal(int)                         # pick point that the grabbed handle was dragged to
    deleted = Signal()                          # Delete key
    dropped = Signal()                          # the grabbed handle was let go
    finished = Signal()                         # right click or Esc while a line is drawn
    undone = Signal()                           # Backspace while a line is drawn

    def __init__(self):
        super().__init__()
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self.setMinimumSize(320, 240)
        self._context: Optional[QOpenGLContext] = None
        self._target: Optional[QOpenGLFramebufferObject] = None
        self._image, self._stale = QImage(), True                       # the last picture, and whether it is outdated
        self.drawing = False                                            # a line is being drawn, see `rubber`
        self.rubber: Optional[np.ndarray] = None                        # drawn from here to the cursor
        self.handles = np.zeros((0, 3))                                 # points that can be dragged over the pick points
        self._held, self._handle = False, -1
        self.reach = 40.0                                               # px: how close a click has to be
        self.setFocusPolicy(Qt.ClickFocus)
        self.setCursor(Qt.OpenHandCursor)
        self.layers: Dict[str, _Layer] = {}
        self._dead: List[QOpenGLBuffer] = []
        self.labels: List[Tuple[np.ndarray, Optional[np.ndarray], str, str]] = []   # position, disp, text, colour name
        self.text = ""                                                  # top left
        self.bar: Optional[Tuple[str, List[str]]] = None                # colour bar: title, labels from low to high
        self.empty = ""                                                 # centred, when there is nothing to show
        self.pick_points = np.zeros((0, 3))
        self.pick_tris = np.zeros((0, 3), int)                          # hide the points behind them
        self.program: Optional[QOpenGLShaderProgram] = None
        self.failed = ""
        self.scale, self.phase = 1.0, 0.0
        self.centre, self.radius = np.zeros(3), 1.0
        self.rot = np.eye(3)
        self.zoom, self.shift = 1.0, np.zeros(2)
        self.look("iso")
        self._press: Optional[QPointF] = None
        self._last = QPointF()
        self._dragged = False
        self.speed = 0.6                                                # cycles per second
        self._timer = QTimer(self, interval=33)
        self._timer.timeout.connect(self._tick)

    # ------------------------------------------------------------------ content
    def set_layer(self, name: str, kind: int, pos=None, color=None, disp=None, size: float = 1.0, alpha: float = 1.0,
                  pull: float = 0.0):
        """Replace a layer; without `pos` remove it. pos: (n, 3), one row per vertex; color: (n, 4) or one
        QColor; disp: (n, 3) complex. pull: draws it a little closer than it is (lines on surfaces)."""
        old = self.layers.pop(name, None)
        if old is not None and old.buffer is not None:
            self._dead.append(old.buffer)
        if pos is not None and len(pos):
            data = np.zeros((len(pos), 13), np.float32)
            data[:, :3] = pos
            if disp is not None:
                data[:, 3:6], data[:, 6:9] = np.real(disp), np.imag(disp)
            data[:, 9:] = QColor(color).getRgbF() if isinstance(color, (QColor, str)) else color
            self.layers[name] = _Layer(kind, data, size, alpha, pull, disp is not None)
        self.update()

    def clear(self):
        for name in list(self.layers):
            self.set_layer(name, 0)
        self.labels, self.bar = [], None

    def camera(self) -> dict:
        return {"rot": self.rot.tolist(), "zoom": float(self.zoom), "shift": np.asarray(self.shift).tolist()}

    def set_camera(self, c: dict):
        self.rot, self.zoom, self.shift = np.array(c["rot"], float), float(c["zoom"]), np.array(c["shift"], float)
        self.update()

    def set_bounds(self, points: np.ndarray):
        if len(points):
            lo, hi = points.min(axis=0), points.max(axis=0)
            self.centre, self.radius = 0.5 * (lo + hi), 0.5 * float(np.linalg.norm(hi - lo)) or 1.0
        self.fit()

    # ------------------------------------------------------------------ camera
    def fit(self):
        self.zoom, self.shift = 1.0, np.zeros(2)
        self.update()

    def look(self, view: str):
        """'iso', or the axis the viewer looks from: 'X', '-X', 'Y', ... Z is up (Y for ±Z)."""
        if view == "iso":
            back = np.array([1.0, -1.3, 0.9])
        else:
            back = (-1.0 if view[0] == "-" else 1.0) * np.eye(3)["XYZ".index(view[-1])]
        back = back / np.linalg.norm(back)
        up = np.array([0, 1.0, 0]) if abs(back[2]) > 0.99 else np.array([0, 0, 1.0])
        right = np.cross(up, back)
        right /= np.linalg.norm(right)
        self.rot = np.array([right, np.cross(back, right), back])
        self.update()

    def _distance(self) -> float:
        aspect = min(1.0, self.width() / max(1, self.height()))
        return 1.15 * self.radius / (np.sin(np.radians(FOV / 2)) * aspect)

    def _matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        d = self._distance()
        mv = np.eye(4)
        mv[:3, :3] = self.rot
        mv[:3, 3] = -self.rot @ self.centre + np.array([*self.shift, -d])
        near, far = max(d - 6 * self.radius, 0.05 * d), d + 6 * self.radius
        a = self.zoom / np.tan(np.radians(FOV / 2))
        p = np.zeros((4, 4))
        p[0, 0], p[1, 1] = a * self.height() / max(1, self.width()), a
        p[2, 2], p[2, 3], p[3, 2] = (far + near) / (near - far), 2 * far * near / (near - far), -1
        return mv, p

    def project(self, points: np.ndarray) -> np.ndarray:
        """Widget x, y and the distance from the viewer of (n, 3) points."""
        mv, p = self._matrices()
        e = points @ mv[:3, :3].T + mv[:3, 3]
        w = np.maximum(-e[:, 2], 1e-9 * self.radius)
        return np.stack([(p[0, 0] * e[:, 0] / w + 1) * 0.5 * self.width(),
                         (1 - p[1, 1] * e[:, 1] / w) * 0.5 * self.height(), w], axis=1)

    # ------------------------------------------------------------------ animation
    @property
    def playing(self) -> bool:
        return self._timer.isActive()

    def play(self, on: bool):
        if on and not self.playing:
            self._timer.start()
        elif not on:
            self._timer.stop()
        self.update()

    def _tick(self):
        if self.isVisible():
            self.phase = (self.phase + 2 * np.pi * self.speed * self._timer.interval() / 1000) % (2 * np.pi)
            self.update()

    # ------------------------------------------------------------------ drawing
    def update(self):
        self._stale = True
        super().update()

    def _start(self) -> bool:
        """The context and the program, once. False if there is no usable OpenGL."""
        if self._context is not None or self.failed:
            return not self.failed
        self._context = QOpenGLContext(self)
        self._surface = QOffscreenSurface()
        ok = self._context.create()
        self._surface.setFormat(self._context.format())
        self._surface.create()
        if not ok or not self._context.makeCurrent(self._surface):
            self.failed = "3-D graphics are not available: OpenGL could not be started."
            return False
        es = self._context.isOpenGLES()
        head = "#extension GL_OES_standard_derivatives : enable\nprecision highp float;\n" if es else "#version 120\n"
        plain = "" if es else "#define lowp\n#define highp\n"
        self.program = p = QOpenGLShaderProgram(self)
        ok = (p.addShaderFromSourceCode(QOpenGLShader.Vertex, ("" if es else head) + plain + _VERTEX)
              and p.addShaderFromSourceCode(QOpenGLShader.Fragment, head + plain + _FRAGMENT))
        for k, name in enumerate(("pos", "re", "im", "color")):
            p.bindAttributeLocation(name, k)
        if not ok or not p.link():
            self.failed = "3-D graphics are not available: " + (p.log().strip() or "OpenGL 2 is needed.")
            return False
        self.vao = QOpenGLVertexArrayObject(self)
        self.vao.create()
        return True

    def release(self):
        """Free everything on the graphics card (called when the app closes)."""
        self.play(False)
        if self._context is None or not self._context.makeCurrent(self._surface):
            return
        for b in self._dead + [lay.buffer for lay in self.layers.values() if lay.buffer is not None]:
            b.destroy()
        self._dead, self.layers = [], {}
        if self.program is not None:
            self.program.removeAllShaders()
        self.program = self._target = None
        self._context.doneCurrent()
        self.failed = "closed"

    def _render(self):
        """Draw the layers off-screen and keep the picture."""
        self._stale = False
        if not self._start() or not self._context.makeCurrent(self._surface):
            return
        ratio = self.devicePixelRatioF()
        size = QSize(max(1, round(self.width() * ratio)), max(1, round(self.height() * ratio)))
        if self._target is None or self._target.size() != size:
            fmt = QOpenGLFramebufferObjectFormat()
            fmt.setAttachment(QOpenGLFramebufferObject.CombinedDepthStencil)
            fmt.setSamples(4)
            self._target = QOpenGLFramebufferObject(size, fmt)
        gl = self._context.functions()
        self._target.bind()
        gl.glViewport(0, 0, size.width(), size.height())
        bg = QColor(C.plot_bg)
        gl.glClearColor(bg.redF(), bg.greenF(), bg.blueF(), 1.0)
        gl.glClear(0x4000 | 0x0100)
        for b in self._dead:
            b.destroy()
        self._dead.clear()
        if self.layers:
            gl.glColorMask(True, True, True, False)                     # the picture itself stays opaque
            self._draw_layers(gl)
            gl.glColorMask(True, True, True, True)
        self._target.release()
        self._image = self._target.toImage().convertToFormat(QImage.Format_RGB32)
        self._image.setDevicePixelRatio(ratio)
        self._context.doneCurrent()

    def paintEvent(self, _):
        ratio = self.devicePixelRatioF()
        if self._stale or self._image.size() != QSize(round(self.width() * ratio), round(self.height() * ratio)):
            self._render()
        q = QPainter(self)
        q.fillRect(self.rect(), QColor(C.plot_bg))
        if self.layers and not self.failed:
            q.drawImage(0, 0, self._image)
        self._paint_text(q)
        q.end()

    def _draw_layers(self, gl):
        for cap in (_DEPTH, _BLEND, _PROGRAM_SIZE, _SPRITE):
            if cap not in (_PROGRAM_SIZE, _SPRITE) or not self._context.isOpenGLES():
                gl.glEnable(cap)
        gl.glDepthMask(True)
        gl.glDepthFunc(0x0203)
        gl.glBlendFunc(0x0302, 0x0303)
        while gl.glGetError():                                          # point sprites: not known to every profile
            pass
        p = self.program
        p.bind()
        if self.vao.isCreated():
            self.vao.bind()
        mv, proj = self._matrices()
        p.setUniformValue("mv", QMatrix4x4(*mv.ravel().tolist()))
        p.setUniformValue("proj", QMatrix4x4(*proj.ravel().tolist()))
        wave = self.scale * np.exp(1j * self.phase)
        loc = {n: p.uniformLocation(n) for n in ("wave", "size", "pull", "kind", "alpha")}
        ratio = self.devicePixelRatioF()
        for lay in sorted(self.layers.values(), key=lambda x: (x.alpha < 1, x.kind)):       # opaque ones first
            if lay.buffer is None:
                lay.buffer = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
                lay.buffer.create()
                lay.buffer.bind()
                lay.buffer.allocate(lay.data.tobytes(), lay.data.nbytes)
            else:
                lay.buffer.bind()
            for k, (offset, n) in enumerate(((0, 3), (12, 3), (24, 3), (36, 4))):
                p.enableAttributeArray(k)
                p.setAttributeBuffer(k, _FLOAT, offset, n, _STRIDE)
            gl.glUniform2f(loc["wave"], float(wave.real), float(wave.imag))
            gl.glUniform1f(loc["size"], float(lay.size * ratio))
            gl.glUniform1f(loc["pull"], float(lay.pull))
            gl.glUniform1f(loc["alpha"], float(lay.alpha))
            gl.glUniform1i(loc["kind"], lay.kind)
            gl.glDepthMask(lay.alpha >= 1)
            if lay.kind == LINES:
                gl.glLineWidth(float(lay.size * ratio))
            gl.glDrawArrays(_MODE[lay.kind], 0, lay.count)
            lay.buffer.release()
        for k in range(4):
            p.disableAttributeArray(k)
        gl.glDepthMask(True)
        gl.glDisable(_DEPTH)
        if self.vao.isCreated():
            self.vao.release()
        p.release()

    def _paint_text(self, q: QPainter):
        q.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        fg = QColor(C.plot_fg)
        message = self.failed or ("" if self.layers else self.empty)
        if message:
            q.setPen(QColor(C.muted))
            q.drawText(QRectF(self.rect()).adjusted(30, 30, -30, -30), Qt.AlignCenter | Qt.TextWordWrap, message)
            return
        if self.labels:
            font = QFont(self.font())
            font.setBold(True)
            q.setFont(font)
            wave = self.scale * np.exp(1j * self.phase)
            at = self.project(np.array([p if d is None else p + (wave * d).real for p, d, *_ in self.labels]))
            for (x, y, _), (*_, text, color) in zip(at, self.labels):
                q.setPen(QColor(C.plot_bg))
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    q.drawText(QPointF(x + 7 + dx, y - 6 + dy), text)
                q.setPen(QColor(getattr(C, color)))
                q.drawText(QPointF(x + 7, y - 6), text)
            q.setFont(self.font())
        if self.text:
            q.setPen(fg)
            q.drawText(QRectF(self.rect()).adjusted(12, 10, -12, -10), Qt.AlignTop | Qt.AlignLeft, self.text)
        if self.bar is not None:
            self._paint_bar(q, *self.bar)
        if self.rubber is not None:                                     # the line being drawn
            x, y, _ = self.project(self.rubber[None])[0]
            q.setPen(QPen(QColor(C.red), 2, Qt.DashLine))
            q.drawLine(QPointF(x, y), QPointF(self.mapFromGlobal(QCursor.pos())))
        o = QPointF(44, self.height() - 44)                             # the global axes
        for k in np.argsort(self.rot[2]):
            v = self.rot[:, k]
            c = QColor((C.red, C.ok, C.blue)[k])
            q.setPen(QPen(c, 2))
            end = o + QPointF(v[0], -v[1]) * 26
            q.drawLine(o, end)
            q.drawText(QRectF(end.x() + 7 * v[0] - 8, end.y() - 7 * v[1] - 8, 16, 16), Qt.AlignCenter, "XYZ"[k])

    def _paint_bar(self, q: QPainter, title: str, labels: List[str]):
        """Viridis colour bar at the right edge, its title along the side."""
        fm = q.fontMetrics()
        wide, line = max(fm.horizontalAdvance(t) for t in labels), fm.height()
        h = min(260.0, self.height() - 100.0)
        flags = Qt.AlignCenter | Qt.TextWordWrap
        long = fm.boundingRect(0, 0, int(h) + 40, 1000, int(flags), title).height()
        box = QRectF(self.width() - wide - long - 42, (self.height() - h) / 2 - line, wide + long + 34, h + 2 * line)
        back = QColor(C.plot_bg)
        back.setAlpha(215)                                              # readable over a zoomed model
        q.fillRect(box, back)
        bar = QRectF(box.left() + 8, box.top() + line, 14, h)
        fade = QLinearGradient(bar.bottomLeft(), bar.topLeft())
        for k, c in enumerate(pg.colormap.get("viridis").getLookupTable(nPts=17)):
            fade.setColorAt(k / 16, QColor(*(int(x) for x in c[:3])))
        q.fillRect(bar, fade)
        q.setPen(QColor(C.plot_fg))
        q.drawRect(bar)
        for k, t in enumerate(labels):
            y = bar.bottom() - h * k / (len(labels) - 1)
            q.drawLine(QPointF(bar.right(), y), QPointF(bar.right() + 4, y))
            q.drawText(QRectF(bar.right() + 7, y - line / 2, wide + 2, line), Qt.AlignVCenter | Qt.AlignLeft, t)
        q.save()
        q.translate(box.right() - long / 2, box.center().y())
        q.rotate(-90)
        q.drawText(QRectF(-h / 2 - 20, -long / 2, h + 40, long), flags, title)
        q.restore()

    # ------------------------------------------------------------------ mouse
    def mousePressEvent(self, ev):
        self._press = self._last = ev.position()
        self._dragged = self._held = False
        if ev.button() == Qt.LeftButton:
            self._handle = self._handle_at(ev.position())
            if self._handle >= 0:
                self._held = True
                self.grabbed.emit(self._handle)

    def mouseMoveEvent(self, ev):
        if self._press is None:
            if self.rubber is not None:
                super().update()                                        # the same picture, another line to the cursor
            return
        d = ev.position() - self._last
        if not self._dragged and (ev.position() - self._press).manhattanLength() < 5:
            return
        self._dragged, self._last = True, ev.position()
        if self._held and not len(self.pick_points):                    # nothing to move it on: rotate
            self._held = False
        if self._held:
            k = self.pick(ev.position())
            if k >= 0:
                self.moved.emit(k)
            return
        if ev.buttons() & Qt.LeftButton and not ev.modifiers() & Qt.ShiftModifier:
            a, b = 0.009 * d.x(), 0.009 * d.y()
            ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
            u, _, vt = np.linalg.svd(rx @ ry @ self.rot)                # stays a rotation
            self.rot = u @ vt
        else:
            unit = 2 * self._distance() * np.tan(np.radians(FOV / 2)) / (self.zoom * max(1, self.height()))
            self.shift = self.shift + np.array([d.x(), -d.y()]) * unit
        self.update()

    def mouseReleaseEvent(self, ev):
        if self._held:
            self._held = False
            if self._dragged:
                self.dropped.emit()
            else:
                self.tapped.emit(self._handle)
        elif self._press is not None and not self._dragged and ev.button() == Qt.LeftButton:
            k = self.pick(ev.position())
            if k >= 0:
                self.clicked.emit(k)
        elif self.drawing and not self._dragged and ev.button() == Qt.RightButton:
            self.finished.emit()
        elif not self._dragged and ev.button() == Qt.RightButton and (k := self._handle_at(ev.position())) >= 0:
            self.menu.emit(k, ev.globalPosition().toPoint())
        self._press = None

    @property
    def dragging(self) -> bool:
        """A handle is being dragged."""
        return self._held and self._dragged

    def _handle_at(self, at: QPointF) -> int:
        if not len(self.handles):
            return -1
        s = self.project(self.handles)
        near = np.flatnonzero(np.hypot(s[:, 0] - at.x(), s[:, 1] - at.y()) < 11)
        return int(near[np.argmin(s[near, 2])]) if len(near) else -1    # of several, the one in front

    def keyPressEvent(self, ev):
        if self.drawing and ev.key() == Qt.Key_Escape:
            self.finished.emit()
        elif self.drawing and ev.key() == Qt.Key_Backspace:
            self.undone.emit()
        elif ev.key() == Qt.Key_Delete:
            self.deleted.emit()
        else:
            super().keyPressEvent(ev)

    def mouseDoubleClickEvent(self, ev):
        self.mousePressEvent(ev) if self.drawing else None              # quick clicks on two nodes

    def wheelEvent(self, ev):
        self.zoom = float(np.clip(self.zoom * 1.0015 ** ev.angleDelta().y(), 0.1, 200))
        self.update()

    def pick(self, at: QPointF) -> int:
        """The visible pick point nearest to the cursor, -1 if there is none within `reach` pixels."""
        if not len(self.pick_points):
            return -1
        s = self.project(self.pick_points)
        d = np.hypot(s[:, 0] - at.x(), s[:, 1] - at.y())
        near = np.flatnonzero(d < self.reach)
        near = near[np.argsort(d[near], kind="stable")]
        if not len(near):
            return -1
        T = s[self.pick_tris]
        lo, hi = T[..., :2].min(axis=1), T[..., :2].max(axis=1)
        for k in near[:60]:
            x, y, w = s[k]
            m = np.flatnonzero((lo[:, 0] <= x) & (hi[:, 0] >= x) & (lo[:, 1] <= y) & (hi[:, 1] >= y)
                               & ~np.any(self.pick_tris == k, axis=1))
            if not len(m):
                return int(k)
            a, b, c = T[m, 0], T[m, 1], T[m, 2]
            det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
            det = np.where(np.abs(det) < 1e-12, np.nan, det)
            u = ((x - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (y - a[:, 1])) / det
            v = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (x - a[:, 0]) * (b[:, 1] - a[:, 1])) / det
            z = 1 / ((1 - u - v) / a[:, 2] + u / b[:, 2] + v / c[:, 2])
            if not np.any((u >= 0) & (v >= 0) & (u + v <= 1) & (z < w - 1e-3 * self.radius)):
                return int(k)
        return -1
