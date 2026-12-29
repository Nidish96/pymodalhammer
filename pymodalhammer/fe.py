# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 The pymodalhammer authors
# This file is part of pymodalhammer; see the LICENSE file for the full GPL v3 terms. It comes from the
# companion program pymodalshaker (https://github.com/Nidish96/pymodalshaker).

"""Geometry, FE models and SEREP for the Mode Shapes tab (Qt-free).

1. ``read_med``      mesh, groups and mode shapes from a MED / RMED file (Code_Aster, Salome-Meca)
2. ``Sensor``        a test node: its place (FE node or typed coordinates) and its local axes
3. ``test_dofs``     measured degrees of freedom and shapes of a modal fit on these sensors
4. ``serep``         expansion of the test shapes on the FE mesh (O'Callahan et al., 1989)
5. ``mac``, ``save_shapes``

The workflow (sensor nodes with a local axis along the surface normal, choice of the FE basis) follows
SDynPy WorkBench by N. N. Balaji, https://github.com/Nidish96/SDynPy-WorkBench.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

AXES = "XYZ"


# ============================================================================= surfaces
@dataclass
class Surface:
    """Triangles to draw (consistently oriented, outwards) and the edges of the elements."""
    tris: np.ndarray                    # (n, 3) node positions
    edges: np.ndarray                   # (m, 2)

    def normals(self, points: np.ndarray) -> np.ndarray:
        """Unit normal of every node (area-weighted mean of its triangles); zero where there is none."""
        n = np.zeros_like(points)
        if len(self.tris):
            p = points[self.tris]
            c = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            for k in range(3):
                np.add.at(n, self.tris[:, k], c)
        size = np.linalg.norm(n, axis=1, keepdims=True)
        return np.divide(n, size, out=np.zeros_like(n), where=size > 1e-12 * (size.max(initial=0) or 1))


def _unique_edges(e: np.ndarray) -> np.ndarray:
    return np.unique(np.sort(e, axis=1), axis=0) if len(e) else np.zeros((0, 2), int)


def orient(points: np.ndarray, tris: np.ndarray, outward: bool = True) -> np.ndarray:
    """Turn the triangles of a shell so that neighbours agree; with `outward` every connected part then
    points away from its own centre, else as most of its triangles do in the mesh."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components
    n = len(tris)
    if not n:
        return tris
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    owner, way = np.tile(np.arange(n), 3), e[:, 0] < e[:, 1]
    key = np.sort(e, axis=1).astype(np.int64)
    key = key[:, 0] * (int(tris.max()) + 1) + key[:, 1]
    o = np.argsort(key, kind="stable")
    first = np.flatnonzero(np.r_[True, np.diff(key[o]) != 0])
    count = np.diff(np.r_[first, len(o)])
    a, b = o[first[count == 2]], o[first[count == 2] + 1]     # edges between exactly two triangles
    same = np.where(way[a] != way[b], 1, -1)                   # opposite directions: consistent
    link: Dict[Tuple[int, int], int] = {}
    g = coo_matrix((np.ones(len(a)), (owner[a], owner[b])), shape=(n, n))
    parts, part = connected_components(g, directed=False)
    root = np.unique(part, return_index=True)[1]               # a virtual triangle joins all parts
    rows, cols = np.r_[owner[a], np.full(parts, n)], np.r_[owner[b], root]
    order, pred = breadth_first_order(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n + 1, n + 1)).tocsr(),
                                      n, directed=False)
    for i, j, s in zip(owner[a].tolist(), owner[b].tolist(), same.tolist()):
        link[i, j] = link[j, i] = s
    sign = np.ones(n + 1, int)
    for k in order[1:].tolist():
        q = int(pred[k])
        if q != n:
            sign[k] = sign[q] * link[q, k]
    sign = sign[:n]
    p = points[tris]
    c, normal = p.mean(axis=1), np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = np.linalg.norm(normal, axis=1)
    if outward:
        w = np.bincount(part, area, parts) + 1e-300
        centre = np.stack([np.bincount(part, area * c[:, k], parts) / w for k in range(3)], axis=1)
        vote = np.bincount(part, sign * np.sum(normal * (c - centre[part]), axis=1), parts)
        size = np.bincount(part, area * np.linalg.norm(c - centre[part], axis=1), parts)
        flat = np.abs(vote) < 1e-6 * size                      # a plane has no outside: as in the mesh
        vote = np.where(flat, np.bincount(part, sign * area, parts), vote)
    else:
        vote = np.bincount(part, sign * area, parts)
    turn = sign * np.where(vote < 0, -1, 1)[part] < 0
    out = tris.copy()
    out[turn] = out[turn][:, ::-1]
    return out


def polygon_surface(points: np.ndarray, polygons: Sequence[Sequence[int]], outward: bool = True) -> Surface:
    """Surface from typed polygons (positions of their corners)."""
    tris = [(p[0], p[k], p[k + 1]) for p in polygons for k in range(1, len(p) - 1)]
    edges = [(p[k], p[(k + 1) % len(p)]) for p in polygons for k in range(len(p))]
    tris = np.array(tris, int).reshape(-1, 3)
    return Surface(orient(points, tris, outward), _unique_edges(np.array(edges, int).reshape(-1, 2)))


# ============================================================================= MED files
# type -> (dimension, corners)
_TYPES = {"PO1": (0, 1), "SE2": (1, 2), "SE3": (1, 2), "SE4": (1, 2),
          "TR3": (2, 3), "TR6": (2, 3), "TR7": (2, 3), "QU4": (2, 4), "QU8": (2, 4), "QU9": (2, 4),
          "TE4": (3, 4), "T10": (3, 4), "PY5": (3, 5), "P13": (3, 5), "PE6": (3, 6), "P15": (3, 6), "P18": (3, 6),
          "HE8": (3, 8), "H20": (3, 8), "H27": (3, 8)}
_NODES = {"PO1": 1, "SE2": 2, "SE3": 3, "SE4": 4, "TR3": 3, "TR6": 6, "TR7": 7, "QU4": 4, "QU8": 8, "QU9": 9, "TE4": 4,
          "T10": 10, "PY5": 5, "P13": 13, "PE6": 6, "P15": 15, "P18": 18, "HE8": 8, "H20": 20, "H27": 27}
_FACES = {4: [(0, 1, 2), (0, 1, 3), (1, 2, 3), (2, 0, 3)],
          5: [(0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)],
          6: [(0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)],
          8: [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]}


@dataclass
class FEModel:
    path: str
    name: str
    points: np.ndarray                  # (N, 3)
    ids: np.ndarray                     # (N,) node numbers
    surface: Surface                    # of the shells, or the skin of the solids
    lines: np.ndarray                   # (m, 2) beams that are not an edge of the surface
    on_surface: np.ndarray              # (N,) bool: a node of the surface or of a beam
    solid: bool                         # has volume elements
    groups: Dict[str, np.ndarray]       # name -> node positions
    shells: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), int))    # triangles as in the mesh
    freqs: np.ndarray = field(default_factory=lambda: np.zeros(0))
    phi: Optional[np.ndarray] = None    # (n_modes, N, 3)
    fieldname: str = ""
    fields: List[str] = field(default_factory=list)         # displacement fields in the file
    kept: Optional[np.ndarray] = None   # positions in the file if only the surface was imported
    n_file: int = 0                     # nodes in the file
    note: str = ""
    cells: Dict[str, np.ndarray] = field(default_factory=dict)      # volume elements, {MED type: (n, nodes)}
    modes_path: str = ""                # file of the mode shapes

    def __post_init__(self):
        self._order = np.argsort(self.ids)

    def index(self, node: int) -> int:
        """Position of a node number, -1 if it does not exist."""
        k = np.searchsorted(self.ids, node, sorter=self._order)
        return int(self._order[k]) if k < len(self.ids) and self.ids[self._order[k]] == node else -1

    @property
    def size(self) -> float:
        return float(np.linalg.norm(np.ptp(self.points, axis=0))) or 1.0

    def set_outward(self, outward: bool) -> None:
        """Shells: normals away from the centre, or as in the mesh. Solids always point outwards."""
        if not self.solid and len(self.shells):
            self.surface.tris = orient(self.points, self.shells, outward)

    def only_surface(self) -> "FEModel":
        keep = np.flatnonzero(self.on_surface)
        new = np.full(len(self.points), -1)
        new[keep] = np.arange(len(keep))
        groups = {k: new[v][new[v] >= 0] for k, v in self.groups.items()}
        return FEModel(self.path, self.name, self.points[keep], self.ids[keep],
                       Surface(new[self.surface.tris], new[self.surface.edges]), new[self.lines],
                       np.ones(len(keep), bool), self.solid, {k: v for k, v in groups.items() if v.size},
                       np.zeros((0, 3), int), self.freqs, None if self.phi is None else self.phi[:, keep],
                       self.fieldname, self.fields, keep, self.n_file, self.note, modes_path=self.modes_path)


def _text(x) -> str:
    if isinstance(x, np.ndarray) and x.dtype.kind in "iu":     # characters stored as numbers
        x = bytes(x.astype(np.uint8).tolist())
    x = x.tobytes() if isinstance(x, np.ndarray) else x
    return (x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x)).replace("\0", " ").strip()


def _mids(points, corners, extra, k):
    """The nodes in the middle of the k edges of faces (n, k): the element's extra node nearest to the middle
    (independent of the node order of the file)."""
    out = np.empty((len(corners), k), int)
    for j in range(k):
        mid = 0.5 * (points[corners[:, j]] + points[corners[:, (j + 1) % k]])
        d = np.linalg.norm(points[extra] - mid[:, None], axis=2)
        out[:, j] = extra[np.arange(len(extra)), np.argmin(d, axis=1)]
    return out


def _split(corners, mids):
    """Faces (n, 3 or 4) with optional mid-side nodes -> triangles (n, t, 3) and edges (m, 2)."""
    k = corners.shape[1]
    nxt = np.roll(corners, -1, axis=1)
    if mids is None:
        pick = [(0, 1, 2)] if k == 3 else [(0, 1, 2), (0, 2, 3)]
        return corners[:, pick], np.stack([corners, nxt], axis=2).reshape(-1, 2)
    a = np.concatenate([corners, mids], axis=1)
    pick = [(0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)] if k == 3 else \
        [(0, 4, 7), (4, 1, 5), (5, 2, 6), (6, 3, 7), (4, 5, 6), (4, 6, 7)]
    return a[:, pick], np.concatenate([np.stack([corners, mids], axis=2).reshape(-1, 2),
                                       np.stack([mids, nxt], axis=2).reshape(-1, 2)])


def _build(points, cells):
    """Surface, beams, on_surface, solid and shell triangles from {type: (n, nodes) positions}."""
    N = len(points)
    faces = {3: [], 4: []}                                     # corners, mids (or -1), centre of the owner
    for t, c in cells.items():
        dim, nc = _TYPES[t]
        if dim != 3:
            continue
        centre = points[c[:, :nc]].mean(axis=1)
        for f in _FACES[nc]:
            faces[len(f)].append((c[:, f], c[:, nc:], centre))
    solid = any(faces.values())
    tris, edges, used, known, shells = [], [], [], {}, []

    def pack(corners):
        s = np.sort(corners, axis=1).astype(np.int64)
        return np.stack([s[:, 0] * N + s[:, 1], s[:, 2] * N + s[:, -1]], axis=1)
    for k, fs in faces.items():
        if not fs:
            continue
        keys = pack(np.concatenate([f[0] for f in fs]))
        order = np.lexsort(keys.T)
        new = np.r_[True, np.any(np.diff(keys[order], axis=0) != 0, axis=1)]
        first = np.flatnonzero(new)
        single = np.zeros(len(keys), bool)                     # a face of only one element is on the skin
        single[order[first[np.diff(np.r_[first, len(keys)]) == 1]]] = True
        known[k] = keys
        at = 0
        for corners, extra, centre in fs:
            s = single[at:at + len(corners)]
            at += len(corners)
            corners, extra, centre = corners[s], extra[s], centre[s]
            if not len(corners):
                continue
            mids = _mids(points, corners, extra, k) if extra.shape[1] else None
            T, E = _split(corners, mids)
            p = points[T]
            out = np.sum(np.cross(p[..., 1, :] - p[..., 0, :], p[..., 2, :] - p[..., 0, :])
                         * (points[corners].mean(axis=1) - centre)[:, None], axis=2) < 0
            T = np.where(out[..., None], T[..., ::-1], T).reshape(-1, 3)
            tris.append(T)
            edges.append(E)
            if extra.shape[1] > {4: 6, 5: 8, 6: 9, 8: 12}.get(centre.shape[1], 12):
                mid = points[corners].mean(axis=1)             # nodes in the middle of the faces (HE27...)
                d = np.linalg.norm(points[extra] - mid[:, None], axis=2)
                used.append(extra[np.arange(len(extra)), np.argmin(d, axis=1)])
    for t, c in cells.items():
        dim, nc = _TYPES[t]
        if dim != 2:
            continue
        if nc in known:                                        # skin elements of a solid: already there
            q = pack(c[:, :nc])
            order = np.lexsort(np.concatenate([known[nc], q]).T)
            both = np.concatenate([known[nc], q])[order]
            group = np.cumsum(np.r_[True, np.any(np.diff(both, axis=0) != 0, axis=1)])
            inside = np.zeros(group[-1] + 1, bool)
            inside[group[order < len(known[nc])]] = True
            lab = np.empty(len(order), int)
            lab[order] = group
            c = c[~inside[lab[len(known[nc]):]]]
        if not len(c):
            continue
        T, E = _split(c[:, :nc], c[:, nc:2 * nc] if c.shape[1] > nc else None)
        used.append(c.ravel())
        shells.append(T.reshape(-1, 3))
        edges.append(E)
    shells = np.concatenate(shells) if shells else np.zeros((0, 3), int)
    if len(shells):
        tris.append(orient(points, shells))
    tris = np.concatenate(tris) if tris else np.zeros((0, 3), int)
    edges = _unique_edges(np.concatenate(edges)) if edges else np.zeros((0, 2), int)
    beams = [c[:, [0, 1]] if c.shape[1] == 2 else np.concatenate([c[:, [0, 2]], c[:, [2, 1]]])
             for t, c in cells.items() if t in ("SE2", "SE3")]
    lines = _unique_edges(np.concatenate(beams)) if beams else np.zeros((0, 2), int)
    if len(lines) and len(edges):
        key = edges[:, 0].astype(np.int64) * N + edges[:, 1]
        lines = lines[~np.isin(lines[:, 0].astype(np.int64) * N + lines[:, 1], key)]
    on = np.zeros(N, bool)
    for x in (tris, edges, lines, *used):
        on[np.asarray(x).ravel()] = True
    return Surface(tris, edges), lines, on, solid, shells


def _hdf(path):
    try:
        import h5py
    except ImportError as e:
        raise RuntimeError("Reading MED files needs the package h5py: pip install h5py") from e
    try:
        return h5py.File(path, "r")
    except OSError as e:
        raise ValueError(f"{os.path.basename(path)} is not a MED file (HDF5).") from e


def read_med(path: str, progress=None, modes: bool = True) -> FEModel:
    """Mesh, groups and (if present) mode shapes of a MED file. Raises ValueError without a mesh.
    progress(x): called with 0…1."""
    tell = progress or (lambda x: None)
    with _hdf(path) as f:
        meshes = f.get("ENS_MAA")
        if meshes is None or not len(meshes):
            raise ValueError("There is no mesh in this file.")
        name = max(meshes, key=lambda m: _mesh_size(meshes[m]))
        g = _mesh_step(meshes[name])
        if g is None:
            raise ValueError(f"The mesh '{name}' has no node coordinates (structured meshes are not supported).")
        n = int(np.asarray(g["NOE/COO"].attrs.get("NBR", 0)).ravel()[0]) or None
        coo = g["NOE/COO"][()].astype(float)
        dim = int(np.asarray(meshes[name].attrs.get("ESP", 3)).ravel()[0])
        n = n or coo.size // dim
        points = np.zeros((n, 3))
        points[:, :coo.size // n] = coo.reshape(-1, n).T
        ids = np.arange(1, n + 1)
        if "NUM" in g["NOE"]:
            num = g["NOE/NUM"][()].astype(np.int64).ravel()
            if num.size == n and np.unique(num).size == n:
                ids = num
        cells, families, skipped = {}, {}, []
        for t in g.get("MAI", {}):
            if t not in _TYPES or "NOD" not in g["MAI"][t]:
                skipped.append(t)
                continue
            cells[t] = g["MAI"][t]["NOD"][()].astype(np.int64).reshape(_NODES[t], -1).T - 1
            if "FAM" in g["MAI"][t]:
                families[t] = g["MAI"][t]["FAM"][()].ravel()
        groups: Dict[str, List[np.ndarray]] = {}
        names = _families(f, name)
        if "FAM" in g["NOE"]:
            fam = g["NOE/FAM"][()].ravel()
            for num, gs in names.items():
                for q in gs if num > 0 else ():
                    groups.setdefault(f"{q} (nodes)", []).append(np.flatnonzero(fam == num))
        for t, fam in families.items():
            for num, gs in names.items():
                for q in gs if num < 0 else ():
                    groups.setdefault(f"{q} (elements)", []).append(cells[t][fam == num].ravel())
        merged = {k: np.unique(np.concatenate(v)) for k, v in sorted(groups.items())}
        tell(0.2)
        surface, lines, on, solid, shells = _build(points, cells)
        tell(0.5)
        note = f"Not drawn: elements of type {', '.join(skipped)}." if skipped else ""
        model = FEModel(path, name, points, ids, surface, lines, on, solid, {k: v for k, v in merged.items() if v.size},
                        shells, n_file=n, note=note, cells={t: c for t, c in cells.items() if _TYPES[t][0] == 3},
                        modes_path=path)
        if modes:
            _attach(f, model, None, lambda x: tell(0.5 + 0.5 * x))
    return model


def _mesh_step(g):
    if "NOE" in g and "COO" in g["NOE"]:                       # MED 2
        return g
    return next((g[s] for s in g if hasattr(g[s], "keys") and "NOE" in g[s] and "COO" in g[s]["NOE"]), None)


def _mesh_size(g) -> int:
    s = _mesh_step(g)
    return 0 if s is None else s["NOE/COO"].size


def _families(f, mesh: str) -> Dict[int, List[str]]:
    """Family number -> names of its groups (nodes: > 0, elements: < 0)."""
    out = {}
    top = f.get("FAS")
    top = None if top is None else top.get(mesh)
    for kind in ("NOEUD", "ELEME"):
        for fam in (top.get(kind, {}) if top is not None else {}):
            g = top[kind][fam]
            if "GRO" in g and "NOM" in g["GRO"]:
                out[int(np.asarray(g.attrs["NUM"]).ravel()[0])] = [_text(x) for x in g["GRO/NOM"][()]]
    return out


def _attach(f, model: FEModel, fieldname: Optional[str] = None, progress=None,
            only: Optional[Sequence[int]] = None) -> bool:
    """Read the mode shapes of an open file into `model`. False if there is no displacement field.
    only: read just these modes, in this order."""
    found = []
    for name in f.get("CHA", {}):
        g = f["CHA"][name]
        n_comp = int(np.asarray(g.attrs.get("NCO", 0)).ravel()[0])
        raw = g.attrs.get("NOM", b"")
        text = raw.decode("latin-1") if isinstance(raw, bytes) else str(raw)
        comps = text.split() if len(text.split()) == n_comp else \
            [text[16 * k:16 * k + 16].strip() for k in range(n_comp)]
        want = [comps.index(c) if c in comps else None for c in ("DX", "DY", "DZ")]
        steps = [s for s in g if hasattr(g[s], "keys") and "NOE" in g[s]]
        if any(w is not None for w in want) and steps:
            found.append((not name.endswith("DEPL"), -len(steps), name, n_comp, want, steps))
    model.fields = [x[2] for x in sorted(found)]
    if fieldname:
        found = [x for x in found if x[2] == fieldname]
    if not found:
        return False
    _, _, name, n_comp, want, steps = min(found)
    g, N = f["CHA"][name], model.n_file
    keep = np.arange(N) if model.kept is None else model.kept
    phi, freqs = [], []
    steps = sorted(steps, key=lambda s: (int(np.asarray(g[s].attrs.get("NDT", 0)).ravel()[0]), s))
    for s in steps if only is None else [steps[k] for k in only]:
        full = np.zeros((N, 3))
        for prof in g[s]["NOE"]:
            q = g[s]["NOE"][prof]
            if "CO" not in q:
                continue
            v = q["CO"][()].reshape(n_comp, -1)
            at = np.arange(N)
            if v.shape[1] != N:
                table = f.get(f"PROFILS/{prof}/PFL")
                at = None if table is None else table[()].ravel() - 1
                if at is None or len(at) != v.shape[1] or at.max() >= N:
                    raise ValueError(f"The mode shapes have {v.shape[1]} nodes, but the mesh has {N}: they belong to "
                                     "another mesh.")
            for k, w in enumerate(want):
                if w is not None:
                    full[at, k] = v[w]
        phi.append(full[keep])
        if progress is not None:
            progress(len(phi) / len(steps if only is None else only))
        freqs.append(float(np.asarray(g[s].attrs.get("PDT", 0)).ravel()[0]))
    model.phi, model.freqs, model.fieldname = np.array(phi), np.array(freqs), name
    return True


def read_med_modes(path: str, model: FEModel, fieldname: Optional[str] = None, progress=None) -> bool:
    """Mode shapes for an already loaded mesh from another file. False if the file has none."""
    with _hdf(path) as f:
        found = _attach(f, model, fieldname, progress)
    if found:
        model.modes_path = path
    return found


def full_model(m: FEModel, modes: Sequence[int], progress=None) -> FEModel:
    """The whole mesh with only these modes, read again if just the surface of it was imported. ValueError if the
    files are not there any more or have changed."""
    tell, modes = progress or (lambda x: None), list(modes)
    if m.kept is None:
        return replace(m, phi=m.phi[modes], freqs=m.freqs[modes])
    for p in (m.path, m.modes_path):
        if not os.path.isfile(p):
            raise ValueError(f"The full model needs the FE file again, but {p} is not there any more.")
    full = read_med(m.path, lambda x: tell(0.6 * x), modes=False)
    same = len(full.points) == m.n_file and np.array_equal(full.ids[m.kept], m.ids) \
        and np.allclose(full.points[m.kept], m.points, atol=1e-9 * m.size)
    if same:
        try:
            with _hdf(m.modes_path) as f:
                same = _attach(f, full, m.fieldname, lambda x: tell(0.6 + 0.4 * x), modes)
        except (IndexError, KeyError):
            same = False
    if not same or not np.allclose(full.phi[:, m.kept], m.phi[modes], atol=1e-9 * (np.abs(m.phi[modes]).max() or 1)):
        raise ValueError("The FE file has changed since it was opened. Open it again first.")
    return full


def save_expanded(path: str, m: FEModel, exp: "Expansion", f, zeta, full: bool, progress=None) -> None:
    """Expanded shapes on the whole mesh with its volume elements, or on the surface."""
    tell = progress or (lambda x: None)
    if full:
        m = full_model(m, exp.basis, lambda x: tell(0.6 * x))
        phi = np.tensordot(exp.q.T, m.phi, axes=1)
    else:
        if m.solid and m.kept is None:
            m = m.only_surface()
        phi = np.tensordot(exp.q.T, m.phi[exp.basis], axes=1)
    volumes = vtk_volumes(m.points, m.cells) if full and path.lower().endswith(".vtu") else None
    tris = m.shells if volumes else m.surface.tris              # the skin belongs to the volumes
    save_shapes(path, m.points, m.ids, tris, m.lines, phi, f, zeta, os.path.basename(m.path), volumes,
                lambda x: tell(0.6 + 0.4 * x) if full else tell(x))


def rigid_body_modes(freqs: np.ndarray) -> int:
    """How many of the first modes are rigid-body modes: the last gap of a factor 10 within the first 6."""
    f = np.abs(freqs)
    n = 0
    for k in range(1, min(7, len(f))):
        if f[k] > 10 * max(f[:k].max(), 1e-9):
            n = k
    return n if n else (len(f) if len(f) and f.max() < 1e-3 else 0)


# ============================================================================= sensors
NORMAL_X, NORMAL_Y, NORMAL_Z, GLOBAL, CUSTOM = "Normal = X", "Normal = Y", "Normal = Z", "Global axes", "Custom"
FRAMES = (NORMAL_X, NORMAL_Y, NORMAL_Z, GLOBAL, CUSTOM)


@dataclass
class Sensor:
    node: int                           # number in the test
    fe: Optional[int] = None            # FE node number
    xyz: Optional[Tuple[float, float, float]] = None        # typed coordinates (without an FE model)
    frame: str = NORMAL_X
    flip: bool = False                  # normal inwards
    axes: Optional[List[List[float]]] = None                # CUSTOM: rows = local x, y, z


def local_frame(normal: np.ndarray, axis: int = 0) -> np.ndarray:
    """Right-handed local axes (rows x, y, z) with `axis` along the normal. Another one is the direction in the
    surface closest to the global Z (to Y if the normal is the local Z)."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    up = 2 if axis != 2 else 1
    h = np.eye(3)[up]
    if abs(n @ h) > 0.95:
        h = np.eye(3)[0]
    t = h - (h @ n) * n
    A = np.zeros((3, 3))
    A[axis], A[up] = n, t / np.linalg.norm(t)
    w = 3 - axis - up
    A[w] = np.cross(A[(w + 1) % 3], A[(w + 2) % 3])
    return A


def frame_from(x, y) -> np.ndarray:
    """Right-handed axes from the local x direction and any vector towards local y."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.linalg.norm(x) < 1e-12 or np.linalg.norm(np.cross(x, y)) < 1e-9 * np.linalg.norm(x) * (np.linalg.norm(y) or 1):
        raise ValueError("The two vectors must not be zero or parallel.")
    x = x / np.linalg.norm(x)
    y = y - (y @ x) * x
    y = y / np.linalg.norm(y)
    return np.array([x, y, np.cross(x, y)])


def sensor_axes(s: Sensor, normal: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Local axes (rows), or None if the frame needs a surface normal and there is none."""
    if s.frame == GLOBAL:
        return np.eye(3)
    if s.frame == CUSTOM:
        return np.eye(3) if s.axes is None else np.array(s.axes, float)
    if normal is None or not np.linalg.norm(normal) > 0:
        return None
    return local_frame(-normal if s.flip else normal, FRAMES.index(s.frame))


@dataclass
class TestShapes:
    """The measured degrees of freedom of a modal fit on placed sensors."""
    f: np.ndarray
    zeta: np.ndarray
    phi: np.ndarray                     # (n_dof, n_modes) complex, turned to their best real line
    sensor: np.ndarray                  # (n_dof,) index into the sensors
    direction: np.ndarray               # (n_dof, 3) global unit vector
    missing: List[int]                  # test nodes without a place or axes

    def vectors(self, n_sensors: int) -> np.ndarray:
        """(n_modes, n_sensors, 3) global displacements; unmeasured directions are zero."""
        out = np.zeros((self.phi.shape[1], n_sensors, 3), complex)
        for k in range(n_sensors):
            m = self.sensor == k
            if m.any():                                        # least squares: any angles, repeated directions
                out[:, k] = (np.linalg.pinv(self.direction[m]) @ self.phi[m]).T
        return out


def best_real(phi: np.ndarray) -> np.ndarray:
    """Rotate every column (mode) of complex shapes so that the real part is as large as possible."""
    return phi * np.exp(-0.5j * np.angle(np.sum(phi ** 2, axis=0)))


def is_displacement(r: Dict) -> bool:
    """A point of a modal fit that moves (not strain, pressure...)."""
    from .modal import is_motion
    return r.get("direction", "")[1:] in tuple(AXES) and (
        is_motion(r) or not r["units"] or "derivative" in r or r["sensor_type"].startswith("Accel"))


def test_dofs(points: Sequence[Dict], shapes: np.ndarray, f, zeta, sensors: Sequence[Sensor],
              axes: Sequence[Optional[np.ndarray]]) -> TestShapes:
    """points, shapes: of a modal fit (modal.Fit or a saved model). axes: local axes of every sensor, None if
    it is not placed yet."""
    at = {s.node: k for k, s in enumerate(sensors) if axes[k] is not None}
    rows, sensor, direction, missing = [], [], [], []
    for i, r in enumerate(points):
        if not is_displacement(r):
            continue
        k = at.get(int(r["node"]))
        if k is None:
            missing.append(int(r["node"]))
            continue
        rows.append(i)
        sensor.append(k)
        direction.append((-1 if r["direction"][0] == "-" else 1) * axes[k][AXES.index(r["direction"][1])])
    phi = np.asarray(shapes, complex)[rows]
    return TestShapes(np.asarray(f, float), np.asarray(zeta, float), best_real(phi) if len(rows) else phi,
                      np.array(sensor, int), np.array(direction, float).reshape(-1, 3), sorted(set(missing)))


# ============================================================================= SEREP
@dataclass
class Expansion:
    basis: List[int]                    # FE modes used
    q: np.ndarray                       # (n_basis, n_modes) their amplitudes
    fitted: np.ndarray                  # (n_dof, n_modes) expanded shapes at the sensors
    match: np.ndarray                   # (n_modes,) MAC between measured and fitted at the sensors
    cond: float                         # condition number of the basis at the sensors
    note: str = ""

    def shape(self, fe: np.ndarray, k: int) -> np.ndarray:
        """Expanded shape of test mode k on all nodes, (N, 3) complex. fe: (n_modes, N, 3)."""
        return np.tensordot(self.q[:, k], fe[self.basis], axes=1)

    def mac(self, gram: np.ndarray) -> np.ndarray:
        """MAC of the expanded shapes (rows) and all FE modes (columns) over all nodes. gram: of the FE modes."""
        num = np.abs(self.q.conj().T @ gram[self.basis]) ** 2
        own = np.einsum("bk,bc,ck->k", self.q.conj(), gram[np.ix_(self.basis, self.basis)], self.q).real
        return num / (np.outer(own, np.diag(gram)) + 1e-300)


def gram(phi: np.ndarray) -> np.ndarray:
    """Scalar products between the modes (n_modes, N, 3)."""
    a = phi.reshape(len(phi), -1)
    return a @ a.T


def at_dofs(phi: np.ndarray, nodes: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Shapes (n_modes, N, 3) at the measured directions: (n_dof, n_modes)."""
    return np.einsum("mdk,dk->dm", phi[:, nodes], direction)


def default_basis(freqs: np.ndarray, n_dof: int) -> List[int]:
    """The first elastic modes, half as many as there are measured directions."""
    r = rigid_body_modes(freqs)
    return list(range(r, min(len(freqs), r + max(1, n_dof // 2))))


def serep(fe: np.ndarray, basis: Sequence[int], nodes: np.ndarray, test: TestShapes) -> Expansion:
    """System Equivalent Reduction Expansion Process: amplitudes q of the chosen FE modes by least squares at
    the measured directions, φ_test ≈ Φ_a q. Expansion.shape gives Φ_n q on all nodes. fe: (n_modes, N, 3)."""
    basis = list(basis)
    if not basis:
        raise ValueError("Choose at least one FE mode for the expansion.")
    if not len(test.sensor):
        raise ValueError("No measured direction is placed on the model yet.")
    Pa = at_dofs(fe[basis], nodes, test.direction)
    size = np.linalg.norm(Pa, axis=0)
    ref = np.sqrt(np.mean(fe[basis] ** 2, axis=(1, 2)) * 3 * len(Pa))
    unit = np.where(size > 0, size, 1.0)
    sv = np.linalg.svd(Pa / unit, compute_uv=False)
    cond = float(sv[0] / sv[-1]) if len(basis) <= len(Pa) and sv[-1] > 0 else float("inf")
    q = np.linalg.lstsq(Pa / unit, test.phi, rcond=1e-10)[0] / unit[:, None]
    fitted = Pa @ q
    blind = [basis[k] + 1 for k in np.flatnonzero(size < 0.02 * ref)]
    notes = []
    if len(basis) > len(Pa):
        notes.append(f"{len(basis)} FE modes but only {len(Pa)} measured directions: the expansion is not unique. Use "
                     "fewer FE modes.")
    elif cond > 1e3:
        notes.append(f"The sensors cannot tell the chosen FE modes apart (condition number {cond:.0e}): use fewer or "
                     "other FE modes.")
    elif len(basis) == len(Pa):
        notes.append("As many FE modes as measured directions: the sensors are always matched exactly, which proves "
                     "nothing.")
    if len(basis) == 1:
        notes.append("With a single FE mode every expanded shape is that mode: judge it by the match at the sensors.")
    if blind:
        notes.append(f"FE mode{'s' if len(blind) > 1 else ''} {', '.join(map(str, blind))} hardly move at the sensors.")
    match = np.array([mac(test.phi[:, [k]], fitted[:, [k]])[0, 0] for k in range(test.phi.shape[1])])
    return Expansion(basis, q, fitted, match, cond, " ".join(notes))


def mac(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Modal assurance criterion between the columns of a and b, 0…1."""
    num = np.abs(a.conj().T @ b) ** 2
    return num / (np.outer(np.sum(np.abs(a) ** 2, axis=0), np.sum(np.abs(b) ** 2, axis=0)) + 1e-300)


def parse_modes(text: str, n: int) -> List[int]:
    """'7-10, 14' -> [6, 7, 8, 9, 13]"""
    out = set()
    for part in filter(None, re.split(r"[,;\s]+", re.sub(r"\s*[-–]\s*", "-", text.strip()))):
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            raise ValueError(f"'{part}' is not a mode number or a range like 7-10.")
        a, b = int(m[1]), int(m[2] or m[1])
        if not 1 <= min(a, b) <= max(a, b) <= n:
            raise ValueError(f"'{part}': the modes are numbered 1 to {n}.")
        out.update(range(min(a, b) - 1, max(a, b)))
    return sorted(out)


def format_modes(modes: Sequence[int]) -> str:
    """[6, 7, 8, 9, 13] -> '7–10, 14'"""
    out, m = [], sorted(modes)
    while m:
        k = 1
        while k < len(m) and m[k] == m[0] + k:
            k += 1
        out.append(f"{m[0] + 1}" if k == 1 else f"{m[0] + 1}–{m[k - 1] + 1}")
        m = m[k:]
    return ", ".join(out)


def parse_chains(text: str) -> List[List[int]]:
    """'1-2-3-1, 5-6' -> [[1, 2, 3, 1], [5, 6]] (node numbers)"""
    out = []
    for part in filter(None, (x.strip() for x in re.split(r"[,;\n]+", text))):
        try:
            c = [int(x) for x in re.split(r"[-–\s]+", part)]
        except ValueError:
            raise ValueError(f"'{part}': write node numbers with dashes, like 1-2-3.") from None
        out.append(c)
    return out


def format_chains(chains: Sequence[Sequence[int]]) -> str:
    return ", ".join("-".join(map(str, c)) for c in chains)


def parse_inputs(text: str) -> List[Tuple[int, object]]:
    """'1-X, 5(0, 0, -1)' -> [(1, "-X"), (5, (0.0, 0.0, -1.0))]: test node with a local axis or a global vector."""
    out, rest = [], text.replace("−", "-").replace("–", "-").strip()
    while rest:
        g = re.match(r"(\d+)\s*(?:([+-]?)\s*([XYZxyz])|\(([^)]*)\))\s*(?:[,;\n]\s*|$)", rest)
        v = None
        if g and g[4] is not None:
            try:
                v = tuple(float(x) for x in re.split(r"[,;\s]+", g[4].strip()))
            except ValueError:
                g = None
            if g and (len(v) != 3 or not np.isfinite(v).all() or not any(v)):
                g = None
        if not g:
            raise ValueError(f"Input '{rest[:30]}': write the node and the direction, like 1-X or 5(0, 0, -1).")
        out.append((int(g[1]), v or (g[2] or "+") + g[3].upper()))
        rest = rest[g.end():]
    return out


def format_inputs(inputs: Sequence[Tuple[int, object]]) -> str:
    return ", ".join(f"{n}{d}" if isinstance(d, str) else f"{n}({', '.join(f'{x:.4g}' for x in d)})" for n, d in inputs)


def input_axis(d, axes: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Global unit vector of an input of parse_inputs; None if the node has no axes."""
    if isinstance(d, str):
        return None if axes is None else (-1 if d[0] == "-" else 1) * axes[AXES.index(d[1])]
    return np.array(d) / np.linalg.norm(d)


def name_input(v: np.ndarray, axes: Optional[np.ndarray]):
    """The local axis along the global vector v, or the vector."""
    if axes is not None:
        c = axes @ v
        k = int(np.argmax(np.abs(c)))
        if abs(c[k]) > 0.9999:
            return ("-" if c[k] < 0 else "+") + AXES[k]
    return tuple(round(float(x), 6) + 0.0 for x in v)


def cut(chains: Sequence[Sequence[int]], a: int, b: int) -> Optional[List[List[int]]]:
    """The chains without the line a-b; None if there is no such line."""
    out, found = [], False
    for c in chains:
        part = list(c[:1])
        for x, y in zip(c, c[1:]):
            if {x, y} == {a, b}:
                found = True
                out.append(part)
                part = []
            part.append(y)
        out.append(part)
    return [c for c in out if len(c) > 1] if found else None


def ring_order(points: np.ndarray, axis: int = 2) -> np.ndarray:
    """Order of points by their angle around the given axis through their centre, starting at 0°."""
    p = points - points.mean(axis=0)
    a, b = p[:, (axis + 1) % 3], p[:, (axis + 2) % 3]
    angle = np.degrees(np.arctan2(b, a)) % 360
    return np.argsort(np.where(angle > 359.99, 0, angle), kind="stable")


# ============================================================================= saving
# VTK: for the number of corners the order of the corners that turns an element inside out, its edges and faces in
# the order of their middle nodes, and the cell type for every number of nodes
_VTK = {4: ((0, 2, 1, 3), [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)], {4: 10, 10: 24}),
        5: ((0, 3, 2, 1, 4), [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4)], {5: 14, 13: 27}),
        6: ((0, 2, 1, 3, 5, 4), [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5),
                                 (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)], {6: 13, 15: 26, 18: 32}),
        8: ((0, 3, 2, 1, 4, 7, 6, 5), [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5),
                                       (2, 6), (3, 7), (0, 3, 7, 4), (1, 2, 6, 5), (0, 1, 5, 4), (3, 2, 6, 7),
                                       (0, 1, 2, 3), (4, 5, 6, 7), tuple(range(8))], {8: 12, 20: 25, 27: 29})}


def vtk_volumes(points: np.ndarray, cells: Dict[str, np.ndarray]) -> List[Tuple[int, np.ndarray]]:
    """Volume elements in the node order of VTK: [(cell type, (n, nodes))]. Orientation and middle nodes are found
    from the coordinates, because MED files number the elements the other way round."""
    out = []
    for t, c in cells.items():
        nc = _TYPES[t][1]
        turn, middles, kinds = _VTK[nc]
        X = points[c[:, :nc]]
        base = {4: 3, 5: 4, 6: 3, 8: 4}[nc]
        normal = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]) if base == 3 else \
            np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 1])
        up = np.einsum("nd,nd->n", normal, X[:, base:].mean(axis=1) - X[:, :base].mean(axis=1)) > 0
        for part, order in ((c[up], tuple(range(nc))), (c[~up], turn)):
            if not len(part):
                continue
            corners, extra = part[:, order], part[:, nc:]
            if extra.shape[1]:
                some = slice(None, None, max(1, len(part) // 2000))
                P, Q = points[corners[some]], points[extra[some]]
                d = np.array([np.linalg.norm(Q - P[:, list(e)].mean(axis=1)[:, None], axis=2).mean(axis=0)
                              for e in middles[:extra.shape[1]]])
                at = np.argmin(d, axis=1)
                corners = np.hstack([corners, extra[:, at]]) if len(set(at)) == len(at) else corners
            out.append((kinds[corners.shape[1]], corners))
    return out


def save_shapes(path: str, points, ids, tris, lines, phi, f, zeta, name: str = "", volumes=None, progress=None) -> None:
    """Shapes phi (n_modes, N, 3) with their mesh: .vtu (ParaView) or .uff (datasets 15, 82 and 55).
    volumes: see vtk_volumes(), only for .vtu."""
    if path.lower().endswith(".vtu"):
        _save_vtu(path, points, ids, tris, lines, phi, f, volumes or [], progress or (lambda x: None))
    else:
        _save_uff(path, points, ids, tris, lines, phi, f, zeta, name)


def _save_vtu(path, points, ids, tris, lines, phi, f, volumes, tell):
    def arr(name, a, n=1, kind="Float64"):
        a = np.asarray(a)
        text = "\n".join(" ".join((f"{x:.9g}" if kind == "Float64" else str(int(x))) for x in row)
                         for row in a.reshape(-1, n))
        return f'<DataArray type="{kind}" Name="{name}" NumberOfComponents="{n}" format="ascii">\n{text}\n</DataArray>\n'
    cells = [(t, c.shape[1], c) for t, c in volumes] + \
        [(5, 3, np.asarray(tris).reshape(-1, 3)), (3, 2, np.asarray(lines).reshape(-1, 2))]
    if not sum(len(c) for *_, c in cells):
        cells = [(1, 1, np.arange(len(points)).reshape(-1, 1))]
    conn = np.concatenate([c.ravel() for *_, c in cells])
    size = np.concatenate([np.full(len(c), k) for _, k, c in cells])
    kind = np.concatenate([np.full(len(c), t) for t, _, c in cells])
    with open(path, "w", encoding="utf-8") as fh:
        fh.write('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n'
                 f'<UnstructuredGrid>\n<Piece NumberOfPoints="{len(points)}" NumberOfCells="{len(size)}">\n<PointData>\n')
        fh.write(arr("node_number", ids, 1, "Int64"))
        for k, v in enumerate(phi):
            tag = f"mode_{k + 1:02d}_{f[k]:.2f}Hz"
            fh.write(arr(tag, np.real(v), 3))
            if np.abs(np.imag(v)).max() > 1e-6 * np.abs(v).max():
                fh.write(arr(tag + "_imag", np.imag(v), 3))
            tell((k + 1) / (len(phi) + 1))
        fh.write("</PointData>\n<Points>\n" + arr("Points", points, 3) + "</Points>\n<Cells>\n")
        fh.write(arr("connectivity", conn, 1, "Int64") + arr("offsets", np.cumsum(size), 1, "Int64")
                 + arr("types", kind, 1, "UInt8"))
        fh.write("</Cells>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n")


def _save_uff(path, points, ids, tris, lines, phi, f, zeta, name):
    import pyuff
    n = len(points)
    sets = [dict(type=15, node_nums=np.asarray(ids), def_cs=np.zeros(n, int), disp_cs=np.zeros(n, int),
                 color=np.ones(n, int), x=points[:, 0], y=points[:, 1], z=points[:, 2])]
    chains = []
    for t in np.asarray(tris).reshape(-1, 3):
        chains += [ids[t[0]], ids[t[1]], ids[t[2]], ids[t[0]], 0]
    for a, b in np.asarray(lines).reshape(-1, 2):
        chains += [ids[a], ids[b], 0]
    if chains:
        sets.append(dict(type=82, trace_num=1, n_nodes=len(chains), color=1, id="mesh", nodes=np.array(chains)))
    for k, v in enumerate(phi):
        z = float(zeta[k]) if zeta is not None else 0.0
        wn = 2 * np.pi * f[k]
        p = wn * (-z + 1j * np.sqrt(max(0.0, 1 - z ** 2)))
        sets.append(dict(type=55, id1=f"Mode {k + 1}: {f[k]:.4f} Hz, {100 * z:.4f} % damping", id2=name[:80] or "NONE",
                         id3="pymodalhammer mode shapes", id4="NONE", id5="NONE", model_type=1, analysis_type=3, data_ch=2,
                         spec_data_type=8, data_type=5, n_data_per_node=3, load_case=1, mode_n=k + 1, eig=p, modal_a=0j,
                         modal_b=0j, node_nums=np.asarray(ids), r1=v[:, 0].astype(complex), r2=v[:, 1].astype(complex),
                         r3=v[:, 2].astype(complex)))
    if os.path.exists(path):
        os.remove(path)
    pyuff.UFF(path).write_sets(sets, mode="overwrite")
