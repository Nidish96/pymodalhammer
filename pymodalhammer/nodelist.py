# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 The pymodalhammer authors
# This file is part of pymodalhammer; see the LICENSE file for the full GPL v3 terms. It comes from the
# companion program pymodalshaker (https://github.com/Nidish96/pymodalshaker).

"""Lists of test nodes and inputs as CSV, for the Sensor Placement and Mode Shapes tabs (Qt-free).

One row per node, or per measured direction. Lists made elsewhere work as well: FE node numbers only, or the
columns node, x, y, z, with or without a header line."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SENSOR, INPUT = "sensor", "input"
COLUMNS = ("type", "number", "fe_node", "x", "y", "z", "direction", "dir_x", "dir_y", "dir_z", "local_axes")
# other names of the columns; "node" is the test node, or the FE node if there is nothing else
_ALIAS = {"sensor": "number", "no": "number", "no.": "number", "node": "number", "test_node": "number", "fe": "fe_node",
          "fe_id": "fe_node", "measures": "direction", "kind": "type"}


@dataclass
class Entry:
    kind: str = SENSOR
    number: int = 0
    fe: Optional[int] = None            # node number in the FE mesh
    xyz: Optional[Tuple[float, float, float]] = None
    direction: str = ""                 # Normal, X, Y, Z (with - in front: against it), Triaxial, Custom; or unknown
    vector: Optional[Tuple[float, float, float]] = None         # global direction, except for Triaxial
    local_axes: str = ""                # of the Mode Shapes tab


def _num(x) -> str:
    return "" if x is None else f"{x:.9g}"


def save(path: str, entries: Sequence[Entry]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for e in entries:
            row = [e.kind, e.number, "" if e.fe is None else e.fe, *(_num(v) for v in e.xyz or (None,) * 3)]
            if e.direction == "Triaxial":
                for a, v in zip("XYZ", np.eye(3, dtype=int)):
                    w.writerow([*row, a, *v, e.local_axes])
            else:
                w.writerow([*row, e.direction, *(_num(v) for v in e.vector or (None,) * 3), e.local_axes])


def _rows(text: str) -> List[List[str]]:
    lines = [x for x in text.splitlines() if x.strip() and not x.lstrip().startswith("#")]
    if any(";" in x for x in lines):                            # Excel where the decimal sign is a comma
        return [[c.strip().replace(",", ".") for c in r] for r in csv.reader(lines, delimiter=";")]
    if any("\t" in x for x in lines):
        return [[c.strip().replace(",", ".") for c in x.split("\t")] for x in lines]
    if any("," in x for x in lines):
        return [[c.strip() for c in r] for r in csv.reader(lines)]
    return [x.split() for x in lines]


def load(path: str) -> List[Entry]:
    """Raises ValueError if it is not a list of nodes."""
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        rows = [r for r in ([*x] for x in _rows(fh.read())) if any(r)]
    if not rows:
        raise ValueError("The file is empty.")

    def number(x: str, what: str) -> float:
        try:
            v = float(x)
        except ValueError:
            raise ValueError(f"'{x[:40]}' is not a {what}.") from None
        if not np.isfinite(v):
            raise ValueError(f"'{x[:40]}' is not a {what}.")
        return v

    def whole(x: str) -> int:
        v = number(x, "node number")
        if v != int(v):
            raise ValueError(f"'{x}' is not a node number.")
        return int(v)
    head = [_ALIAS.get(c.lower().replace(" ", "_"), c.lower().replace(" ", "_")) for c in rows[0]]
    if not any(re.search("[A-Za-z]", c) for c in rows[0]):
        n = [sum(map(bool, r)) for r in rows]
        if max(n) == 1 or (len(rows) == 1 and all(re.fullmatch(r"\d+", c) for c in rows[0] if c)) or \
                (min(n) != max(n) and all(re.fullmatch(r"\d+", c) for r in rows for c in r if c)):
            return [Entry(number=k + 1, fe=whole(c)) for k, c in enumerate(c for r in rows for c in r if c)]
        head = ["number", "fe_node"] if max(n) == 2 else ["number", "x", "y", "z", "direction"]
        rows = [[]] + rows
    elif "number" in head and "fe_node" not in head and "x" not in head:
        head[head.index("number")] = "fe_node"
    if "fe_node" not in head and not {"x", "y", "z"} <= set(head):
        raise ValueError("The list needs a column 'fe_node', or the columns 'x', 'y' and 'z'.")
    out: List[Entry] = []
    seen: Dict[Tuple[str, int], Entry] = {}
    for r in rows[1:]:
        d = {k: v for k, v in zip(head, r) if v}
        if not d:
            continue
        kind = INPUT if d.get("type", "").lower() in (INPUT, "force", "excitation", "reference") else SENSOR
        count = max((e.number for e in out if e.kind == kind), default=0) + 1
        e = Entry(kind, whole(d["number"]) if "number" in d else count, whole(d["fe_node"]) if "fe_node" in d else None)
        for name, cols in (("xyz", ("x", "y", "z")), ("vector", ("dir_x", "dir_y", "dir_z"))):
            if all(c in d for c in cols):
                setattr(e, name, tuple(number(d[c], "number") for c in cols))
        t = d.get("direction", "").replace("−", "-").replace(" ", "")
        word = t.lstrip("+-").lower()
        name = {"normal": "Normal", "outwardnormal": "Normal", "x": "X", "y": "Y", "z": "Z", "triaxial": "Triaxial",
                "xyz": "Triaxial", "custom": "Custom"}.get(word, "")
        e.direction = ("-" if t.startswith("-") and name in ("Normal", "X", "Y", "Z") else "") + name
        e.local_axes = d.get("local_axes", "")
        if e.fe is None and e.xyz is None:
            raise ValueError(f"No node number and no coordinates in the row '{', '.join(r)[:60]}'.")
        old = seen.get((kind, e.number)) if kind == SENSOR else None
        if old is not None:
            if (old.fe, old.xyz) != (e.fe, e.xyz):
                raise ValueError(f"Node {e.number} is in the list twice, at different places.")
            if old.direction != e.direction:                    # several directions of one sensor
                old.direction, old.vector = "Triaxial", None
            continue
        seen[kind, e.number] = e
        out.append(e)
    if not out:
        raise ValueError("There is no node in the list.")
    return out


def locate(e: Entry, model) -> Tuple[int, float]:
    """Position of an entry in the FE model and its distance to the coordinates in the list. The coordinates
    decide if the mesh has other node numbers. (-1, 0): not in this model."""
    i = model.index(e.fe) if e.fe is not None else -1
    if e.xyz is None:
        return i, 0.0
    if i >= 0:
        d = float(np.linalg.norm(model.points[i] - e.xyz))
        if d <= 1e-3 * model.size:
            return i, d
    d = np.linalg.norm(model.points - np.array(e.xyz), axis=1)
    if model.on_surface.any():
        d[~model.on_surface] = np.inf
    k = int(np.argmin(d))
    return (-1, 0.0) if d[k] > 0.25 * model.size else (k, float(d[k]))
