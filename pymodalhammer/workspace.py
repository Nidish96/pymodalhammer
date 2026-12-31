# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 The pymodalhammer authors
# This file is part of pymodalhammer; see the LICENSE file for the full GPL v3 terms. It comes from the
# companion program pymodalshaker (https://github.com/Nidish96/pymodalshaker).

"""Workspace files (.pmhw): the state of all tabs, to continue later. A zip archive with workspace.json and the hits
of the point being measured, which are nowhere else yet. Saved points and FE models are not copied: the file keeps their
paths, absolute and relative to itself, so that a project folder can be moved as a whole. Qt-free."""

from __future__ import annotations

import io
import json
import os
import re
import zipfile
from dataclasses import asdict
from typing import Any, Callable, Dict, Iterable, List, Tuple

import numpy as np

from .config import AppConfig
from .processing import Check, Hit, PointSession

FORMAT, VERSION, EXTENSION = "pymodalhammer workspace", 1, ".pmhw"


def _walk(x: Any, fn: Callable[[str], str]) -> Any:
    """A copy of x with fn applied to every string value."""
    if isinstance(x, dict):
        return {k: _walk(v, fn) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_walk(v, fn) for v in x]
    return fn(x) if isinstance(x, str) else x


def content(state: Any) -> str:
    """The state as text without the parts called 'look' (selection, zoom...), to see whether it has changed."""
    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k != "look"}
        return [strip(v) for v in x] if isinstance(x, (list, tuple)) else x
    return json.dumps(strip(state), sort_keys=True)


def save(path: str, state: Dict, arrays: Dict[str, np.ndarray]) -> None:
    here, files = os.path.dirname(os.path.abspath(path)), {}

    def note(s: str) -> str:
        if os.path.isabs(s) and os.path.exists(s):
            try:
                files[s] = os.path.relpath(s, here).replace("\\", "/")
            except ValueError:                          # another drive
                files[s] = ""
        return s
    _walk(state, note)
    from . import __version__
    text = json.dumps({"format": FORMAT, "version": VERSION, "app_version": __version__, "files": files, "state": state},
                      indent=1, ensure_ascii=False)
    part = path + ".part"                               # an old workspace stays intact if writing fails
    try:
        with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("workspace.json", text)
            if arrays:
                b = io.BytesIO()
                np.savez(b, **arrays)
                z.writestr("measurement.npz", b.getvalue())
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)


def load(path: str) -> Tuple[Dict, Dict[str, np.ndarray], Dict[str, str]]:
    """(state, arrays, files): files maps the paths in the state to where they are now, '' if they are not found."""
    try:
        with zipfile.ZipFile(path) as z:
            d = json.loads(z.read("workspace.json"))
            arrays = {}
            if "measurement.npz" in z.namelist():
                with np.load(io.BytesIO(z.read("measurement.npz")), allow_pickle=False) as a:
                    arrays = {k: a[k] for k in a.files}
        if d["format"] != FORMAT or not isinstance(d["state"], dict):
            raise ValueError
    except (zipfile.BadZipFile, KeyError, ValueError, TypeError) as e:
        raise ValueError("This is not a workspace saved by pymodalhammer, or the file is damaged.") from e
    if d["version"] > VERSION:
        raise ValueError(f"It was saved by a newer version of pymodalhammer ({d.get('app_version', '?')}).")
    here, files = os.path.dirname(os.path.abspath(path)), {}
    for old, rel in d.get("files", {}).items():
        near = os.path.normpath(os.path.join(here, rel)) if rel else ""
        files[old] = near if near and os.path.exists(near) else old if os.path.exists(old) else ""
    return d["state"], arrays, files


def located(files: Dict[str, str], old: str, new: str) -> None:
    """The user found one file: look for the other missing ones at the same places relative to it."""
    files[old] = new
    a, b = re.split(r"[\\/]", old), re.split(r"[\\/]", os.path.normpath(new))
    while a and b and a[-1] == b[-1]:
        a.pop()
        b.pop()
    for p, q in files.items():
        parts = re.split(r"[\\/]", p)
        if not q and parts[:len(a)] == a:
            there = os.sep.join(b + parts[len(a):])
            if os.path.exists(there):
                files[p] = there


def missing(files: Dict[str, str], needed: Iterable[str]) -> List[str]:
    return [p for p in dict.fromkeys(needed) if p and not (files.get(p) or os.path.exists(p))]


def replaced(state: Dict, files: Dict[str, str]) -> Dict:
    """The state with the present paths."""
    return _walk(state, lambda s: files.get(s) or s)


# ----------------------------------------------------------------------------- the point being measured
_HIT = ("number", "segment", "sample", "fs", "pre", "status", "reason", "wall_time")


def session_state(s: PointSession) -> Dict:
    """A point with its hits, as JSON data; the records are in session_arrays()."""
    return {"fs": float(s.fs), "segment": int(s.segment),
            "hits": [{**{k: getattr(h, k) for k in _HIT}, "sample": int(h.sample), "pulses": [int(p) for p in h.pulses],
                      "checks": [{**asdict(c), "ok": bool(c.ok)} for c in h.checks]} for h in s.hits]}


def session_arrays(s: PointSession) -> Dict[str, np.ndarray]:
    out = {f"hit{i}": h.data for i, h in enumerate(s.hits)}
    out.update({f"trig{i}": h.trig_wave for i, h in enumerate(s.hits) if h.trig_wave is not None})
    return out


def restore_session(d: Dict, arrays: Dict[str, np.ndarray], cfg: AppConfig) -> PointSession:
    """The point with its hits, to continue or save it. cfg: the setup it was measured with."""
    s = PointSession(cfg.labelled_channels(), cfg.reference_index(), cfg.acq, d["fs"])
    s.segment = d["segment"]
    for i, h in enumerate(d["hits"]):
        s.add(Hit(**{k: h[k] for k in _HIT}, data=arrays[f"hit{i}"], checks=[Check(**c) for c in h["checks"]],
                  pulses=list(h["pulses"]), trig_wave=arrays.get(f"trig{i}")))
    return s
