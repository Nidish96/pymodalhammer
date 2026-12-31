# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 The pymodalhammer authors
# This file is part of pymodalhammer; see the LICENSE file for the full GPL v3 terms. It comes from the
# companion program pymodalshaker (https://github.com/Nidish96/pymodalshaker).

"""Optimal sensor placement on an FE model (Qt-free).

The sensors must tell the target modes apart and measure all of them well. With the target modes at the measured
directions Φ_s, that means a large determinant of the information matrix Q = Φ_sᵀ Φ_s and small off-diagonal
terms in the AutoMAC of Φ_s. Methods:

- Effective independence (EfI): D. C. Kammer, J. Guidance Control Dyn. 14 (1991) 251-259. Remove, one by one, the
  candidate that contributes least to det Q. For triaxial sensors: Kammer and Tinker, MSSP 18 (2004) 29-41.
- EfI-DPR: EfI weighted with the average driving-point residue Σ φ²/ω: N. Imamovic, PhD thesis, Imperial College
  London (1998).
- QR: pivoted QR decomposition of Φᵀ: C. Schedlinski and M. Link, IMAC XIV (1996).
- MinMAC: add the sensor that gives the smallest off-diagonal AutoMAC term: T. G. Carne and C. R. Dohrmann,
  IMAC XIII (1995).

Inputs are rated by the optimum driving point (ODP) of Imamovic's thesis, the product of the motions of all target
modes at the input; see also G. Pasch et al., J. Vib. Control 29 (2023), doi 10.1177/10775463211064699. Here every
motion is relative to the largest one of its mode, and the n-th root of the product makes it a percentage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

METHODS = {"Effective independence (EfI)": "efi", "EfI, weighted by response": "dpr", "QR decomposition": "qr",
           "MinMAC": "minmac"}
METHOD_TIPS = {
    "efi": "Keeps the places that make the modes most independent (largest determinant of the information matrix). The "
           "usual first choice.",
    "dpr": "EfI times the average driving-point residue: avoids places that hardly move. For noisy measurements.",
    "qr": "Picks the largest independent places one after the other. Fast; best with few sensors.",
    "minmac": "Adds the place that makes the modes most different (smallest off-diagonal AutoMAC). For comparing test and "
              "FE modes."}

NORMAL, GX, GY, GZ, TRIAX = "Normal", "X", "Y", "Z", "Triaxial"
DIRECTIONS = (NORMAL, GX, GY, GZ, TRIAX)
BEST = "Best of X, Y, Z"


@dataclass
class Spot:
    """One sensor of the plan."""
    node: int                           # position in the FE model
    direction: str = NORMAL
    keep: bool = False                  # the estimation must not change it


def axes(direction: str, normal: np.ndarray) -> np.ndarray:
    """Measured global directions (r, 3) of a sensor."""
    if direction == TRIAX:
        return np.eye(3)
    if direction == NORMAL:
        return np.asarray(normal, float).reshape(1, 3)
    return np.eye(3)[["XYZ".index(direction)]]


def unit_modes(phi: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Target modes (m, N, 3) scaled to a mean square of 1 on the nodes `use`."""
    rms = np.sqrt(np.mean(np.sum(phi[:, use] ** 2, axis=2), axis=1))
    return phi / np.where(rms > 0, rms, 1.0)[:, None, None]


def rows(phi: np.ndarray, spots: Sequence[Spot], normals: np.ndarray) -> List[np.ndarray]:
    """Target modes at each sensor: (r, m) arrays."""
    return [axes(s.direction, normals[s.node]) @ phi[:, s.node].T for s in spots]


# ============================================================================= quality
@dataclass
class Quality:
    automac: np.ndarray                 # (m, m)
    worst: float                        # largest off-diagonal term
    pair: tuple                         # its modes (positions in the target modes)
    cond: float                         # condition number of the modes at the sensors
    share: np.ndarray                   # (n_sensors,) 0…1: part of det Q that is lost without this sensor
    n_dof: int


def automac(P: np.ndarray) -> np.ndarray:
    G = P.T @ P
    d = np.diag(G).copy()
    d[d <= 0] = np.inf
    return G ** 2 / np.outer(d, d)


def _off(M: np.ndarray) -> np.ndarray:
    M = np.abs(M).copy()
    M[..., range(M.shape[-1]), range(M.shape[-1])] = 0
    return M


def quality(parts: Sequence[np.ndarray]) -> Quality:
    """parts: see rows()."""
    P = np.concatenate(parts)
    m = P.shape[1]
    A = automac(P)
    off = _off(A)
    i, j = np.unravel_index(int(np.argmax(off)), off.shape)
    size = np.linalg.norm(P, axis=0)
    s = np.linalg.svd(P / np.where(size > 0, size, 1.0), compute_uv=False)
    cond = float(s[0] / s[-1]) if len(P) >= m and s[-1] > 1e-12 * s[0] and size.all() else float("inf")
    if np.isfinite(cond):
        inv = np.linalg.inv(P.T @ P)
        share = np.array([1 - np.linalg.det(np.eye(len(b)) - b @ inv @ b.T) for b in parts]).clip(0, 1)
    else:
        share = np.ones(len(parts))
    return Quality(A, float(off[i, j]), tuple(sorted((int(i), int(j)))), cond, share, len(P))


def gain(phi: np.ndarray, parts: Sequence[np.ndarray], direction: str, normals: np.ndarray) -> np.ndarray:
    """What one more sensor would add at every node, 0…1 (relative to the best node): log of the factor on det Q."""
    m = len(phi)
    Q = np.eye(m) * 1e-3                                       # defined also with too few sensors
    for b in parts:
        Q = Q + b.T @ b
    inv = np.linalg.inv(Q)
    if direction in (TRIAX, BEST):
        B = phi.transpose(1, 2, 0)                             # (N, 3, m)
        g = B @ inv @ B.transpose(0, 2, 1)
        v = np.linalg.slogdet(np.eye(3) + g)[1] if direction == TRIAX else \
            np.log1p(np.diagonal(g, axis1=1, axis2=2).max(axis=1))
    else:
        b = np.einsum("mnd,nd->nm", phi, normals) if direction == NORMAL else phi[:, :, "XYZ".index(direction)].T
        v = np.log1p(np.einsum("ni,ij,nj->n", b, inv, b))
    return v / (v.max() or 1.0)


# ============================================================================= placement
@dataclass
class Plan:
    spots: List[Spot]                   # the chosen sensors, most important first (kept ones before)
    counts: np.ndarray                  # numbers of sensors ...
    worst: np.ndarray                   # ... with their largest off-diagonal AutoMAC
    cond: np.ndarray                    # ... and condition number
    note: str = ""


def _spaced(points: np.ndarray, score: np.ndarray, distance: float, fixed: np.ndarray) -> np.ndarray:
    """Candidates at least `distance` apart, the best first; points nearer than that to `fixed` drop out."""
    from scipy.spatial import cKDTree
    n = len(points)
    free = np.ones(n, bool)
    tree = cKDTree(points)
    for p in fixed:
        free[tree.query_ball_point(p, max(distance, 0) * (1 - 1e-9))] = False
    keep = []
    for k in np.argsort(-score, kind="stable").tolist():
        if free[k]:
            keep.append(k)
            free[tree.query_ball_point(points[k], max(distance, 0) * (1 - 1e-9))] = False
    return np.array(keep, int)


def _loss(B: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """1 - det(I - b Q⁻¹ bᵀ) for the candidates B (n, r, m): the part of det Q that each one carries."""
    g = B @ np.linalg.pinv(Q, rcond=1e-10, hermitian=True) @ B.transpose(0, 2, 1)
    return g[:, 0, 0] if B.shape[1] == 1 else 1 - np.linalg.det(np.eye(B.shape[1]) - g)


def _backward(B, F, weight, stop, limit, tell):
    """Effective independence: order of the free candidates, the last survivor first, down to `stop`."""
    alive, removed = np.arange(len(B)), []
    n0 = len(B)
    while len(alive) > stop:
        X = B[alive]
        e = _loss(X, np.einsum("nri,nrj->ij", X, X) + F) * weight[alive]
        k = max(1, len(alive) // 25) if len(alive) > limit else 1        # many at once while there are plenty
        out = np.argsort(e, kind="stable")[:min(k, len(alive) - stop)]
        removed.extend(alive[out].tolist())
        alive = np.delete(alive, out)
        tell(1 - np.log(max(len(alive), 1)) / np.log(max(n0, 2)))
    X = B[alive]                                               # the rest in the order of their importance
    e = _loss(X, np.einsum("nri,nrj->ij", X, X) + F) * weight[alive]
    return alive[np.argsort(-e, kind="stable")].tolist() + removed[::-1]


def _pivots(B, start, count, tell):
    """Pivoted QR of the modes, started again with the remaining candidates after every full set. start: rows
    of the sensors that are already there."""
    m, order, free = B.shape[2], [], np.ones(len(B), bool)
    first = True
    while len(order) < count and free.any():
        R = B.copy()

        def project(b):
            nonlocal R
            u, s, vt = np.linalg.svd(b, full_matrices=False)
            v = vt[s > 1e-9 * (s.max(initial=0) or 1)]
            R = R - R @ v.T @ v
            return len(v)
        rank = project(start) if first and len(start) else 0
        first = False
        while rank < m and len(order) < count and free.any():
            size = np.where(free, np.sum(R ** 2, axis=(1, 2)), -1)
            k = int(np.argmax(size))
            if size[k] <= 1e-18:
                break
            order.append(k)
            free[k] = False
            rank += project(R[k].copy())
            tell(len(order) / count)
        if rank == 0:
            break
    return order


def _minmac(B, start, count, tell):
    m = B.shape[2]
    order = _pivots(B, start, max(0, int(np.ceil((m - len(start)) / B.shape[1]))), lambda x: None)[:count]
    G = start.T @ start + np.einsum("nri,nrj->ij", B[order], B[order])
    free = np.ones(len(B), bool)
    free[order] = False
    while len(order) < count and free.any():
        idx, best = np.flatnonzero(free), []
        for a in range(0, len(idx), 2000):
            X = B[idx[a:a + 2000]]
            H = G + np.einsum("nri,nrj->nij", X, X)
            d = np.sqrt(np.maximum(np.diagonal(H, axis1=1, axis2=2), 1e-300))
            best.append(_off(H / (d[:, :, None] * d[:, None, :])).max(axis=(1, 2)))
        k = int(idx[np.argmin(np.concatenate(best))])
        order.append(k)
        free[k] = False
        G = G + B[k].T @ B[k]
        tell(len(order) / count)
    return order


def estimate(points: np.ndarray, normals: np.ndarray, phi: np.ndarray, freqs: np.ndarray, candidates: np.ndarray,
             count: int, direction: str = NORMAL, method: str = "efi", distance: float = 0.0,
             keep: Sequence[Spot] = (), progress=None) -> Plan:
    """Places for `count` sensors, the ones to keep included.

    points, normals: (N, 3) of the FE nodes; phi: target modes (m, N, 3); candidates: node positions that can carry
    a sensor; distance: smallest distance between two sensors. progress(x): called with 0…1."""
    tell = progress or (lambda x: None)
    keep, m = list(keep), len(phi)
    candidates = np.asarray(candidates, int)
    if direction == NORMAL:
        some = len(candidates) > 0
        candidates = candidates[np.linalg.norm(normals[candidates], axis=1) > 0.5]
        if some and not len(candidates):
            raise ValueError("These nodes have no surface normal. Choose another direction to measure.")
    if not len(candidates):
        raise ValueError("There is no node left that can carry a sensor.")
    if m == 0:
        raise ValueError("Choose at least one mode to measure.")
    r = 3 if direction == TRIAX else 1
    fixed = np.concatenate(rows(phi, keep, normals)) if keep else np.zeros((0, m))
    least = len(keep) + int(np.ceil(max(0, m - len(fixed)) / r))
    count, notes = max(count, len(keep)), []
    if count < least:
        notes.append(f"{count} sensor{'s' if count > 1 else ''} cannot tell {m} modes apart, that takes at least {least}. "
                     "These are the best places for what is there.")
    X = phi[:, candidates].transpose(1, 2, 0)                  # (n, 3, m)
    names = [direction] * len(candidates)
    if direction == NORMAL:
        X = np.einsum("nd,ndm->nm", normals[candidates], X)[:, None, :]
    elif direction == BEST:
        names = [a for a in (GX, GY, GZ) for _ in candidates]
        X = np.concatenate([X[:, [k]] for k in range(3)])
        candidates = np.tile(candidates, 3)
    elif direction != TRIAX:
        X = X[:, ["XYZ".index(direction)]]
    F = fixed.T @ fixed
    s = np.linalg.eigvalsh(np.einsum("nri,nrj->ij", X, X) / max(len(X), 1) + F)
    if s[0] < 1e-9 * s[-1]:
        notes.append("The chosen modes cannot be told apart with these places and directions, whatever the number of "
                     "sensors. Triaxial sensors, another direction or more places may help.")
    w = np.ones(len(X))
    if method == "dpr":
        w = np.sum(np.sum(X ** 2, axis=1) / np.maximum(freqs, 1e-3 * (np.max(freqs) or 1)), axis=1)
        w = w / (w.max() or 1.0)
    score = _loss(X, np.einsum("nri,nrj->ij", X, X) + F) * w if method != "qr" else np.sum(X ** 2, axis=(1, 2))
    P = points[candidates]
    if direction == BEST:                                      # one axis per place
        distance = max(distance, 1e-9 * (np.linalg.norm(np.ptp(points, axis=0)) or 1))
    sel = _spaced(P, score, distance, points[[k.node for k in keep]] if keep else np.zeros((0, 3)))
    tell(0.1)
    B, w = X[sel], w[sel]
    want = count - len(keep)
    more = min(len(B), max(want, int(np.ceil(max(3 * count, 24))) - len(keep)))           # for the curve
    if len(B) < want:
        notes.append(f"Only {len(B) + len(keep)} sensors fit with this distance.")
    step = lambda x: tell(0.1 + 0.8 * min(max(x, 0.0), 1.0))
    if method == "qr":
        order = _pivots(B, fixed, more, step)
    elif method == "minmac":
        order = _minmac(B, fixed, more, step)
    else:
        stop = max(1, least - len(keep))
        order = _backward(B, F, w, stop, max(4 * more, 300), step)
        if want < stop:                                        # fewer sensors than modes: the largest independent ones first
            head = order[:stop]
            first = _pivots(B[head], fixed, len(head), lambda x: None)
            order = [head[k] for k in first] + [k for j, k in enumerate(head) if j not in first] + order[stop:]
        order = order[:more]
    spots = keep + [Spot(int(candidates[sel[k]]), names[sel[k]]) for k in order]
    parts = rows(phi, spots, normals)
    counts = np.arange(max(1, min(least, count, len(spots))), len(spots) + 1)
    q = [quality(parts[:n]) for n in counts]
    tell(1.0)
    return Plan(spots[:count], counts, np.array([x.worst for x in q]), np.array([x.cond for x in q]), " ".join(notes))


# ============================================================================= inputs
DRIVE_DIRECTIONS = ("-Normal", "Normal", "X", "-X", "Y", "-Y", "Z", "-Z", "Custom")
WEAK = 0.1                              # an input below this part of the best place hardly excites a mode


@dataclass
class Drive:
    """An input: shaker or hammer."""
    node: int                           # position in the FE model
    direction: str = "-Normal"          # of the force; -Normal: into the part
    vector: Optional[Tuple[float, float, float]] = None         # for Custom


def drive_axis(d: Drive, normal: np.ndarray) -> np.ndarray:
    """Global unit vector of the force; zeros without a surface normal."""
    name = d.direction.lstrip("-")
    v = np.asarray(d.vector if name == "Custom" else normal if name == NORMAL else np.eye(3)["XYZ".index(name)], float)
    n = np.linalg.norm(v)
    return (-1 if d.direction.startswith("-") else 1) * v / n if n > 0 else np.zeros(3)


def peaks(phi: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Largest motion of every mode on the nodes `use`."""
    p = np.sqrt(np.max(np.sum(phi[:, use] ** 2, axis=2), axis=1))
    return np.where(p > 0, p, 1.0)


def excitation(phi: np.ndarray, peak: np.ndarray, drives: Sequence[Drive], normals: np.ndarray) -> np.ndarray:
    """(n_drives, n_modes) 0…1: motion of the mode at the input along the force, relative to its largest motion
    anywhere. The modal force is proportional to it."""
    if not drives:
        return np.zeros((0, len(phi)))
    return np.array([np.abs(phi[:, d.node] @ drive_axis(d, normals[d.node])) / peak for d in drives])


FLOOR = 0.01                            # motions below this count as this much in the score


def score(e: np.ndarray) -> np.ndarray:
    """Geometric mean over the modes (axis 0) of their excitation 0…1. A poorly excited mode lowers it, but does not
    decide alone; the ranking does not depend on how the single modes are scaled."""
    return np.exp(np.log(np.maximum(e, FLOOR)).mean(axis=0))


def drive_map(phi: np.ndarray, peak: np.ndarray, direction: Drive, others: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """score() of an input in this direction at every node, together with the other inputs (their excitation());
    every mode counts with its best input."""
    if direction.direction.endswith(NORMAL):
        v = np.abs(np.einsum("mnd,nd->mn", phi, normals))
    else:
        v = np.abs(phi @ drive_axis(direction, np.zeros(3)))
    v = v / peak[:, None]
    if len(others):
        v = np.maximum(v, others.max(axis=0)[:, None])
    return score(v)


def drive_point(spots: Sequence[Spot], d: Drive, normals: np.ndarray) -> bool:
    """Is there a sensor at the input that measures along the force?"""
    a = drive_axis(d, normals[d.node])
    return any(s.node == d.node and np.linalg.norm(axes(s.direction, normals[s.node]) @ a) > 0.99 for s in spots)
