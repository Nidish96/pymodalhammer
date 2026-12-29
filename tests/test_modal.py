# pymodalhammer — impact-hammer modal testing with NI-DAQmx
# Copyright (C) 2026  The pymodalhammer authors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed in the hope that it will be
# useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU General Public License (LICENSE) for more details.

"""Modal fitting of a simulated roving-hammer test, saving and reopening the modes, SEREP and sensor
placement on a small beam model. Run from the project folder:  python tests/test_modal.py"""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pymodalhammer import fe, modal, placement                                      # noqa: E402
from pymodalhammer.config import default_config                                     # noqa: E402
from pymodalhammer.export import point_folder, save_point                           # noqa: E402
from pymodalhammer.processing import PointSession                                   # noqa: E402
from pymodalhammer.results import find_runs, scan_run                               # noqa: E402
from test_core import run_sim                                                       # noqa: E402

POINTS = (1, 2, 3, 4, 5, 6)


def shape(r, node):
    """The simulator's mode shapes (backends.SimBackend.set_point), modal mass 2 kg."""
    return np.sin((r + 1) * np.pi * ((int(node) % 10) + 0.5) / 10.5)


def roving_test(folder: str):
    """Save one point per hammer node, as in a roving-hammer test. Returns the simulator's modes."""
    be = None
    for k, node in enumerate(POINTS):
        cfg = default_config()
        cfg.save.folder = folder
        cfg.save.point_node = node
        hits, pulses, logs, summ, be = run_sim(cfg, 14, seed=20 + k)
        s = PointSession(cfg.labelled_channels(), cfg.reference_index(), cfg.acq, summ.fs)
        for h in hits:
            s.add(h)
        assert s.n_included() >= 3, logs
        save_point(point_folder(cfg), cfg, s, pulses, summ.fs)
    return be.fn, be.zeta


def fit(data, band=(60.0, 900.0)):
    deriv = data.derivatives()
    H = data.H["H1"]
    poles = modal.stabilization(data.freqs, H, deriv, band, 24, 2, "plscf", 0.01, 0.05)
    return poles, H, deriv


def pick(poles, f0):
    """The stable pole of the highest order next to f0."""
    ok = np.flatnonzero(poles.status == modal.STABLE)
    i = ok[np.argmin(np.abs(poles.f[ok] - f0) - 1e-6 * poles.order[ok])]
    return i


def test_roving_hammer_modal_fit():
    with tempfile.TemporaryDirectory() as d:
        fn, zeta = roving_test(d)
        runs = [scan_run(r) for r in find_runs(d)]
        assert len(runs) == len(POINTS)
        data = modal.load_runs(runs)
        n_resp, n_ref, nf = data.H["H1"].shape
        assert (n_resp, n_ref) == (3, len(POINTS)), data.H["H1"].shape
        assert sorted(r["node"] for r in data.references) == list(POINTS)
        assert data.band is not None and data.band[1] > 500
        poles, H, deriv = fit(data)
        fs = runs[0].fs
        fd = fs / np.pi * np.arctan(np.pi * fn / fs)          # the simulator's bilinear transform warps frequencies
        idx = [pick(poles, f0) for f0 in fd]
        f, z = poles.f[idx], poles.zeta[idx]
        np.testing.assert_allclose(f, fd, rtol=0.005)
        # the exponential window adds damping 1/(2π f τ)
        tau = runs[0].meta["exp_tau_s"]
        np.testing.assert_allclose(z, zeta + 1 / (2 * np.pi * fd * tau), rtol=0.15)
        res = modal.fit_modes(data.freqs, H, deriv, f, z, poles.L[idx], [(60.0, 900.0)] * 3,
                              data.responses, data.references, real_modes=True)
        assert res.total > 0.9, res.total
        # roving hammer: the shapes are at the hammer positions; Acc_1 sits at node 1 = a drive point
        # (plus the responses at other nodes: Acc_3 at node 9)
        at = [k for k, p in enumerate(res.points) if p.get("excitation")]
        nodes = [int(res.points[k]["node"]) for k in at]
        assert sorted(nodes) == list(POINTS), res.points
        assert [p["name"] for p in res.points if not p.get("excitation")] == ["Acc_3"], res.points
        for r in range(3):
            theory = np.array([shape(r, n) for n in nodes])
            got = np.real(res.shapes[at, r])
            assert fe.mac(theory[:, None], got[:, None])[0, 0] > 0.98, (r, theory, got)
        assert res.scaled.all(), res.note
        assert "opposite signs" not in res.note, res.note       # the simulator's signs follow the labels
        for r in range(3):                                     # mass-normalised: shape / sqrt(2 kg)
            theory = np.array([shape(r, n) for n in nodes]) / np.sqrt(2.0)
            got = np.real(res.shapes[at, r])
            got *= np.sign(got @ theory)
            np.testing.assert_allclose(got, theory, atol=0.08 * np.max(np.abs(theory)))
        # save, reopen and restore the picks
        picks = [{"f": float(poles.f[i]), "zeta": float(poles.zeta[i]), "f_pole": float(poles.f[i]), "L": poles.L[i],
                  "order": int(poles.order[i]), "method": "PolyMAX (polyreference LSCF)", "band": (60.0, 900.0)}
                 for i in idx]
        files = modal.save_model(os.path.join(d, "modes"), data, list(range(n_resp)), "H1", res, picks,
                                 {"real_modes": True, "band_Hz": [60.0, 900.0]}, path_of_data=d)
        assert {os.path.basename(p) for p in files} == {"modes.json", "modes.csv", "modes.uff"}
        m = modal.load_model(files[0])
        assert m["format"] == modal.MODEL_FORMAT and len(m["modes"]) == 3
        assert os.path.abspath(modal.find_data(files[0], m)) == os.path.abspath(d)
        again = modal.load_runs([scan_run(r) for r in find_runs(d)])
        used = modal.restore(m, again)
        assert used == list(range(n_resp))
        sp = modal.saved_picks(m, again.H["H1"], again.derivatives(), again.freqs, again.references)
        np.testing.assert_allclose([q["f"] for q in sp], f, rtol=1e-9)


def test_single_point_and_uff_reload():
    with tempfile.TemporaryDirectory() as d:
        cfg = default_config()
        cfg.save.folder = d
        cfg.save.uff_h2 = True
        hits, pulses, logs, summ, be = run_sim(cfg, 16, seed=5)
        s = PointSession(cfg.labelled_channels(), cfg.reference_index(), cfg.acq, summ.fs)
        for h in hits:
            s.add(h)
        folder = point_folder(cfg)
        save_point(folder, cfg, s, pulses, summ.fs)
        run = scan_run(folder)
        a = modal.load_run(run)
        assert a.H["H1"].shape[:2] == (3, 1) and a.source == "recomputed from TDMS"
        # without the hits, the UFF files are used
        os.remove(run.files["hits"])
        b = modal.load_run(scan_run(folder))
        assert b.source == "stored UFF files" and b.H["H1"].shape[:2] == (3, 1)
        m = (a.freqs > 50) & (a.freqs < 900)
        mb = (b.freqs > 50) & (b.freqs < 900)
        np.testing.assert_allclose(np.abs(b.H["H1"][..., mb]), np.abs(a.H["H1"][..., m]), rtol=1e-4)
        # relabelled FRFs written as UFF and read back
        p = os.path.join(d, "relabelled.uff")
        modal.save_frfs(p, a, "H1")
        c = modal.load_uff(p)
        assert [r["name"] for r in c.responses] == [r["name"] for r in a.responses]
        np.testing.assert_allclose(np.abs(c.H["FRF"]), np.abs(a.H["H1"]), rtol=1e-4)


def test_time_only_points_are_not_fitted():
    with tempfile.TemporaryDirectory() as d:
        cfg = default_config()
        for c in cfg.channels[1:]:
            c.enabled = False
        cfg.save.folder = d
        hits, pulses, logs, summ, be = run_sim(cfg, 10)
        s = PointSession(cfg.labelled_channels(), cfg.reference_index(), cfg.acq, summ.fs)
        for h in hits:
            s.add(h)
        folder = point_folder(cfg)
        save_point(folder, cfg, s, pulses, summ.fs)
        try:
            modal.load_run(scan_run(folder))
        except ValueError as e:
            assert "time data only" in str(e)
        else:
            raise AssertionError("time-only point loaded as FRFs")


def beam_model(n=21):
    """A straight beam along x, nodes 1…n, with bending shapes in z (same shapes as the simulator)."""
    x = np.linspace(0, 10, n)
    pts = np.c_[x, np.zeros(n), np.zeros(n)]
    lines = np.c_[np.arange(n - 1), np.arange(1, n)]
    freqs = np.array([0.0, 120.0, 350.0, 700.0, 1200.0])
    phi = np.zeros((5, n, 3))
    phi[0, :, 2] = 1.0                                         # rigid body
    for r in range(4):
        phi[r + 1, :, 2] = np.sin((r + 1) * np.pi * (x + 0.5) / 10.5)
    m = fe.FEModel("", "beam", pts, np.arange(1, n + 1), fe.Surface(np.zeros((0, 3), int), np.zeros((0, 2), int)),
                   lines, np.ones(n, bool), False, {}, freqs=freqs, phi=phi)
    return m, x


def test_serep_expansion():
    m, x = beam_model()
    test_nodes = [3, 9, 15, 19]                                # FE positions of 4 sensors
    sensors = [fe.Sensor(node=k + 1, fe=int(m.ids[i]), frame=fe.GLOBAL) for k, i in enumerate(test_nodes)]
    axes = [np.eye(3)] * len(sensors)
    true = np.array([[np.sin((r + 1) * np.pi * (x[i] + 0.5) / 10.5) for r in range(2)] for i in test_nodes])
    points = [{"name": f"A{k + 1}", "node": k + 1, "direction": "+Z", "units": "m", "sensor_type": "Accelerometer (IEPE)"}
              for k in range(len(sensors))]
    t = fe.test_dofs(points, true * (1 + 0.01j), [120.0, 350.0], [0.01, 0.01], sensors, axes)
    assert len(t.sensor) == 4 and not t.missing
    exp = fe.serep(m.phi, [1, 2], np.array(test_nodes), t)
    assert np.all(exp.match > 0.999), exp.match
    full = np.real(exp.shape(m.phi, 1))[:, 2]
    assert fe.mac(full[:, None], m.phi[2, :, 2][:, None])[0, 0] > 0.999
    mac = exp.mac(fe.gram(m.phi))
    assert np.argmax(mac[0]) == 1 and np.argmax(mac[1]) == 2


def test_sensor_placement():
    m, x = beam_model()
    normals = np.zeros_like(m.points)
    plan = placement.estimate(m.points, normals, m.phi[1:4], m.freqs[1:4], np.arange(len(m.points)), 4,
                              direction=placement.GZ, method="efi")
    assert len(plan.spots) == 4
    P = np.array([[m.phi[1 + r, s.node, 2] for r in range(3)] for s in plan.spots])
    assert np.max(np.abs(placement.automac(P) - np.eye(3))) < 0.5
    plan2 = placement.estimate(m.points, normals, m.phi[1:4], m.freqs[1:4], np.arange(len(m.points)), 3,
                               direction=placement.GZ, method="minmac")
    assert len(plan2.spots) == 3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
