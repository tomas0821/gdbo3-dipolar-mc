"""Stage-3 single-ion sensitivity (plan R3, C29): per-site superposition-model (SPM) zero-field-splitting tensors for
the 12 Gd basis sites of the engine lattice, for two parameter sets:
  'oxide'  : Newman-Urban zircon central set, b2(2.40 A) = -0.10 cm^-1, t2 = 1.5 (usual oxide sign);
  'borate' : KBaGd(BO3)2-calibrated, b2(2.2844 A) = +0.0618 cm^-1, t2 = 1.5 (opposite sign).
D_site = sum_O b2(R) (n n^T - 1/3) (K, quantum S.D.S).  Classical units for spin length S_C: D_cl = 15 D, which
reproduces the quantum high-temperature Curie-Weiss shift Theta_z - Theta_x = -(2S-1)(2S+3)D/10 = -6D for S = 7/2
(classical unit vector: -(2/5) D_cl).  Writes mc/configs/prod/si_{oxide,borate}.json (single-model engine runs).
Usage: python mc/si_make.py <jp> <theta>"""
import json, os, sys, io, contextlib
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + '/mc'); sys.path.insert(0, ROOT + '/pilot/spm_zfs')
import engine as E
with contextlib.redirect_stdout(io.StringIO()):
    import geom as G
CM2K = 1.438777


def site_tensors(b2fun, rmax=2.7):
    lat = E.make_lattice({'kind': 'real', 'cells': [1, 1, 3]})
    Ainv = np.linalg.inv(G.A)
    out = []
    for b in range(lat.nbasis):
        p = Ainv @ lat.basis[b]
        D = np.zeros((3, 3))
        nb = 0
        for r, k, d in G.neigh(p, 'O', rmax):
            v = d / r
            D += b2fun(r) * CM2K * (np.outer(v, v) - np.eye(3) / 3); nb += 1
        assert nb == 8, (b, nb)
        out.append(D)
    return np.array(out), lat


SETS = {'oxide': lambda r: -0.10 * (2.40 / r) ** 1.5, 'borate': lambda r: 0.0618 * (2.2844 / r) ** 1.5}

if __name__ == '__main__':
    jp, th = float(sys.argv[1]), float(sys.argv[2])
    os.makedirs(ROOT + '/mc/configs/prod', exist_ok=True)
    info = {}
    for name, f in SETS.items():
        D, lat = site_tensors(f)
        bulk = D.mean(0)
        dth_a = -6 * (bulk[2, 2] - bulk[0, 0]); dth_b = -6 * (bulk[2, 2] - bulk[1, 1])
        ev = [np.linalg.eigvalsh(x) for x in D]
        info[name] = dict(bulk_diag=np.diag(bulk).tolist(), dTheta_cstar_minus_a=float(dth_a), dTheta_cstar_minus_b=float(dth_b),
                          max_abs_eig=float(np.abs(ev).max()))
        print(name, 'bulk diag (K)', np.round(np.diag(bulk), 4), 'dTheta c*-a', round(dth_a, 3), 'c*-b', round(dth_b, 3),
              'max |eig| per site', round(float(np.abs(ev).max()), 3))
        cfg = {"tag": f"si_{name}", "seed": 5150 + len(name), "lattice": {"kind": "real", "cells": [4, 4, 3]},
               "model": {"theta_exch": th, "jp_over_j": jp, "dipolar": True, "scaling": "SC", "ewald": "accurate",
                         "single_ion": (15.0 * D).reshape(-1).tolist()},
               "sampler": {"block": 96, "n_or": 2, "onsite": "mh", "graph": True},
               "schedule": {"anneal": 400, "T_hot": 8.0, "equil": 800, "measure": 2000, "meas_every": 2, "pt_every": 5,
                            "block_meas": 100, "checkpoint_every": 500},
               "replicas": [{"kind": "tladder", "B": 0.0, "axis": "c", "T": {"geom": [1.8, 45.0, 24]}, "pt": True, "copies": 4},
                            {"kind": "tladder", "B": 0.0, "axis": "c", "T": {"dlnT": [0.9, 3.0, 0.025],
                             "list": [3.4, 4.0, 4.8, 5.8, 7.0, 8.5, 10.3]}, "pt": True, "copies": 2},
                            {"kind": "grid", "axis": "c", "T": [0.05], "b": {"lin": [0.04, 0.9, 44]}, "copies": 2},
                            {"kind": "grid", "axis": "a", "T": [0.05], "b": {"lin": [0.05, 0.9, 18]}}]}
        json.dump(cfg, open(ROOT + f'/mc/configs/prod/si_{name}.json', 'w'), indent=1)
    json.dump(info, open(ROOT + '/mc/configs/prod/si_info.json', 'w'), indent=1)
