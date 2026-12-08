"""Production configs (plan §4 Stages 3-5) for the chosen point(s), multi-model (mc/multi.py).
  prod576   : the (B,T) map for B || c* (fixed internal-field PT ladders 0.2-60 K, 23 fields) + zero field, T->0 grids
              (c*, a), 2 K M(B) along c*, a, b, finite-T M(B) grids, and the J2 = +-0.05 J sensitivity points.
  branch576 : up/down field branches at 0.4 K along c* and a (hysteresis; equilibrium edges from T->0 energetics).
  fss       : 1296-spin re-check of the shortlisted points (chi, C, T->0) + zero-field ladders 0.3-8 K at 1296 and
              1.4-2.6 K at 2304 (Binder crossings, T_N3 finite size).
Usage: python mc/prod_make.py <jp> <theta> [<jp2> <theta2> ...]"""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage2_make import cfg as s2cfg, HOT

HOTL = [2.2, 2.5, 2.9, 3.4, 4.0, 4.8, 5.8, 7.0, 8.5, 10.3, 12.5, 15.2, 18.5, 22.5, 27.4, 33.3, 40.5, 49.3, 60.0]
FIELDS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.5, 5.0, 5.5, 6.0,
          7.0, 8.0, 9.0]
J2SHELL = [{"rmin": 6.3, "rmax": 6.9, "in_plane": True, "ratio": 0.0}]


def tag(jp, th):
    return f"jp{jp:+.2f}_th{th:.1f}".replace('+', 'p').replace('-', 'm')


def base(tagname, cells, seed, anneal=400, equil=800, measure=2000):
    return {"tag": tagname, "seed": seed, "lattice": {"kind": "real", "cells": list(cells)},
            "model": {"theta_exch": -4.9, "jp_over_j": -0.15, "dipolar": True, "scaling": "SC", "ewald": "accurate",
                      "shells": J2SHELL},
            "sampler": {"block": 96, "n_or": 2, "onsite": "mh", "graph": True},
            "schedule": {"anneal": anneal, "T_hot": 8.0, "equil": equil, "measure": measure, "meas_every": 2,
                         "pt_every": 5, "block_meas": 100, "checkpoint_every": 500}, "replicas": []}


def add(c, point, model, groups):
    for g in groups:
        g = dict(g); g['point'] = point; g['model'] = model; c['replicas'].append(g)


def prod576(points, seed=4242):
    c = base('prod576', (4, 4, 3), seed, measure=3000)
    jp, th = points[0]
    m0 = {"theta_exch": th, "jp_over_j": jp, "shell_ratios": [0.0]}
    G = [{"kind": "tladder", "B": 0.0, "axis": "c", "T": {"dlnT": [0.2, 2.0, 0.03], "list": HOTL}, "pt": True, "copies": 2},
         {"kind": "tladder", "B": 0.0, "axis": "c", "T": {"geom": [1.8, 45.0, 24]}, "pt": True, "copies": 4}]
    for B in FIELDS:
        G.append({"kind": "tladder", "B": B, "axis": "c", "T": {"dlnT": [0.2, 2.0, 0.04], "list": HOTL}, "pt": True})
    G += [{"kind": "grid", "axis": "c", "T": [0.05], "b": {"lin": [0.02, 1.1, 55]}, "copies": 2},
          {"kind": "grid", "axis": "a", "T": [0.05], "b": {"lin": [0.02, 1.1, 28]}},
          {"kind": "grid", "axis": "c", "T": [2.0], "b": {"lin": [0.02, 1.7, 43]}, "copies": 2},
          {"kind": "grid", "axis": "a", "T": [2.0], "b": {"lin": [0.02, 1.7, 43]}, "copies": 2},
          {"kind": "grid", "axis": "b", "T": [2.0], "b": {"lin": [0.02, 1.7, 43]}},
          {"kind": "grid", "axis": "c", "T": [0.2, 0.4, 0.8, 1.2, 1.6], "b": {"lin": [0.02, 1.25, 63]}},
          {"kind": "grid", "axis": "a", "T": [0.4, 1.2], "b": {"lin": [0.02, 1.25, 32]}}]
    add(c, 'main_' + tag(jp, th), m0, G)
    sens = [{"kind": "tladder", "B": 0.0, "axis": "c", "T": {"geom": [1.8, 45.0, 24]}, "pt": True, "copies": 4},
            {"kind": "tladder", "B": 0.0, "axis": "c", "T": {"dlnT": [0.3, 3.0, 0.025], "list": HOT}, "pt": True, "copies": 2},
            {"kind": "grid", "axis": "c", "T": [0.05], "b": {"lin": [0.02, 1.1, 55]}, "copies": 2},
            {"kind": "grid", "axis": "c", "T": [2.0], "b": {"lin": [0.02, 1.7, 43]}},
            {"kind": "grid", "axis": "a", "T": [2.0], "b": {"lin": [0.02, 1.7, 43]}}]
    for r in (+0.05, -0.05):
        add(c, f"j2{r:+.2f}_".replace('+', 'p').replace('-', 'm') + tag(jp, th),
            {"theta_exch": th, "jp_over_j": jp, "shell_ratios": [r]}, sens)
    for jp2, th2 in points[1:]:
        add(c, 'alt_' + tag(jp2, th2), {"theta_exch": th2, "jp_over_j": jp2, "shell_ratios": [0.0]}, sens)
    return c


def branch576(points, seed=777):
    c = base('branch576', (4, 4, 3), seed, measure=2000)
    jp, th = points[0]
    G = []
    for d in ('up', 'down'):
        G.append({"kind": "branch", "direction": d, "T": 0.4, "axis": "c", "b": {"lin": [0.02, 1.0, 50]},
                  "stage_sweeps": 160, "copies": 4})
        G.append({"kind": "branch", "direction": d, "T": 0.4, "axis": "a", "b": {"lin": [0.02, 1.0, 50]},
                  "stage_sweeps": 160, "copies": 2})
        G.append({"kind": "branch", "direction": d, "T": 0.15, "axis": "c", "b": {"lin": [0.02, 1.0, 50]},
                  "stage_sweeps": 160, "copies": 2})
    add(c, 'main_' + tag(jp, th), {"theta_exch": th, "jp_over_j": jp, "shell_ratios": [0.0]}, G)
    return c


def fss(points, seed=9090):
    c = base('fss1296', (6, 6, 3), seed, measure=2400)
    jp, th = points[0]
    G = [{"kind": "tladder", "B": 0.0, "axis": "c", "T": {"dlnT": [0.3, 3.0, 0.025], "list": [3.4, 4.0, 4.8, 5.8, 7.0, 8.5]},
          "pt": True, "copies": 2},
         {"kind": "tladder", "B": 0.0, "axis": "c", "T": {"geom": [1.8, 45.0, 24]}, "pt": True, "copies": 2},
         {"kind": "grid", "axis": "c", "T": [0.05], "b": {"lin": [0.02, 1.1, 55]}}]
    add(c, 'main_' + tag(jp, th), {"theta_exch": th, "jp_over_j": jp, "shell_ratios": [0.0]}, G)
    for jp2, th2 in points[1:]:
        add(c, 'alt_' + tag(jp2, th2), {"theta_exch": th2, "jp_over_j": jp2, "shell_ratios": [0.0]},
            [{"kind": "tladder", "B": 0.0, "axis": "c", "T": {"dlnT": [0.9, 3.0, 0.025], "list": HOT}, "pt": True, "copies": 2},
             {"kind": "tladder", "B": 0.0, "axis": "c", "T": {"geom": [1.8, 45.0, 24]}, "pt": True, "copies": 2},
             {"kind": "grid", "axis": "c", "T": [0.05], "b": {"lin": [0.02, 1.1, 55]}}])
    c2 = base('fss2304', (8, 8, 3), seed + 1, measure=2400)
    add(c2, 'main_' + tag(jp, th), {"theta_exch": th, "jp_over_j": jp, "shell_ratios": [0.0]},
        [{"kind": "tladder", "B": 0.0, "axis": "c", "T": {"dlnT": [1.3, 2.6, 0.015], "list": [2.9, 3.4, 4.0, 4.8, 5.8, 7.0]},
          "pt": True, "copies": 2}])
    return c, c2


if __name__ == '__main__':
    a = [float(x) for x in sys.argv[1:]]
    pts = list(zip(a[0::2], a[1::2]))
    os.makedirs('mc/configs/prod', exist_ok=True)
    for c in (prod576(pts), branch576(pts), *fss(pts)):
        json.dump(c, open(f"mc/configs/prod/{c['tag']}.json", 'w'), indent=1)
        n = 0
        print(c['tag'], len(c['replicas']), 'groups')
