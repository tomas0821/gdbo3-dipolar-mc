"""Stage-2 fit grid (plan §4): J'/J x Theta_exch at 576 spins (4x4x3), one config per point.
Each point carries what the pre-registered scoring needs (zero-field chi along a, b, c* 1.8-45 K; the zero-field
C(T) ladder around T_N3) plus the T -> 0 plateau edges for B || c* (a G1 prediction, not scored).  The B || a T -> 0 grid
and the 2 K M(B) grids (predictions) are added only for shortlisted points (predictions=True); cut from the grid on
2026-12-07 after the first timing (0.31 s/sweep with 3 streams).  Run: python mc/stage2_make.py  -> mc/configs/stage2/*.json + runs/stage2/queue.sh"""
import json, os, itertools
JP = [-0.4, -0.3, -0.2, -0.15, -0.1, -0.05, 0.0, 0.05]
TH = [-4.7, -4.9, -5.1]
HOT = [3.4, 4.0, 4.8, 5.8, 7.0, 8.5, 10.3]


def cfg(jp, th, seed, cells=(4, 4, 3), tag=None, measure=2000, predictions=False):
    tag = tag or f"s2_jp{jp:+.2f}_th{th:.1f}".replace('+', 'p').replace('-', 'm')
    return {
        "tag": tag,
        "_doc": "Stage-2 fit-grid point (plan §4). Score uses chi_perp(T) 2-40 K (with N, free scale) and T_N3 only; "
                "T->0 edges and 2 K M(B) are predictions.",
        "seed": seed,
        "lattice": {"kind": "real", "cells": list(cells)},
        "model": {"theta_exch": th, "jp_over_j": jp, "dipolar": True, "scaling": "SC", "ewald": "accurate"},
        "sampler": {"block": 96, "n_or": 2, "onsite": "mh", "graph": True},
        "schedule": {"anneal": 400, "T_hot": 8.0, "equil": 800, "measure": measure, "meas_every": 2, "pt_every": 5,
                     "block_meas": 100, "checkpoint_every": 500},
        "replicas": [
            {"kind": "tladder", "B": 0.0, "axis": "c", "T": {"geom": [1.8, 45.0, 24]}, "pt": True, "copies": 4},
            {"kind": "tladder", "B": 0.0, "axis": "c", "T": {"dlnT": [0.9, 3.0, 0.025], "list": HOT}, "pt": True, "copies": 2},
            {"kind": "grid", "axis": "c", "T": [0.05], "b": {"lin": [0.04, 0.9, 44]}, "copies": 2},
        ] + ([
            {"kind": "grid", "axis": "a", "T": [0.05], "b": {"lin": [0.05, 0.9, 18]}},
            {"kind": "grid", "axis": "c", "T": [2.0], "b": {"lin": [0.02, 1.7, 30]}},
            {"kind": "grid", "axis": "a", "T": [2.0], "b": {"lin": [0.02, 1.7, 30]}},
            {"kind": "grid", "axis": "b", "T": [2.0], "b": {"lin": [0.02, 1.7, 30]}},
        ] if predictions else []),
    }


if __name__ == '__main__':
    root = os.path.dirname(os.path.abspath(__file__))
    outd = os.path.join(root, 'configs', 'stage2'); os.makedirs(outd, exist_ok=True)
    os.makedirs(os.path.join(root, '..', 'runs', 'stage2'), exist_ok=True)
    pts = list(itertools.product(JP, TH))
    # order: pilot-near points first so an early look is informative
    pts.sort(key=lambda p: (abs(p[0] + 0.15) + abs(p[1] + 4.9)))
    names = []
    for i, (jp, th) in enumerate(pts):
        c = cfg(jp, th, 1000 + i)
        p = os.path.join(outd, c['tag'] + '.json'); json.dump(c, open(p, 'w'), indent=1); names.append(c['tag'])
    streams = [names[i::3] for i in range(3)]
    with open(os.path.join(root, '..', 'runs', 'stage2', 'queue.sh'), 'w') as f:
        f.write('#!/bin/bash\n# Stage-2 fit grid, 3 concurrent GPU streams\ncd /home/tomas/research-current/gdbo3-dipolar-heisenberg-mc-magnetocaloric\nPY=~/.venvs/umlip/bin/python\n')
        for s in streams:
            f.write('( ' + '\n  '.join(f'$PY -u mc/engine.py run mc/configs/stage2/{n}.json --out runs/stage2/{n} > /dev/null 2>runs/stage2/err_{n}.txt' for n in s) + ' ) &\n')
        f.write('wait\necho ALL_DONE\n')
    print(len(names), 'configs;', names[:4])
