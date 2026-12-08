"""Rewrite the bodies of SI Tables S8-S10 (every digitised entropy field, -dS field and ADR trace) from numbers.json.
Usage: python si_tables.py   (edits ../supplementary.tex in place between \\midrule and \\bottomrule of each table)."""
import json, os, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = json.load(open(ROOT + '/numbers.json'))['compare_all']


def m(x):
    return f'${x:+.2f}$'.replace('+', '+').replace('$-', '$-')


def rng(v):
    return f'{m(v[0])} to {m(v[1])}'


def pct(v):
    return f'(${100*v[0]:+.0f}$ to ${100*v[1]:+.0f}$\\%)'


rows = {}
r = []
for b, x in sorted(d['S_minus_lin'].items(), key=lambda t: float(t[0])):
    lo = rng(x['lo']) if float(b) >= 5 else '--'
    r.append(f"{b} & {x['T_range'][0]:.2f}--{x['T_range'][1]:.2f} & {rng(x['cl'])} & {rng(x['q'])} & {lo} \\\\")
rows['tab:allS'] = r
r = []
for b, x in sorted(d['mdS_minus_lin'].items(), key=lambda t: float(t[0])):
    cells = []
    for key in ('q_0.9-2K', 'q_2-4K', 'cl_2-4K'):
        a = x[key]
        big = abs(a['rel'][0]) < 2 and abs(a['rel'][1]) < 2 and float(b) >= 3 and not (key == 'q_0.9-2K' and float(b) == 3)
        cells.append(rng(a['abs']) + (' ' + pct(a['rel']) if big else ''))
    r.append(f"{b} & " + ' & '.join(cells) + ' \\\\')
rows['tab:alldS'] = r
r = []
f = lambda v: '--' if v is None else f'{100*v:.0f}'
r2 = lambda v: '--' if v is None else f'{v:.2f}'
for t in d['isentropes_all']:
    q, c = t['q'], t['cl']
    r.append(f"{t['trace'][-3:]} & {t['Ti']:.2f} & {f(q['rms_modelwin'])} & {f(c.get('rms_qleg'))} & {f(q['rms_datawin'])} & "
             f"{f(c['rms_datawin'])} & {r2(q['ratio_1p8T'])}/{r2(c['ratio_1p8T'])} & {c['ratio_0p5T']:.2f} & {c['ratio_3p5T']:.2f} \\\\")
rows['tab:alliso'] = r
p = ROOT + '/supplementary.tex'
if not os.path.exists(p):                         # data archive: no LaTeX source, print the table bodies instead
    for lab, rr in rows.items():
        print('%', lab); print('\n'.join(rr))
    raise SystemExit
s = open(p).read()
for lab, rr in rows.items():
    i = s.index('\\label{' + lab + '}'); j = s.index('\\midrule', i) + len('\\midrule\n'); k = s.index('\\bottomrule', j)
    s = s[:j] + '\n'.join(rr) + '\n' + s[k:]
open(p, 'w').write(s)
print('\n'.join(rows['tab:allS'])); print('\n'.join(rows['tab:alldS'])); print('\n'.join(rows['tab:alliso'][:8]))
