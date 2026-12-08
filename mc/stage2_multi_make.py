"""Stage-2 fit grid as ONE multi-model process (mc/multi.py): the 24 points of mc/stage2_make.py, identical replica
groups and schedule, plus the prediction groups (B || a T->0 grid; 2 K M(B) along c*, a, b) for every point."""
import json, itertools, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage2_make import JP, TH, cfg as single_cfg

def make(cells=(4, 4, 3), tag='stage2_multi', points=None, measure=2000, predictions=True, seed=2026):
    points = points or list(itertools.product(JP, TH))
    groups = []
    for jp, th in points:
        c = single_cfg(jp, th, 0, cells=cells, measure=measure, predictions=predictions)
        for g in c['replicas']:
            g = dict(g); g['point'] = c['tag']; g['model'] = {'theta_exch': th, 'jp_over_j': jp}
            groups.append(g)
    base = single_cfg(-0.15, -4.9, seed, cells=cells, measure=measure)
    return dict(tag=tag, _doc='Stage-2 fit grid, all points in one multi-model process (mc/multi.py); per-point groups '
                'carry point/model keys; split into runs/<tag>/pts/<point>/ after the run.', seed=seed,
                lattice=base['lattice'], model=base['model'], sampler=base['sampler'], schedule=base['schedule'],
                replicas=groups)

if __name__ == '__main__':
    c = make()
    json.dump(c, open('mc/configs/stage2_multi.json', 'w'), indent=1)
    print(len(c['replicas']), 'groups')
