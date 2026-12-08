"""Multi-model runs: many (Theta_exch, J'/J, J2) parameter points as replicas of ONE GPU process.

Why: the sampler is latency-bound (one small kernel group per site, ~40k kernels per sweep), so a sweep costs nearly
the same for 300 or 7000 replicas, while separate processes time-slice the GPU (3 streams ran at ~1/4 of one stream).
The coupling matrix is linear in the exchange constants,
    W_r = W_dip + J_r M_J + J'_r M_J' + sum_s (J_r rho_{r,s}) M_s ,
with W_dip the Ewald dipolar matrix (incl. its on-site self-image blocks) and M_* the exchange adjacency matrices
(x S_C^2, x identity in spin space), so per-replica coefficients C_r = (1, J_r, J'_r, J_r rho_r,s ...) reproduce the
single-model sampler exactly (same heat bath, over-relaxation and on-site Metropolis; H and the energy carry the
per-replica couplings).

Config: as engine.py, plus in each replica group an optional "model": {"theta_exch": ..., "jp_over_j": ...,
"shell_ratios": [...]} overriding the base model's exchange (lattice, Ewald, scaling and shell geometry stay common).
A group's 'b' fields are in units of its own classical saturation field.
Run:   python mc/multi.py run cfg.json [--out runs/<tag>]
Split: python mc/multi.py split runs/<tag> --by point     -> runs/<tag>/pts/<point-tag>/ (engine-compatible result dirs,
       groups renumbered in config order, final spins in n_final.npy) so analysis.load / stage2_score / lswt work as is.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E


def exchange_parts(model):
    """Recompute the exchange adjacency matrices of an engine Model (N x N, already x S_C^2 factor fc)."""
    lat, spec = model.lat, model.spec
    T = lat.translation_table()
    cJ = E.shell_rows(lat, 0.1, spec.get('rJ', 3.95))
    rjp = spec.get('rJp', (4.3, 4.6))
    cJp = E.shell_rows(lat, rjp[0], rjp[1])
    mats = [model.fc * E.expand_rows(lat, cJ, T), model.fc * E.expand_rows(lat, cJp, T)]
    zs = [float(cJ.sum(1)[0]), float(cJp.sum(1)[0])]
    for sh in spec.get('shells', []):
        c = E.shell_rows(lat, sh['rmin'], sh['rmax'], sh.get('in_plane'))
        mats.append(model.fc * E.expand_rows(lat, c, T)); zs.append(float(c.sum(1)[0]))
    return mats, zs


def couplings(theta_exch, r, ratios, zs, fc):
    denom = zs[0] + zs[1] * r + sum(z * q for z, q in zip(zs[2:], ratios))
    J = -3 * theta_exch / (fc * denom)
    return J, r * J


class MultiSweeper(E.Sweeper):
    def __init__(self, Wdip, mats_ex, coef, Rn, block=96, onsite='mh', device='cuda'):
        # base init with the dipolar matrix (gives A = on-site blocks of W_dip, buffers, blocks)
        super().__init__(Wdip, Rn, block, onsite, device)
        N = self.N
        I3 = np.eye(3)
        self.M = [self.Wt] + [torch.tensor(np.kron(m, I3), dtype=torch.float32, device=device) for m in mats_ex]
        self.nm = len(self.M)
        self.C = torch.tensor(coef, dtype=torch.float32, device=device)          # (Rn, nm), C[:, 0] = dipolar factor
        assert self.C.shape == (Rn, self.nm)
        # per-site column stacks for the in-block correction: Wk[i] = [M_m[3s0:3s1, 3i:3i+3] for m] -> (3bb, 3 nm)
        self.Wk = {}
        for s0, s1 in self.blocks:
            for k in range(s1 - s0):
                i = s0 + k
                self.Wk[i] = torch.cat([Mm[3 * s0:3 * s1, 3 * i:3 * i + 3] for Mm in self.M], 1).contiguous()
        self.C3 = self.C.view(Rn, self.nm, 1)

    def refresh(self):
        self.n /= self.n.norm(dim=-1, keepdim=True)
        nv = self.n.view(self.Rn, -1)
        Hv = self.H.view(self.Rn, -1)
        Hv.zero_()
        for m, Mm in enumerate(self.M):
            Hv.addmm_(self.C[:, m:m + 1] * nv, Mm, alpha=-1)
        self.H += self.h.view(self.Rn, 1, 3)

    def _block(self, s0, s1, mode):
        bb = s1 - s0
        Rn = self.Rn
        D = self.Dbuf[:, :3 * bb]
        D.zero_()
        U = torch.rand(bb, Rn, 2, device=self.dev)
        G = torch.randn(bb, Rn, 3, device=self.dev) if mode == self.HB else None
        c0 = self.C[:, 0:1]
        for k in range(bb):
            i = s0 + k
            ni = self.n[:, i, :]
            X = (D @ self.Wk[i]).view(Rn, self.nm, 3)
            F = self.H[:, i, :] - (self.C3 * X).sum(1)
            if self.onsite != 'none':
                F = F + c0 * (ni @ self.A[i])
            f = F.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            Fh = F / f
            if mode == self.HB:
                bf = (self.beta * f).clamp_min(1e-4)
                c = (1 + torch.log1p(-U[k, :, 0:1] * (1 - torch.exp(-2 * bf))) / bf).clamp(-1, 1)
                t = G[k]
                t = t - (t * Fh).sum(-1, keepdim=True) * Fh
                t = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                new = c * Fh + torch.sqrt((1 - c * c).clamp_min(0)) * t
            else:
                new = 2 * (ni * Fh).sum(-1, keepdim=True) * Fh - ni
            if self.onsite == 'mh':
                Ai = self.A[i]
                dE = 0.5 * c0 * (((new @ Ai) * new).sum(-1, keepdim=True) - ((ni @ Ai) * ni).sum(-1, keepdim=True))
                acc = U[k, :, 1:2] < torch.exp(-self.beta * dE)
                new = torch.where(acc, new, ni)
            D[:, 3 * k:3 * k + 3].copy_(new - ni)
            self.n[:, i, :] = new
        Hv = self.H.view(Rn, -1)
        for m, Mm in enumerate(self.M):
            Hv.addmm_(self.C[:, m:m + 1] * D, Mm[3 * s0:3 * s1, :], alpha=-1)


class MultiRun(E.Run):
    def __init__(self, cfg, outdir, use_graph=True, device='cuda', log=print):
        self.cfg, self.outdir, self.dev, self.log = cfg, outdir, device, log
        os.makedirs(outdir, exist_ok=True)
        self.hash = E.hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
        seed = int(cfg.get('seed', 7))
        torch.manual_seed(seed); np.random.seed(seed)
        t0 = time.time()
        self.lat = E.make_lattice(cfg.get('lattice', {}))
        base = dict(cfg['model'])
        self.model = E.Model(self.lat, base, device)
        mi = self.model.info()
        mats, zs = exchange_parts(self.model)
        fc = self.model.fc
        W = self.model.W.reshape(3 * self.lat.N, 3 * self.lat.N)
        # dipolar (+ single-ion) part: subtract the base model's exchange
        Wex = self.model.J * np.kron(mats[0], np.eye(3)) + self.model.Jp * np.kron(mats[1], np.eye(3))
        base_ratios = [float(s['ratio']) for s in base.get('shells', [])]
        for q, m in zip(base_ratios, mats[2:]):
            Wex += self.model.J * q * np.kron(m, np.eye(3))
        Wdip = W - Wex
        self.log(f"[build] multi-model base: {mi['lattice']} {mi['cells']} N={mi['N']}, ewald={mi['ewald']}, "
                 f"{len(mats)} exchange matrices, sublattices={mi['sublattice']} ({time.time() - t0:.1f} s)")
        # per-group models
        self.group_models = []
        for g in cfg['replicas']:
            gm = dict(theta_exch=base.get('theta_exch'), jp_over_j=base.get('jp_over_j'), shell_ratios=base_ratios)
            gm.update(g.get('model', {}))
            J, Jp = couplings(gm['theta_exch'], gm['jp_over_j'], gm['shell_ratios'], zs, fc)
            Bsat = fc * (9 * J + 4 * max(Jp, 0.0)) / (E.G_FACTOR * E.MU_B * self.model.fz)
            gm.update(J=J, Jp=Jp, Bsat_cl=Bsat)
            self.group_models.append(gm)
        # replicas: build per group with that group's B_sat for 'b' fields
        metas, pairs, branches = [], [], []
        off = 0
        for gi, g in enumerate(cfg['replicas']):
            class _M:  # minimal stand-in for build_replicas (uses Bsat_cl only)
                Bsat_cl = self.group_models[gi]['Bsat_cl']
            m1, p1, b1 = E.build_replicas([g], _M)
            m1['group'][:] = gi
            metas.append(m1)
            pairs += [(a + off, b + off) for a, b in p1]
            for br in b1:
                br['start'] += off
            branches += b1
            off += len(m1['T'])
        self.meta = {k: np.concatenate([m[k] for m in metas]) for k in metas[0]}
        self.branches = branches
        self.Rn = len(self.meta['T'])
        coef = np.zeros((self.Rn, len(mats) + 1))
        coef[:, 0] = 1.0
        for r in range(self.Rn):
            gm = self.group_models[int(self.meta['group'][r])]
            coef[r, 1], coef[r, 2] = gm['J'], gm['Jp']
            for s, q in enumerate(gm['shell_ratios']):
                coef[r, 3 + s] = gm['J'] * q
        self.coef = coef
        # w2 per spin per group model (entropy anchor), and info
        diagmask = np.kron(np.eye(self.lat.N), np.ones((3, 3))).astype(bool)
        for gm in self.group_models:
            Wg = Wdip + gm['J'] * np.kron(mats[0], np.eye(3)) + gm['Jp'] * np.kron(mats[1], np.eye(3))
            for s, q in enumerate(gm['shell_ratios']):
                Wg += gm['J'] * q * np.kron(mats[2 + s], np.eye(3))
            gm['w2_per_spin'] = float((Wg[~diagmask] ** 2).sum() / self.lat.N)
            gm['theta_exch_check'] = float(-(1 / 3) * (fc * (gm['J'] * zs[0] + gm['Jp'] * zs[1] +
                                                              sum(gm['J'] * q * z for q, z in zip(gm['shell_ratios'], zs[2:])))))
        self.log(f"[build] {len(self.group_models)} groups, {self.Rn} replicas; J/J' (mK) per group: " +
                 ', '.join(f"{g['J'] * 1e3:.1f}/{g['Jp'] * 1e3:.1f}" for g in self.group_models[:6]) +
                 (' ...' if len(self.group_models) > 6 else ''))
        sc = cfg.get('sampler', {})
        self.n_or = int(sc.get('n_or', 0))
        self.sw = MultiSweeper(Wdip, mats, coef, self.Rn, int(sc.get('block', 96)), sc.get('onsite', 'mh'), device)
        self.use_graph = use_graph and sc.get('graph', True)
        self._init_rest(cfg, pairs, device)

    def _init_rest(self, cfg, pairs, device):
        sch = cfg['schedule']
        self.nA, self.nE, self.nM = int(sch.get('anneal', 1000)), int(sch.get('equil', 0)), int(sch['measure'])
        for br in self.branches:
            need = (len(br['B']) + 1) * br['stage']
            if self.nM < need:
                self.log(f"[schedule] measure extended {self.nM} -> {need} for a {len(br['B'])}-field branch")
                self.nM = need
        self.T_hot = float(sch.get('T_hot', 8.0))
        self.meas_every = int(sch.get('meas_every', 2))
        self.pt_every = int(sch.get('pt_every', 5))
        self.block_meas = int(sch.get('block_meas', 50))
        self.ckpt_every = int(sch.get('checkpoint_every', 500))
        self.refresh_every = int(sch.get('refresh_every', 200))
        self.pairs = [torch.tensor([p for p in pairs if self.meta['k'][p[0]] % 2 == par], dtype=torch.long,
                                   device=device).view(-1, 2) for par in (0, 1)]
        self.pair_ids = [np.array([q for q, p in enumerate(pairs) if self.meta['k'][p[0]] % 2 == par], dtype=int)
                         for par in (0, 1)]
        self.pt_att = np.zeros(len(pairs)); self.pt_acc = np.zeros(len(pairs))
        self.pair_list = pairs
        self.T_slot = torch.tensor(self.meta['T'], dtype=torch.float32, device=device)
        self.rep_of_slot = torch.arange(self.Rn, device=device)
        self.slot_of_rep = torch.arange(self.Rn, device=device)
        from math import pi
        ang = 2 * pi * torch.tensor(self.model.sub, device=device).float() / 3
        self.cw, self.sw_ = torch.cos(ang), torch.sin(ang)
        lay = torch.tensor(self.lat.layer, device=device)
        L = self.lat.nlayers
        oh = torch.nn.functional.one_hot(lay, L).float()
        oh = oh / oh.sum(0, keepdim=True)
        ang0 = 2 * pi * torch.tensor(self.model.sub_layer, device=device).float() / 3
        self.lcw, self.lsw = torch.cos(ang0)[:, None] * oh, torch.sin(ang0)[:, None] * oh
        self.axis_t = torch.tensor(self.meta['axis'], device=device)
        self.state = dict(phase='anneal', step=0, nmeas=0, elapsed=0.0)
        self.acc = torch.zeros(self.Rn, len(E.OBS), dtype=torch.float64, device=device)
        self.cnt = torch.zeros(self.Rn, dtype=torch.float64, device=device)
        self.blocks_acc, self.blocks_cnt = [], []
        self.ckpt = os.path.join(self.outdir, 'checkpoint.pt')

    def write(self):
        mi = self.model.info()
        gm = self.group_models
        np.savez(os.path.join(self.outdir, 'results.npz'),
                 blocks_acc=np.array(self.blocks_acc), blocks_cnt=np.array(self.blocks_cnt), obs=np.array(E.OBS),
                 T=self.meta['T'], B=self.meta['B'], axis=self.meta['axis'], kind=self.meta['kind'],
                 group=self.meta['group'], copy=self.meta['copy'], k=self.meta['k'],
                 pt_pairs=np.array(self.pair_list).reshape(-1, 2), pt_att=self.pt_att, pt_acc=self.pt_acc,
                 N=self.lat.N, J=self.coef[:, 1], Jp=self.coef[:, 2],
                 Bsat_cl=np.array([gm[int(g)]['Bsat_cl'] for g in self.meta['group']]),
                 w2_per_spin=np.array([gm[int(g)]['w2_per_spin'] for g in self.meta['group']]),
                 scaling=self.model.scaling)
        # final spins per slot (replica in that slot), for T -> 0 analyses
        n = self.sw.n.detach().cpu().numpy()
        np.save(os.path.join(self.outdir, 'n_final.npy'), n[self.rep_of_slot.cpu().numpy()].astype(np.float32))
        with open(os.path.join(self.outdir, 'summary.json'), 'w') as f:
            json.dump(dict(config=self.cfg, model=mi, group_models=gm, hash=self.hash, Rn=self.Rn,
                           sweeps=dict(anneal=self.nA, equil=self.nE, measure=self.nM, n_or=self.n_or),
                           elapsed_min=self.state['elapsed'] / 60, nmeas=self.state['nmeas'], graph=self.use_graph,
                           multi=True), f, indent=1, default=str)
        if os.path.exists(self.ckpt):
            os.replace(self.ckpt, self.ckpt + '.done')
        self.log(f"[done] {self.Rn} replicas, {self.state['nmeas']} measurements, {self.state['elapsed'] / 60:.1f} min -> {self.outdir}")


def split(run_dir, by='point'):
    """Write engine-compatible sub-runs: one per distinct 'point' tag (cfg group key 'point'), groups renumbered."""
    d = dict(np.load(os.path.join(run_dir, 'results.npz'), allow_pickle=True))
    meta = json.load(open(os.path.join(run_dir, 'summary.json')))
    cfg = meta['config']
    nfin = np.load(os.path.join(run_dir, 'n_final.npy'))
    groups = cfg['replicas']
    pts = {}
    for gi, g in enumerate(groups):
        pts.setdefault(g.get('point', f'g{gi}'), []).append(gi)
    out = []
    for p, gis in pts.items():
        sel = np.where(np.isin(d['group'], gis))[0]
        remap = {old: new for new, old in enumerate(gis)}
        newidx = -np.ones(len(d['T']), int); newidx[sel] = np.arange(len(sel))
        pp = d['pt_pairs']
        keep = np.isin(pp[:, 0], sel) & np.isin(pp[:, 1], sel) if len(pp) else np.zeros(0, bool)
        sub = dict(blocks_acc=d['blocks_acc'][:, sel], blocks_cnt=d['blocks_cnt'][:, sel], obs=d['obs'],
                   T=d['T'][sel], B=d['B'][sel], axis=d['axis'][sel], kind=d['kind'][sel],
                   group=np.array([remap[int(g)] for g in d['group'][sel]]), copy=d['copy'][sel], k=d['k'][sel],
                   pt_pairs=newidx[pp[keep]] if len(pp) else pp, pt_att=d['pt_att'][keep] if len(pp) else d['pt_att'],
                   pt_acc=d['pt_acc'][keep] if len(pp) else d['pt_acc'], N=d['N'], J=float(d['J'][sel][0]),
                   Jp=float(d['Jp'][sel][0]), Bsat_cl=float(d['Bsat_cl'][sel][0]), w2_per_spin=float(d['w2_per_spin'][sel][0]),
                   scaling=d['scaling'])
        od = os.path.join(run_dir, 'pts', p)
        os.makedirs(od, exist_ok=True)
        np.savez(os.path.join(od, 'results.npz'), **sub)
        np.save(os.path.join(od, 'n_final.npy'), nfin[sel])
        gm = meta['group_models'][gis[0]]
        sub_cfg = dict(tag=p, seed=cfg.get('seed'), lattice=cfg['lattice'],
                       model=dict(cfg['model'], theta_exch=gm['theta_exch'], jp_over_j=gm['jp_over_j'],
                                  **({'shells': [dict(s, ratio=q) for s, q in zip(cfg['model'].get('shells', []), gm['shell_ratios'])]}
                                     if cfg['model'].get('shells') else {})),
                       sampler=cfg.get('sampler'), schedule=cfg.get('schedule'), replicas=[groups[g] for g in gis])
        json.dump(dict(config=sub_cfg, model=dict(meta['model'], J_mK=gm['J'] * 1e3, Jp_mK=gm['Jp'] * 1e3,
                                                   Bsat_cl_T=gm['Bsat_cl'], theta_exch=gm['theta_exch_check']),
                       elapsed_min=meta['elapsed_min'], nmeas=meta['nmeas'], parent=run_dir, multi_split=True),
                  open(os.path.join(od, 'summary.json'), 'w'), indent=1, default=str)
        out.append(od)
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run'); r.add_argument('config'); r.add_argument('--out'); r.add_argument('--no-graph', action='store_true')
    r.add_argument('--max-minutes', type=float)
    s = sub.add_parser('split'); s.add_argument('run_dir'); s.add_argument('--by', default='point')
    a = ap.parse_args()
    if a.cmd == 'split':
        for od in split(a.run_dir, a.by):
            print(od)
        return
    cfg = json.load(open(a.config))
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'runs', cfg.get('tag', 'run'))
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, 'log.txt'), 'a')

    def log(msg):
        line = time.strftime('%Y-%m-%d %H:%M:%S ') + msg
        print(line, flush=True)
        logf.write(line + '\n'); logf.flush()
    log(f"[start] {a.config} -> {out}")
    if MultiRun(cfg, out, use_graph=not a.no_graph, log=log).execute(a.max_minutes):
        split(out)
        log('[split] per-point result dirs written to pts/')


if __name__ == '__main__':
    main()
