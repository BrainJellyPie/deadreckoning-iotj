"""Gateway trees combined with plain Gaussian smoothing in place of the learned wildfire prior: the belief at a location is a constant prior times the kernel average of the
evidence of all other sites, raised to a power. usage: tree_smoothing.py tune | <test set ...>"""
import itertools, json, os, pickle, sys, numpy as np, torch, torch.nn.functional as F, pandas as pd
from evaluate import decode, metrics, COLS, CACHE, OUT
from nets import collate, readout, K, LAG, LEAD, PRI, G
from tree import tree, start, recalibrate
CONST = 'results/extra/smoothing_settings.json'; Q = torch.stack(torch.meshgrid(torch.arange(32) * 2. + 1, torch.arange(32) * 2. + 1, indexing='ij'), -1).view(-1, 2)


@torch.no_grad()
def infer(c, t, h, a, it=3):
    b = collate([c], [t], heur=False); X = torch.cat([b['p'], b['z']]); Ns = len(b['s']); cs, cg = b['cs'], b['cg']; th = start(1); th['lo'] = th['lo'] * b['t']; th['lc'] = th['lc'] * b['t']; k = lambda u, v: torch.exp(-((u[:, None] - v[None]) ** 2).sum(-1) / (2 * h * h)); W = k(X, X); W.fill_diagonal_(0.); lb = PRI[None].expand(len(X), -1)
    for i in range(it + 1):
        be = F.softmax(lb, 1); Ls, Lg, cause, lZ, stat, ev = tree(be[:Ns], be[Ns:], b['s'], b['alive'], b['gid'], b['r'], LAG / b['t'][cg], {n: v[cs] for n, v in th.items()}, {n: v[cg] for n, v in th.items()}, b['S'], K, LEAD / b['t'][cg], b.get('last')); th = recalibrate(stat, cs, cg, 1, b['t']); L = torch.cat([Ls, Lg]); L = (L - L[:, K:]).clamp(-9, 9)
        if i < it: lb = PRI + a * (W @ L) / (W.sum(1, keepdim=True) + .05)
    V = k(Q, X); l = (PRI + a * (V @ L) / (V.sum(1, keepdim=True) + .05)).T.view(1, K + 1, 32, 32); p, T, P = readout(l); return p[0].numpy(), T[0].numpy(), cause.numpy()


def run(L, h, a): R = [infer(l[0], l[1], h, a) for l in L]; p = np.stack([r[0] for r in R]); m, x = decode(p); return m, [r[1] for r in R], [r[2] for r in R], np.array([metrics(m[j], R[j][1], L[j][2]) for j in range(len(L))])


if __name__ == '__main__':
    if sys.argv[1] == 'tune':
        L = pickle.load(open(CACHE + '/tests_dev.pkl', 'rb'))[::4]; r = {f'{h}|{a}': float(run(L, h, a)[3][:, 0].mean()) for h, a in itertools.product((2., 2.5, 3., 3.5, 4.5), (1., 4., 8., 16.))}; b = max(r, key=r.get); json.dump(dict(all=r, h=float(b.split('|')[0]), a=float(b.split('|')[1])), open(CONST, 'w')); print(r, b); sys.exit()
    S = json.load(open(CONST)); os.makedirs(OUT, exist_ok=True)
    for w in sys.argv[1:]:
        L = pickle.load(open(f'{CACHE}/tests_{w}.pkl', 'rb')); m, T, C, M = run(L, S['h'], S['a']); d = pd.DataFrame([l[3] for l in L]); d[COLS[:7]] = M; d['method'] = 'smoothing'; d['seed'] = 0; d.to_csv(f'{OUT}/{w}__smoothing_s0.csv.gz', index=False); np.savez_compressed(f'results/extra/attr_{w}__smoothing.npz', cause=np.concatenate([q[l[0]['alive'] == 0] for q, l in zip(C, L)]).astype(np.float32)); print(w, d[['iou', 'mae']].mean().round(4).to_dict(), flush=True)
