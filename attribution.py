"""Attribution of silences by every kind of method on one test set, and what the attribution means for gateways and devices.
usage: attribution.py tune | <main | new | background> <checkpoint ...>        (checkpoint names: folder/name_sSEED.pt below $DR_CACHE)

map-based score   a map network has no output for causes. A silence is scored by the probability that the network gives to an arrival of the
                  front close to the last packet, reduced by the share of the other sensors on the gateway that stopped within one reporting interval
map + tree        the map of the network serves as the belief of the last pass over the gateway trees
"""
import os, pickle, sys, json, numpy as np, torch, torch.nn.functional as F, pandas as pd
from evaluate import load, CACHE
from nets import DeadReckoning, collate, sites, read, heuristics, K, LAG, LEAD
from tree import tree, start, recalibrate
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
CONST = 'results/extra/attribution_settings.json'


def sync(c): h = heuristics(c)[:len(c['s'])]; return h[:, 4]


@torch.no_grad()
def beliefs(n, L, bs=40):
    """bin probabilities at all sites, plus the cause and gateway posteriors where the model has them"""
    o = []
    for a in range(0, len(L), bs):
        q = L[a:a + bs]; b = collate([l[0] for l in q], [l[1] for l in q], [l[2] for l in q]); l = n(b); st = sites(b); lb = F.log_softmax(read(l, st), 1); Ns = len(b['s']); cs = b['cs'].numpy(); cg = b['cg'].numpy(); x = getattr(n, 'aux', {}) or {}; ca = x.get('cause'); g = x.get('gate')
        for j in range(len(q)): o.append(dict(b=lb[:Ns][cs == j].numpy(), g=lb[Ns:][cg == j].numpy(), cause=None if ca is None else ca[cs == j].numpy(), gate=None if g is None else g[cg == j].numpy()))
    return o


@torch.no_grad()
def with_tree(B, L, eta=0., it=3, bs=40):
    """gateway trees with fixed beliefs from a map network, rates of the incident estimated from the same silences"""
    o = []
    for a in range(0, len(L), bs):
        q = L[a:a + bs]; b = collate([l[0] for l in q], [l[1] for l in q], heur=False); cs, cg, n = b['cs'], b['cg'], b['B']; lb = torch.from_numpy(np.concatenate([x['b'] for x in B[a:a + bs]] + [x['g'] for x in B[a:a + bs]])); Ns = len(b['s']); th = start(n); th['lo'] = th['lo'] * b['t']; th['lc'] = th['lc'] * b['t']; prev = 0.
        for i in range(it + 1):
            be = F.softmax(lb - eta * prev, 1); Ls, Lg, cause, lZ, stat, ev = tree(be[:Ns], be[Ns:], b['s'], b['alive'], b['gid'], b['r'], LAG / b['t'][cg], {k: v[cs] for k, v in th.items()}, {k: v[cg] for k, v in th.items()}, b['S'], K, LEAD / b['t'][cg], b.get('last')); th = recalibrate(stat, cs, cg, n, b['t']); M = torch.cat([Ls, Lg]); prev = (M - M[:, K:]).clamp(-9, 9)
        o += [cause[cs == j].numpy() for j in range(n)]
    return o


def from_map(B, L, w, a):
    o = []
    for x, l in zip(B, L):
        c = l[0]; p = np.exp(x['b'])[:, :K]; e = np.arange(K) + .5; near = np.exp(-.5 * ((c['s'][:, None] * K - e[None]) / w) ** 2); q = (p * near).sum(1) if w < 50 else p.sum(1); o.append((q * (1 - np.minimum(a * sync(c), 1)))[c['alive'] == 0])
    return np.concatenate(o)


def rule(L, a):
    o = []
    for l in L: c = l[0]; s, al, p = c['s'], c['alive'], c['p']; D = np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1)) + np.eye(len(s)) * 99; z = D.argsort(1)[:, :6]; near = ((np.abs(s[:, None] - s[z]) < .2) & (al[z] == 0)).mean(1); o.append((near * (1 - np.minimum(sync(c) * a, 1)))[al == 0])
    return np.concatenate(o)


W, SL = (.5, 1., 2., 4., 99.), (1., 3., 9.)
if __name__ == '__main__':
    os.makedirs('results/extra', exist_ok=True); w = sys.argv[1]; L = pickle.load(open(f"{CACHE}/tests_{'dev' if w == 'tune' else w}.pkl", 'rb')); true = np.concatenate([l[0]['cause'][l[0]['alive'] == 0] for l in L])
    if w == 'tune':      # development fires only
        n, i = load(f'{CACHE}/nets3/convcnp_s0.pt'); B = beliefs(n, L); T = {f'{a}|{b}': float(AP(true == 0, from_map(B, L, a, b))) for a in W for b in SL}; best = max(T, key=T.get); E = {str(e): float(AP(true == 0, np.concatenate([q[l[0]['alive'] == 0, 0] for q, l in zip(with_tree(B, L, e), L)]))) for e in (0., .3, .57, .8)}; R = {str(a): float(AP(true == 0, rule(L, a))) for a in SL}
        json.dump(dict(map=T, w=float(best.split('|')[0]), a=float(best.split('|')[1]), tree=E, eta=float(max(E, key=E.get)), rule=R, rule_a=float(max(R, key=R.get))), open(CONST, 'w')); print(json.dumps(json.load(open(CONST)), indent=0)); sys.exit()
    S = json.load(open(CONST)); case = np.concatenate([np.full(int((l[0]['alive'] == 0).sum()), j) for j, l in enumerate(L)]); here = lambda y, c: y[c['p'][:, 0].astype(int), c['p'][:, 1].astype(int)] <= 1; burnt = np.concatenate([here(l[2], l[0])[l[0]['alive'] == 0] for l in L]); z = lambda v: np.concatenate(v)
    np.savez_compressed(f'results/extra/attr_{w}__truth.npz', true=true, case=case, burnt=burnt, rule=rule(L, S['rule_a']).astype(np.float32)); pd.DataFrame([l[3] for l in L]).to_csv(f'results/extra/attr_{w}__cases.csv', index=False)
    for f in sys.argv[2:]:
        n, i = load(f'{CACHE}/{f}'); tag = f.replace('/', '-')[:-3]; B = beliefs(n, L); o = dict(burnt=z([1 - np.exp(x['b'][:, K])[l[0]['alive'] == 0] for x, l in zip(B, L)]).astype(np.float32))
        if B[0]['cause'] is not None: o['cause'] = z([x['cause'][l[0]['alive'] == 0] for x, l in zip(B, L)]).astype(np.float32)
        else: o['map'] = from_map(B, L, S['w'], S['a']).astype(np.float32); o['tree'] = z([q[l[0]['alive'] == 0] for q, l in zip(with_tree(B, L, S['eta']), L)]).astype(np.float32)
        if B[0]['gate'] is not None and 'ug' in L[0][0]:
            m = [np.isfinite(l[0]['ug']) & (l[0]['ug'] <= 1) & (np.bincount(l[0]['gw'][l[0]['cause'] == 1], minlength=len(l[0]['z'])) > 0) for l in L]; o['gate'] = z([x['gate'][k] for x, k in zip(B, m)]).astype(np.float32); o['gfire'] = z([l[0]['gfire'][k] for l, k in zip(L, m)])
        np.savez_compressed(f'results/extra/attr_{w}__{tag}.npz', **o); r = {k: round(float(AP(true == 0, v if v.ndim == 1 else v[:, 0])), 4) for k, v in o.items() if k in ('cause', 'map', 'tree')}; r['burnt'] = round(float(AP(burnt, o['burnt'])), 4)
        if 'gate' in o and o['gfire'].any(): r['gateway'] = (round(float(AP(o['gfire'], o['gate'][:, 0])), 4), round(float(AUC(o['gfire'], o['gate'][:, 0])), 4), round(float(o['gfire'].mean()), 4))
        print(w, tag, r, flush=True)
