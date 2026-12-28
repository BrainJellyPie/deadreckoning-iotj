"""Glass fire: reading of all silences as fire, causes against the observed perimeter. Older perimeters: mean of the simulated fires conditioned on them, without any sensor.
usage: glass_extra.py  ->  results/extra/glass_extra.json, $DR_CACHE/tests_glassonly.pkl"""
import json, os, pickle, numpy as np, pandas as pd
from evaluate import load, predict, decode, metrics, COLS, CACHE
from repeats import distinct
from sklearn.metrics import average_precision_score as AP
G = 64; O = {}
L, K = pickle.load(open(CACHE + '/glass5.pkl', 'rb')); g = (np.arange(G) + .5); Q = np.stack(np.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2); rows = []
for l in L:
    c, t, y, m = l; D = ((Q[:, None] - c['p'][None]) ** 2).sum(-1).argmin(1); M = (c['alive'][D] == 0).reshape(G, G); rows.append({**m, 'method': 'every silence is fire', 'iou': metrics(M, np.where(M, c['s'][D].reshape(G, G), .5).astype(np.float32), y)[0], 'share': float(M.mean()), 'true': float((y <= 1).mean())})
d = pd.DataFrame(rows); print(d[['t', 'iou', 'share', 'true']].round(3).to_string()); O['naive'] = d.set_index('t').iou.to_dict()
# causes against the observed perimeter, pooled over the maps from 24 to 72 h
tab = {}; pool = {k: [] for k in ('dr', 'cc', 'in', 't')}; nets = [load(f'{CACHE}/nets3/proposed_s{s}.pt')[0] for s in range(3)]; P_ = [predict(n, L) for n in nets]
for j, l in enumerate(L):
    c, t, y, m = l; dd = c['alive'] == 0; u = c['p'].astype(int); ins = (y[u[:, 0], u[:, 1]] <= 1)[dd]; q = np.mean([R['cause'][j] for R in P_], 0)[dd]; k = q.argmax(1); tab[int(m['t'])] = dict(silent=int(dd.sum()), inside=int(ins.sum()), fire_in=int(((k == 0) & ins).sum()), fire_out=int(((k == 0) & ~ins).sum()), gate_in=int(((k == 1) & ins).sum()), gate_out=int(((k == 1) & ~ins).sum()), dev_in=int(((k == 2) & ins).sum()), dev_out=int(((k == 2) & ~ins).sum()), ap=float(AP(ins, q[:, 0])) if ins.any() else None, chance=float(ins.mean()))
print(pd.DataFrame(tab).T.round(2).to_string()); O['causes'] = tab
Tr = np.load(CACHE + '/synthetic.npz')['train'].astype(np.float32); Tr = np.where(np.isfinite(Tr), Tr, 9.); r = {}
for w in ('main', 'background'):
    T = pickle.load(open(f'{CACHE}/tests_{w}.pkl', 'rb')); T = [l for l in T if l[3]['t'] == 1. and (w == 'background' or l[3]['N'] == 120)]
    for a in (.5, .7, .85):
        p = ((Tr > a) & (Tr <= 1)).mean(0) / np.maximum((Tr > a).mean(0), 1e-6); X = np.stack([np.where(l[2] <= a, 1., p) for l in T]).astype(np.float32); M, _ = decode(X); q = distinct(pd.DataFrame([{**l[3], 'iou': metrics(M[j], np.clip(l[2], 0, 1), l[2])[0]} for j, l in enumerate(T)])); r[f'{w} {a}'] = float(q.groupby(['src', 'fire']).iou.mean().mean()); print(w, a, 'largest probability outside', p.max().round(3), 'IoU', round(r[f'{w} {a}'], 4), flush=True)
O['prior only'] = r; json.dump(O, open('results/extra/glass_extra.json', 'w')); pickle.dump(L, open(CACHE + '/tests_glassonly.pkl', 'wb'))
