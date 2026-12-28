"""The Glass fire with sensors grouped by location: accuracy of all learned methods over time, and the maps and causes shown in the article. usage: glass5.py"""
import json, os, pickle, numpy as np, pandas as pd
from evaluate import load, predict, decode, metrics, COLS, CACHE
L = [l for l in pickle.load(open(CACHE + '/tests_real.pkl', 'rb')) if l[3]['src'] == 'glass']; rows = []; keep = {}
for k, ns in dict(proposed=3, convcnp=3, anp=3, gridtnp=3, gnn=2).items():
    for s in range(ns):
        n, i = load(f'{CACHE}/nets3/{k}_s{s}.pt'); R = predict(n, L); m, x = decode(R['p'])
        for j, l in enumerate(L): rows.append({**l[3], **dict(zip(COLS[:7], metrics(m[j], R['T'][j], l[2]))), 'method': k, 'seed': s})
        keep[k, s] = dict(M=m, T=R['T'].astype(np.float32), cause=R.get('cause'))
for f, t in (('nets3_long', '3k'), ('nets3_6k', '6k')):
    for k in ('proposed', 'convcnp'):
        n, i = load(f'{CACHE}/{f}/{k}_s0.pt'); R = predict(n, L); m, x = decode(R['p'])
        for j, l in enumerate(L): rows.append({**l[3], **dict(zip(COLS[:7], metrics(m[j], R['T'][j], l[2]))), 'method': f'{k}_{t}', 'seed': 0})
d = pd.DataFrame(rows); d.to_csv('results/extra/glass.csv', index=False); pickle.dump((L, keep), open(CACHE + '/glass5.pkl', 'wb')); print(d.groupby(['method', 't']).iou.mean().unstack().round(3).to_string()); q = d[d.t >= 24]; print(q.groupby('method').iou.mean().round(3).to_dict(), q.groupby(['method', 'seed']).iou.mean().round(3).to_dict())
for j, l in enumerate(L):
    c, y = l[0], l[2]; u = c['p'].astype(int); ins = y[u[:, 0], u[:, 1]] <= 1; dd = c['alive'] == 0; q = np.mean([keep['proposed', s]['cause'][j] for s in range(3)], 0); w = q.argmax(1); print(int(l[3]['t']), 'silent', dd.sum(), 'inside', (dd & ins).sum(), 'fire', (dd & (w == 0)).sum(), 'of these inside', (dd & ins & (w == 0)).sum(), 'gate', (dd & (w == 1)).sum(), 'inside', (dd & ins & (w == 1)).sum(), 'device', (dd & (w == 2)).sum())
