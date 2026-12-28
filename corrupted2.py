"""Maps from given causes. The model receives the cause of every silence as an input and was trained with 0 to 40 % wrong causes per incident. In the tests the causes are the true ones with a share of errors, or those inferred by another method.
usage: corrupted2.py"""
import pickle, numpy as np, pandas as pd
from evaluate import load, predict, decode, metrics, COLS, CACHE
n, i = load(CACHE + '/nets3f/oracle_s0.pt'); dr = load(CACHE + '/nets3/proposed_s0.pt')[0]; cn = load(CACHE + '/nets3c/convcnp_cause_s0.pt')[0]; nt = load(CACHE + '/nets3/no_tree_s0.pt')[0]; o = []
from nets import collate; import torch
def causes(net, L):
    r = []
    with torch.no_grad():
        for s in range(0, len(L), 40): q = L[s:s + 40]; b = collate([l[0] for l in q], [l[1] for l in q], [l[2] for l in q]); net(b); a = net.aux['cause'].numpy(); cs = b['cs'].numpy(); r += [a[cs == j] for j in range(len(q))]
    return r
for w in ('main', 'new'):
    L = [l for l in pickle.load(open(f'{CACHE}/tests_{w}.pkl', 'rb')) if l[3]['N'] == 120]; V = {}
    for e in (0., .02, .05, .1, .2, .3, .4):
        g = np.random.default_rng(3); Q = []
        for l in L: c = dict(l[0]); k = c['cause'].copy(); z = (k >= 0) & (g.random(len(k)) < e); k[z] = (k[z] + g.integers(1, 3, z.sum())) % 3; c['cause'] = k; Q.append((c, *l[1:]))
        V[f'{e}'] = Q
    for nm, net in (('Dead Reckoning', dr), ('ConvCNP with cause output', cn), ('learned causes', nt)):
        A = causes(net, L); Q = []
        for l, a in zip(L, A): c = dict(l[0]); k = np.where(c['cause'] >= 0, a.argmax(1), -1).astype(np.int8); c['cause'] = k; Q.append((c, *l[1:]))
        V[nm] = Q
    for nm, Q in V.items():
        R = predict(n, Q); m, x = decode(R['p']); d = pd.DataFrame([l[3] for l in Q]); d[COLS[:7]] = [metrics(m[j], R['T'][j], Q[j][2]) for j in range(len(Q))]; d['given'] = nm; d['correct'] = [float((q[0]['cause'][l[0]['cause'] >= 0] == l[0]['cause'][l[0]['cause'] >= 0]).mean()) for q, l in zip(Q, L)]; o.append(d); print(w, nm, d[['iou', 'mae', 'correct']].mean().round(4).to_dict(), flush=True)
pd.concat(o).to_csv('results/corrupted/trained_with_errors.csv.gz', index=False)
