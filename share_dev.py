"""How the maps and attributions depend on the assumed share of the fire duration that has elapsed. Simulated validation incidents and development fires only.
usage: share_dev.py <folder/name_sSEED.pt ...>"""
import os, pickle, sys, numpy as np, torch
from evaluate import load, predict, decode, metrics, CACHE
from train import case
from sklearn.metrics import average_precision_score as ap
D = np.load(CACHE + '/synthetic.npz')['val']; g = np.random.default_rng(23); V = []
while len(V) < 500:
    c = case(D, g)
    if (c[2] <= 1).sum() >= 12: V.append(c)
L = pickle.load(open(CACHE + '/tests_dev.pkl', 'rb')); sets = dict(simulated=V, development=L)
for f in sys.argv[1:]:
    n, i = load(f'{CACHE}/{f}')
    for s in ('', '.3', '.45', '.6', '.8', '1'):
        os.environ['DR_SHARE'] = s; o = []
        for k, Q in sets.items():
            R = predict(n, Q); m, x = decode(R['p']); M = np.array([metrics(m[j], R['T'][j], Q[j][2])[:2] for j in range(len(Q))]).mean(0); o += [k, *M.round(4)]
            if 'cause' in R: q = np.concatenate([a[c[0]['cause'] >= 0] for a, c in zip(R['cause'], Q)]); t = np.concatenate([c[0]['cause'][c[0]['cause'] >= 0] for c in Q]); o.append(round(ap(t == 0, q[:, 0]), 4))
        print(i['name'], i['seed'], 'share', s or 'true', *o, flush=True)
