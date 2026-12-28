"""All conditions of deployment on the same incidents: 136 test fires, 120 sensors, maps after 60 and 100 % of the fire duration, two random networks per fire.
usage: conditions.py <folder/name_sSEED.pt ...>"""
import os, sys, numpy as np, pandas as pd
from evaluate import load, predict, decode, metrics, COLS, CACHE
from make_tests import grid, subset, EXT
from map_check import check
from sklearn.metrics import average_precision_score as AP
from field_conditions import gateway, packets, ignition
P = subset(140); make2 = lambda **k: [q for tag in ('stress', 'assoc') for q in grid(EXT, (120,), (.6, 1.), tag, P, 1, **k)]; BASE = make2(); OUT = 'results/conditions'; os.makedirs(OUT, exist_ok=True)
def build():
    yield 'nominal', 0., BASE, None
    for k, V in dict(out=(0., .6, .8), fail=(0., .3, .45), pre=(.3, .6, .9), feeder=(.3, .6, 1.), q=(.8, .6, .4), r=(.002, .01, .02, .04), shield=(0., .3, .5), lag=(.02, .04), gw_per=(5, 20)).items():
        for v in V: yield k, v, make2(**{k: v}), None
    for v in (.1, .3, .5): g = np.random.default_rng(5); yield 'packets', v, [packets(l, v, g) for l in BASE], None
    for v in (.1, .2, .3):
        g = np.random.default_rng(5); Q = [gateway(l, v, g) for l in BASE]; yield 'listed', v, Q, None; yield 'checked', v, [(check(l[0]), *l[1:]) for l in Q], None
    yield 'checked', 0., [(check(l[0]), *l[1:]) for l in BASE], None
    for v in (-.2, -.1, .1, .2): g = np.random.default_rng(5); yield 'ignition', v, [ignition(l, v, g) for l in BASE], v
nets = [(f, *load(f'{CACHE}/{f}')) for f in sys.argv[1:]]; o = {f: [] for f, *_ in nets}
for k, v, Q, e in build():
    for f, n, i in nets:
        R = predict(n, Q); m, x = decode(R['p']); T = R['T'] * (1 + e) - e if e else R['T']; d = pd.DataFrame([l[3] for l in Q]); d[COLS[:7]] = [metrics(m[j], T[j], Q[j][2]) for j in range(len(Q))]; d['condition'] = k; d['level'] = v; d['ap'] = float(AP(np.concatenate([l[0]['cause'][l[0]['alive'] == 0] for l in Q]) == 0, np.concatenate([c[l[0]['alive'] == 0, 0] for c, l in zip(R['cause'], Q)]))) if 'cause' in R else np.nan; o[f].append(d); print(k, v, f, len(Q), round(d.iou.mean(), 4), round(d.ap[0], 3), flush=True)
for f, n, i in nets: d = pd.concat(o[f]); d['method'] = i['name']; d['seed'] = i['seed']; d.to_csv(f"{OUT}/{f.replace('/', '-')[:-3]}.csv.gz", index=False)
