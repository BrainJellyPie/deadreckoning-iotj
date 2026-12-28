"""Effect of normalizing the gateway loss density in every arrival interval on the trained models. usage: norm_check.py <folder/name_sSEED.pt ...>"""
import os, pickle, sys, numpy as np, pandas as pd, torch, tree
from evaluate import load, predict, decode, metrics, COLS, CACHE
from repeats import distinct, REPEATED
from sklearn.metrics import average_precision_score as AP
os.makedirs('results/extra', exist_ok=True); o = []
for f in sys.argv[1:]:
    n, i = load(f'{CACHE}/{f}')
    for kind, sets in (('simulated', ('main', 'new')), ('measured', ('background',))):
        L = [l for w in sets for l in pickle.load(open(f'{CACHE}/tests_{w}.pkl', 'rb')) if (l[3]['src'], l[3]['fire']) not in REPEATED]; true = np.concatenate([l[0]['cause'][l[0]['alive'] == 0] for l in L])
        for norm in (False, True):
            tree.NORMALIZE = norm; R = predict(n, L); m, x = decode(R['p']); d = pd.DataFrame([l[3] for l in L]); d[COLS[:7]] = [metrics(m[j], R['T'][j], L[j][2]) for j in range(len(L))]; q = d.groupby(['src', 'fire'])[['iou', 'mae']].mean().mean(); o.append(dict(model=f, outages=kind, normalized=norm, iou=q.iou, mae=q.mae, ap=float(AP(true == 0, np.concatenate([c[l[0]['alive'] == 0, 0] for c, l in zip(R['cause'], L)]))))); print(o[-1], flush=True)
pd.DataFrame(o).to_csv('results/extra/normalization.csv', index=False); Z = torch.cat(tree.TOTAL); print('median total probability by arrival interval', Z.median(0).values.numpy().round(3))
