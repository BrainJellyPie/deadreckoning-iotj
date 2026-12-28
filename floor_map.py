"""Average map of the simulated training fires, reported for every case without the sensors. usage: floor_map.py <test set ...>"""
import os, pickle, sys, numpy as np, pandas as pd
from evaluate import decode, metrics, COLS, CACHE, OUT
from sim import G
g = np.random.default_rng(1); D = np.load(CACHE + '/synthetic.npz')['train']; I = g.choice(len(D), 6000, replace=False); T = np.stack([np.rot90(D[i].astype(np.float32), g.integers(4)) / g.uniform(.12, 1.) for i in I]); p = (T <= 1).mean(0)[None]; m = decode(p)[0][0]; med = np.median(np.where(T <= 1, T, np.nan)[np.isfinite(np.where(T <= 1, T, np.nan))]); A = np.full((G, G), med, np.float32); print('burnt share', m.mean(), 'median arrival', med)
for w in sys.argv[1:]: L = pickle.load(open(f'{CACHE}/tests_{w}.pkl', 'rb')); d = pd.DataFrame([l[3] for l in L]); d[COLS[:7]] = [metrics(m, A, l[2]) for l in L]; d['method'] = 'average map'; d['seed'] = 0; d.to_csv(f'{OUT}/{w}__floor_s0.csv.gz', index=False); print(w, d[['iou', 'mae']].mean().round(4).to_dict())
