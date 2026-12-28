"""The older perimeter grown outward at the mean rate of its own spread so far, times a factor chosen on the development fires. usage: perimeter_growth.py"""
import pickle, numpy as np, pandas as pd
from evaluate import metrics, COLS, CACHE
from repeats import distinct
from scipy.ndimage import distance_transform_edt as edt
SH = (.5, .7, .85)
def grown(y, a, f):
    m = y <= a
    return m if not m.any() else (m | (edt(~m) <= f * (1 / a - 1) * np.sqrt(m.sum() / np.pi)))
def score(w, fs):
    L = pickle.load(open(f'{CACHE}/tests_{w}.pkl', 'rb')); L = [l for l in L if l[3]['t'] == 1.]; L = L if 'background' in w else [l for l in L if l[3]['N'] == 120]
    return distinct(pd.DataFrame([{**l[3], 'iou': metrics(grown(l[2], a, f), np.clip(l[2], 0, 1), l[2])[0], 'share': a, 'factor': f} for l in L for a in SH for f in fs]))
d = score('background_dev', np.arange(0, 1.01, .1).round(2)); q = d.groupby(['share', 'factor', 'src', 'fire']).iou.mean().groupby(['share', 'factor']).mean().unstack(0); print(q.round(4).to_string()); f = float(q.mean(1).idxmax()); print('factor', f); o = []
for w in ('main', 'background'): z = score(w, (0., f)); z['set'] = w; o.append(z); print(w, z.groupby(['factor', 'share', 'src', 'fire']).iou.mean().groupby(['factor', 'share']).mean().unstack().round(4).to_string())
pd.concat(o).assign(chosen=f).to_csv('results/perimeter/growth.csv.gz', index=False)
