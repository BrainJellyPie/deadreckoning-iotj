"""The main test on the network of the record with every outage removed: only the fire silences sensors. usage: no_outages.py <folder/name_sSEED.pt ...>"""
import sys, zlib, numpy as np, pandas as pd, pickle, os
from natural import *; from sim import window
def build():
    H = 48; L = []
    for bg, R in (('ordinary', QUIET), ('shutoff', SHUT)):
        S = starts(R)
        for src in EXT:
            T = np.load(f'{C}/fires/{src}.npz')['T']; names = pd.read_csv(f'{C}/fires/{src}.csv').name
            for f in range(len(T)):
                if (src, f) in REPEATED or names[f].startswith('Glass'): continue
                g = np.random.default_rng(zlib.crc32(f'{bg}|{src}|{f}'.encode())); i0 = idx.get_loc(pd.Timestamp(S[g.integers(len(S))], tz='UTC')); on = A[i0 - DEAD:i0 + 1].any(0); base = np.ones((H + 1, int(on.sum())), bool); p = XY[on]; u = np.clip(p, 0, G - 1e-3).astype(int); ok = False
                for _ in range(200):
                    M, c = window(T[f], g); a = M[u[:, 0], u[:, 1]]
                    if np.isfinite(a).sum() >= 5: ok = True; break
                if not ok: continue
                arr = np.where(g.random(len(p)) < .1, np.inf, a + np.abs(g.normal(0, .008, len(p)))) * H; W = base & (np.arange(H + 1)[:, None] < arr[None])
                for t in (.6, 1.): o = observe(W, base, M, arr, p, int(round(H * t)), H, t, dict(src=src, fire=f, rep=0, tag=bg), u); L += [o] if o else []
    return L
from evaluate import load
os.makedirs('results/natural', exist_ok=True); L = build(); print(len(L)); o = []
for f in sys.argv[1:]: n, i = load(f'{C}/{f}'); d = score(n, L); d['method'] = i['name']; d['seed'] = i['seed']; o.append(d); print(f, d.groupby(['src', 'fire'])[['iou', 'mae']].mean().mean().round(4).to_dict(), flush=True)
d = pd.concat(o); d.to_csv('results/natural/no_outages.csv.gz', index=False); f = lambda k, v, q=d: q[q.method == k].groupby(['src', 'fire'])[v].mean(); print({k: (round(f(k, 'iou').mean(), 4), round(f(k, 'mae').mean(), 4)) for k in d.method.unique()}, {t: round((f('proposed', 'iou', q) - f('convcnp', 'iou', q)).mean(), 4) for t, q in d.groupby('tag')})
