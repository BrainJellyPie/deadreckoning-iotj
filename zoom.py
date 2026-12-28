"""Second map in a window around the first one. The region is mapped as a whole, then again in a square window whose side is `beta` times the extent of the inferred burnt area and that holds at least 45 sensors.
usage: zoom.py dev <folder/name_sSEED.pt ...> | natural <beta> <...>"""
import os, pickle, sys, numpy as np, pandas as pd
from evaluate import load, predict, decode, metrics, COLS, CACHE
from scipy.cluster.vq import kmeans2
from sim import G


def window(m, p, beta, least=45):
    yy, xx = np.nonzero(m)
    if len(yy) == 0: return 0., 0., float(G)
    lo, hi = np.array([yy.min(), xx.min()]), np.array([yy.max(), xx.max()]) + 1.; c = (lo + hi) / 2; d = np.sort(np.abs(p - c).max(1)); side = max(beta * (hi - lo).max(), 2 * d[min(least, len(d)) - 1] + 1e-3); side = min(side, G); o = np.clip(c - side / 2, 0, G - side); return o[0], o[1], float(side)


def crop(l, w):
    c, t, y, meta = l; oy, ox, side = w; p = (c['p'] - [oy, ox]) / side * G; k = ((p >= 0) & (p < G)).all(1); p = p[k].astype(np.float32); m = max(4, len(p) // 10); z, gw = kmeans2(p.astype(float), m, minit='++', seed=0); g = np.arange(G) + .5; iy = np.clip((oy + g * side / G).astype(int), 0, G - 1); ix = np.clip((ox + g * side / G).astype(int), 0, G - 1)
    return dict(p=np.clip(p, 0, G - 1e-3), gw=gw.astype(np.int32), z=np.clip(z, 0, G - 1e-3).astype(np.float32), s=c['s'][k], alive=c['alive'][k], r=c['r'], cause=c['cause'][k], gfire=np.zeros(m, bool), ug=np.full(m, np.inf, np.float32)), t, y[np.ix_(iy, ix)], meta


def back(p, w, q=4):
    """window to region: mean over q x q points per cell, zero outside the window"""
    oy, ox, side = w; g = (np.arange(G * q) + .5) / q; iy, ix = ((g - oy) / side * G), ((g - ox) / side * G); a = (iy >= 0) & (iy < G); b = (ix >= 0) & (ix < G); o = np.zeros((G * q, G * q), np.float32); o[np.ix_(a, b)] = p[np.ix_(iy[a].astype(int), ix[b].astype(int))]; return o.reshape(G, q, G, q).mean((1, 3))


def nearest(T, w): oy, ox, side = w; g = np.arange(G) + .5; iy = np.clip((g - oy) / side * G, 0, G - 1).astype(int); ix = np.clip((g - ox) / side * G, 0, G - 1).astype(int); return T[np.ix_(iy, ix)]


def twice(n, L, beta, first=None):
    R = predict(n, L) if first is None else first; m, _ = decode(R['p']); W = [window(m[j], L[j][0]['p'], beta) for j in range(len(L))]; Q = [crop(l, w) for l, w in zip(L, W)]; S = predict(n, Q); p = np.stack([back(S['p'][j], W[j]) for j in range(len(L))]); T = np.stack([nearest(S['T'][j], W[j]) for j in range(len(L))]); M, _ = decode(p); return R, M, T, W, S


def table(L, M, T): d = pd.DataFrame([l[3] for l in L]); d[COLS[:7]] = [metrics(M[j], T[j], L[j][2]) for j in range(len(L))]; return d


if __name__ == '__main__':
    fire = lambda d: d.groupby(['src', 'fire'])[['iou', 'mae']].mean().mean().round(4).to_dict()
    if sys.argv[1] == 'dev':
        L = pickle.load(open(CACHE + '/tests_natural_dev.pkl', 'rb'))
        for f in sys.argv[2:]:
            n, i = load(f'{CACHE}/{f}'); R = predict(n, L); print(f, 'once', fire(table(L, decode(R['p'])[0], R['T'])), flush=True)
            for b in (1.5, 2., 2.5, 3.): _, M, T, W, _ = twice(n, L, b, R); print(f, b, fire(table(L, M, T)), 'side', round(np.mean([w[2] for w in W]), 1), flush=True)
    else:
        L = pickle.load(open(CACHE + '/tests_natural.pkl', 'rb')); b = float(sys.argv[2]); os.makedirs('results/natural', exist_ok=True)
        for f in sys.argv[3:]: n, i = load(f'{CACHE}/{f}'); _, M, T, W, _ = twice(n, L, b); d = table(L, M, T); d['method'] = i['name']; d['seed'] = i['seed']; d['side'] = [w[2] for w in W]; d.to_csv(f"results/natural/zoom__{f.replace('/', '-')[:-3]}.csv.gz", index=False); print(f, b, fire(d), flush=True)
