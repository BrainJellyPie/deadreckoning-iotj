"""Builds every evaluation case once, with fixed seeds, so that all methods see identical silences. usage: make_tests.py <group> (dev | main | new | stress)
new: the held-out fires of 2014 and 2015; stress: one property of the simulated outages at a time"""
import os, pickle, sys, zlib, numpy as np, pandas as pd
from sim import *
CACHE = os.environ['DR_CACHE']; EXT = ('pt', 'medeu', 'feds'); REP = dict(pt=2, medeu=4, feds=1, gofer=3, feds_new=1)


def fires(src): return np.load(f'{CACHE}/fires/{src}.npz')['T'], pd.read_csv(f'{CACHE}/fires/{src}.csv')


def make(T256, src, f, rep, N, t, tag='', **kw):
    g = np.random.default_rng(zlib.crc32(f'{src}|{f}|{rep}|{N}|{tag}'.encode())); T, c = window(T256, g); th = {**NOMINAL, **kw}; case = silence(T, t, N, g, **th); y = np.where(np.isfinite(T), T, 9.).astype(np.float32) / t
    return None if (y <= 1).sum() < 12 else (case, t, y, dict(src=src, fire=int(f), rep=rep, N=N, t=t, c=c, tag=tag))


def grid(srcs, Ns, ts, tag='', pick=None, reps=None, **kw):
    L = []
    for s in srcs:
        T, d = fires(s)
        for f in range(len(T)):
            if pick is not None and (s, f) not in pick: continue
            for r in range(reps or REP[s]):
                for N in Ns: L += [make(T[f], s, f, r, N, t, tag, **kw) for t in ts]
    return [l for l in L if l is not None]


def subset(n, seed=5):
    a = [(s, f) for s in EXT for f in range(len(pd.read_csv(f'{CACHE}/fires/{s}.csv')))]; return {a[i] for i in np.random.default_rng(seed).choice(len(a), n, replace=False)}


SWEEP = dict(out=(0., .3, .6, .8), fail=(0., .12, .3, .45), shield=(0., .1, .3, .5), q=(1., .8, .6, .4))

if __name__ == '__main__':
    w = sys.argv[1]; TS = (.3, .6, 1.)
    if w == 'dev': L = grid(('gofer',), (60, 120, 240), TS)
    if w == 'main': L = grid(EXT, (60, 120, 240), TS)
    if w == 'stress': P = subset(140); L = [l for k, vs in SWEEP.items() for v in vs for l in [(*q[:3], {**q[3], 'factor': k, 'level': float(v)}) for q in grid(EXT, (120,), (.6, 1.), 'stress', P, 1, **{k: v})]]
    if w == 'new': L = grid(('feds_new',), (60, 120, 240), TS, reps=1)
    pickle.dump(L, open(f'{CACHE}/tests_{w}.pkl', 'wb')); d = pd.DataFrame([l[3] for l in L]); print(w, len(L), 'cases', d.groupby('src').fire.nunique().to_dict())
