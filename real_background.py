"""Observed fires combined with measured background losses of the PurpleAir network.

Sensor positions and all losses that the fire did not cause come from the hourly record of Sonoma and Napa counties. The progression of an
external fire is laid over the region and silences the sensors it reaches. Only this last step is simulated.
usage: real_background.py build | select <checkpoint ...> | eval <checkpoint ...>        (checkpoints as folder/name_sSEED.pt below $DR_CACHE)
select: the grouping of the sensors is chosen for every network on the development fires (GOFER without the Glass fire)"""
import os, pickle, sys, zlib, numpy as np, pandas as pd
from sim import G
C = os.environ['DR_CACHE']; HOURS, DEAD = 48, 3; EXT = ('pt', 'feds', 'medeu', 'feds_new'); GROUP = {'location': None, 'recovered 0.5': .5, 'recovered 0.8': .8}
QUIET = [('2020-09-07', '2020-09-24'), ('2020-10-08', '2020-10-12'), ('2020-10-18', '2020-10-23'), ('2020-10-30', '2020-11-03')]      # window starts, no fire and no shutoff
SHUT = [('2020-10-14 06:00', '2020-10-14 20:00'), ('2020-10-25 12:00', '2020-10-26 02:00')]      # windows that contain the onset of a power shutoff


def starts(R): return np.concatenate([pd.date_range(a, b, freq='h', tz='UTC').values for a, b in R])


def build(srcs, out, reps=1, reports=False):
    """reports: also store the last report of every reporting sensor (delay_check.py), at the beginning of its hour"""
    from repeats import REPEATED
    from sim import window
    from scipy.cluster.vq import kmeans2
    raw = np.load(C + '/real_raw.npz'); P, A, BOX = raw['P'], raw['A'], raw['box']; idx = pd.date_range('2020-08-01', '2020-11-06', freq='h', tz='UTC', inclusive='left'); XY = np.c_[(BOX[1] - P[:, 0]) / (BOX[1] - BOX[0]) * G, (P[:, 1] - BOX[2]) / (BOX[3] - BOX[2]) * G]; L = []; miss = 0
    for bg, R in (('ordinary', QUIET), ('shutoff', SHUT)):
        S = starts(R)
        for src in srcs:
            T = np.load(f'{C}/fires/{src}.npz')['T']; names = pd.read_csv(f'{C}/fires/{src}.csv').name
            for f, rep in [(f, q) for f in range(len(T)) for q in range(reps)]:
                if (src, f) in REPEATED or names[f].startswith('Glass'): continue
                g = np.random.default_rng(zlib.crc32((f'{bg}|{src}|{f}' + (f'|{rep}' if rep else '')).encode())); i0 = idx.get_loc(pd.Timestamp(S[g.integers(len(S))], tz='UTC')); on = A[i0 - DEAD:i0 + 1].any(0); base = A[i0:i0 + HOURS + 1][:, on]; p = XY[on]; u = np.clip(p, 0, G - 1e-3).astype(int); ok = False
                for _ in range(200):      # a placement with at least five sensors inside the final perimeter
                    M, c = window(T[f], g); a = M[u[:, 0], u[:, 1]]
                    if np.isfinite(a).sum() >= 5: ok = True; break
                if not ok: miss += 1; continue
                arr = np.where(g.random(len(p)) < .1, np.inf, a + np.abs(g.normal(0, .008, len(p)))) * HOURS; h = np.arange(HOURS + 1)[:, None]; W = base & (h < arr[None])
                for t in (.6, 1.):
                    n = int(round(HOURS * t)); w, b = W[:n + 1], base[:n + 1]; hh = np.arange(n + 1); last = np.where(w.any(0), (w * (hh[:, None] + 1)).max(0) - 1, 0); lb = np.where(b.any(0), (b * (hh[:, None] + 1)).max(0) - 1, 0); alive = last > n - DEAD; y = np.where(np.isfinite(M), M, 9.).astype(np.float32) / t; inside = (y[u[:, 0], u[:, 1]] <= 1).sum()
                    if (y <= 1).sum() < 12 or inside < 3: continue
                    cause = np.where(alive, -1, np.where(last < lb, 0, 1)); m = max(4, len(p) // 10); z, gw = kmeans2(p.astype(float), m, minit='++', seed=0)
                    L.append((dict(p=p.astype(np.float32), gw=gw.astype(np.int32), z=np.clip(z, 0, G - 1e-3).astype(np.float32), s=np.where(alive, 1., np.minimum((last + 1) / n, 1 - 1e-3)).astype(np.float32), alive=alive.astype(np.float32), r=np.float32(1. / n), cause=cause.astype(np.int8), gfire=np.zeros(m, bool), ug=np.full(m, np.inf, np.float32), **(dict(last=np.where(alive, last / n, 1.).astype(np.float32)) if reports else {})), t, y, dict(src=src, fire=f, rep=rep, N=len(p), t=t, tag=bg, inside=int(inside), silent=int((~alive).sum()), byfire=int((cause == 0).sum()))))
    pickle.dump(L, open(f'{C}/tests_{out}.pkl', 'wb')); d = pd.DataFrame([l[3] for l in L]); print(out, 'cases', len(L), 'fires without a placement', miss); print(d.groupby('tag')[['N', 'inside', 'silent', 'byfire']].mean().round(1)); print(d.groupby('tag').apply(lambda q: q[['src', 'fire']].drop_duplicates().shape[0]))


def score(n, Q):
    from evaluate import predict, decode, metrics, COLS
    R = predict(n, Q); m, x = decode(R['p']); d = pd.DataFrame([l[3] for l in Q]); d[COLS[:7]] = [metrics(m[j], R['T'][j], Q[j][2]) for j in range(len(Q))]; return d


def run(mode, files):
    import json
    from evaluate import load
    from regroup import regroup
    os.makedirs(OUT, exist_ok=True); L = pickle.load(open(C + '/tests_background' + ('_dev' if mode == 'select' else '') + '.pkl', 'rb')); Q = {k: L if v is None else [(regroup(l[0], v, 4), *l[1:]) for l in L] for k, v in GROUP.items()}
    for f in files:
        n, i = load(f'{C}/{f}'); tag = f.replace('/', '-')[:-3]; best = None if mode == 'select' else (lambda r: max(r, key=r.get))(json.load(open(f'{OUT}/grouping__{tag}.json'))); o = {k: score(n, q) for k, q in Q.items() if best in (None, k)}; fire = lambda d: d.groupby(['src', 'fire']).iou.mean().mean()
        if mode == 'select': r = {k: float(fire(d)) for k, d in o.items()}; json.dump(r, open(f'{OUT}/grouping__{tag}.json', 'w')); print(tag, {k: round(v, 4) for k, v in r.items()}, flush=True); continue
        d = pd.concat([d.assign(grouping=k, selected=k == best) for k, d in o.items()]); d['method'] = i['name']; d['seed'] = i['seed']; d['model'] = tag; d.to_csv(f'{OUT}/background__{tag}.csv.gz', index=False); print(tag, best, {k: round(float(fire(v)), 4) for k, v in o.items()}, flush=True)


OUT = 'results/background'
if __name__ == '__main__':
    if sys.argv[1] == 'build': build(EXT, 'background'); build(('gofer',), 'background_dev', 3)
    else: run(sys.argv[1], sys.argv[2:])
