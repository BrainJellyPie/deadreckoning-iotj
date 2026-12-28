"""Two further tests on the record of the real network.
natural: every fire keeps its true size and its true duration; windows of the record without a spreading fire, 7 September to 27 September and 8 October to 5 November 2020, including the shutoffs that fall into them
link:    the main test, but every sensor that the front reaches behaves like one of the 15 sensors inside the Glass fire (time between front and last packet, duration of the silence)
usage: natural.py build | dev (cases of the development fires at true size, for zoom.py) | eval <folder/name_sSEED.pt ...>"""
import os, pickle, sys, zlib, numpy as np, pandas as pd
from sim import G
from scipy.cluster.vq import kmeans2
from repeats import REPEATED, distinct
from real_background import starts, QUIET, SHUT, EXT, DEAD, score
C = os.environ['DR_CACHE']; idx = pd.date_range('2020-08-01', '2020-11-06', freq='h', tz='UTC', inclusive='left'); raw = np.load(C + '/real_raw.npz'); P, A, BOX = raw['P'], raw['A'], raw['box']; XY = np.c_[(BOX[1] - P[:, 0]) / (BOX[1] - BOX[0]) * G, (P[:, 1] - BOX[2]) / (BOX[3] - BOX[2]) * G]
KM = (BOX[1] - BOX[0]) * 111.2, (BOX[3] - BOX[2]) * 111.32 * np.cos(np.deg2rad((BOX[0] + BOX[1]) / 2)); LONG = 336


def observe(W, base, M, arr, p, n, D, t, meta, u):
    """what the operator sees after n of D hours"""
    w, b = W[:n + 1], base[:n + 1]; hh = np.arange(n + 1); last = np.where(w.any(0), (w * (hh[:, None] + 1)).max(0) - 1, 0); alive = last > n - DEAD; y = np.where(np.isfinite(M), M, 9.).astype(np.float32) / t; inside = (y[u[:, 0], u[:, 1]] <= 1)
    if (y <= 1).sum() < 12 or inside.sum() < 3: return None
    hit = arr <= n; cause = np.where(alive, -1, np.where(hit & (last >= np.floor(np.where(hit, arr, 0)) - DEAD), 0, 1)); m = max(4, len(p) // 10); z, gw = kmeans2(p.astype(float), m, minit='++', seed=0)
    return (dict(p=p.astype(np.float32), gw=gw.astype(np.int32), z=np.clip(z, 0, G - 1e-3).astype(np.float32), s=np.where(alive, 1., np.minimum((last + 1) / n, 1 - 1e-3)).astype(np.float32), alive=alive.astype(np.float32), r=np.float32(1. / n), cause=cause.astype(np.int8), gfire=np.zeros(m, bool), ug=np.full(m, np.inf, np.float32)), t, y, dict(**meta, N=len(p), t=t, hours=n, inside=int(inside.sum()), silent=int((~alive).sum()), byfire=int((cause == 0).sum())))


def natural(EXT=EXT, out='natural', reps=2):
    L = []; miss = []; R = ((idx.get_loc(pd.Timestamp('2020-09-07', tz='UTC')), idx.get_loc(pd.Timestamp('2020-09-27 09:00', tz='UTC'))), (idx.get_loc(pd.Timestamp('2020-10-08', tz='UTC')), len(idx) - 1))
    for src in EXT:
        T = np.load(f'{C}/fires/{src}.npz')['T']; d = pd.read_csv(f'{C}/fires/{src}.csv')
        for f in range(len(T)):
            D = int(round(d.hours[f])); q = np.isfinite(T[f])
            if (src, f) in REPEATED or (D > LONG and src != 'gofer') or D < 6 or d.name[f].startswith('Glass'): continue
            if D > LONG: q = q & (T[f] / T[f][q].max() * D <= LONG); D = LONG      # development: the first 14 days of a longer fire
            if q.sum() < 20: continue
            yy, xx = np.nonzero(q); v = T[f][q] / T[f][q].max(); a = d.side[f] / 256; fy, fx = yy * a / KM[0] * G, xx * a / KM[1] * G
            for rep in range(reps):
                g = np.random.default_rng(zlib.crc32(f'natural|{src}|{f}|{rep}'.encode())); S = np.concatenate([np.arange(lo, hi - D) for lo, hi in R]); i0 = int(S[g.integers(len(S))]); on = A[i0 - DEAD:i0 + 1].any(0); base = A[i0:i0 + D + 1][:, on]; p = XY[on]; u = np.clip(p, 0, G - 1e-3).astype(int); ok = False
                for _ in range(3000):
                    c = p[g.integers(len(p))]; j = g.integers(len(fy)); oy, ox = c[0] - fy[j], c[1] - fx[j]      # the fire passes through a random sensor
                    M = np.full((G * 4, G * 4), np.inf); iy, ix = ((fy + oy) * 4).astype(int), ((fx + ox) * 4).astype(int); k = (iy >= 0) & (iy < 4 * G) & (ix >= 0) & (ix < 4 * G)
                    if k.mean() < .9: continue
                    np.minimum.at(M, (iy[k], ix[k]), v[k]); B = M.reshape(G, 4, G, 4).transpose(0, 2, 1, 3).reshape(G, G, 16); n_ = np.isfinite(B).sum(-1); M = np.where(n_ >= 8, B.min(-1), np.inf); s_ = M[u[:, 0], u[:, 1]]
                    if np.isfinite(s_).sum() >= 5: ok = True; break
                if not ok: miss.append((src, f)); continue
                M = M.astype(np.float32); arr = np.where(g.random(len(p)) < .1, np.inf, s_ * D + np.abs(g.normal(0, .4, len(p)))); W = base & (np.arange(D + 1)[:, None] < arr[None])
                for t in (.6, 1.):
                    o = observe(W, base, M, arr, p, max(4, int(round(D * t))), D, t, dict(src=src, fire=f, rep=rep, tag='natural', start=str(idx[i0]), duration=D), u); L += [o] if o else []
    pickle.dump(L, open(C + f'/tests_{out}.pkl', 'wb')); d = pd.DataFrame([l[3] for l in L]); print(out, len(L), 'fires', d[['src', 'fire']].drop_duplicates().groupby('src').size().to_dict(), 'not placed', len(miss)); print(d.groupby('src')[['N', 'inside', 'silent', 'byfire', 'hours']].mean().round(1)); print('burnt share', np.mean([(l[2] <= 1).mean() for l in L]).round(4))


def link():
    H = 48; L = []; D = pd.read_csv('results/extra/glass_arrivals.csv'); i0 = idx.get_loc(pd.Timestamp('2020-09-27 10:00', tz='UTC')); back = []
    for k, l in zip(D.sensor, D['last']): w = np.nonzero(A[i0 + int(l):i0 + 73, k])[0]; back.append(int(w[0]) if len(w) else 10 ** 6)      # hours of silence until the first report after it
    off = D.difference.values; back = np.array(back); print('lags', off.round(1), 'return after', back)
    from sim import window
    for bg, R in (('ordinary', QUIET), ('shutoff', SHUT)):
        S = starts(R)
        for src in EXT:
            T = np.load(f'{C}/fires/{src}.npz')['T']; names = pd.read_csv(f'{C}/fires/{src}.csv').name
            for f in range(len(T)):
                if (src, f) in REPEATED or names[f].startswith('Glass'): continue
                g = np.random.default_rng(zlib.crc32(f'{bg}|{src}|{f}'.encode())); j0 = idx.get_loc(pd.Timestamp(S[g.integers(len(S))], tz='UTC')); on = A[j0 - DEAD:j0 + 1].any(0); base = A[j0:j0 + H + 1][:, on]; p = XY[on]; u = np.clip(p, 0, G - 1e-3).astype(int); ok = False
                for _ in range(200):
                    M, c = window(T[f], g); a = M[u[:, 0], u[:, 1]]
                    if np.isfinite(a).sum() >= 5: ok = True; break
                if not ok: continue
                k = g.integers(len(off), size=len(p)); arr = np.maximum(a * H + off[k], 0.); h = np.arange(H + 1)[:, None]; W = base & ((h < arr[None]) | (h >= (arr + back[k])[None]))
                for t in (.6, 1.): o = observe(W, base, M, arr, p, int(round(H * t)), H, t, dict(src=src, fire=f, rep=0, tag=bg), u); L += [o] if o else []
    pickle.dump(L, open(C + '/tests_link.pkl', 'wb')); d = pd.DataFrame([l[3] for l in L]); print('link', len(L)); print(d.groupby('tag')[['N', 'inside', 'silent', 'byfire']].mean().round(1))


if __name__ == '__main__':
    if sys.argv[1] == 'build': natural(); link(); sys.exit()
    if sys.argv[1] == 'dev': natural(('gofer',), 'natural_dev', 6); sys.exit()
    from evaluate import load; from sklearn.metrics import average_precision_score as AP; from evaluate import predict
    os.makedirs('results/natural', exist_ok=True)
    for w in ('natural', 'link'):
        L = pickle.load(open(f'{C}/tests_{w}.pkl', 'rb'))
        for f in sys.argv[2:]:
            n, i = load(f'{C}/{f}'); d = score(n, L); d['method'] = i['name']; d['seed'] = i['seed']; d.to_csv(f"results/natural/{w}__{f.replace('/', '-')[:-3]}.csv.gz", index=False); print(w, f, d.groupby(['tag', 'src', 'fire'])[['iou', 'mae']].mean().groupby('tag').mean().round(4).to_dict(), round(d.groupby(['src', 'fire']).iou.mean().mean(), 4), flush=True)
