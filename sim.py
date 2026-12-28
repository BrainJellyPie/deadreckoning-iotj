"""Synthetic wildfires (training) and the silence process (training and evaluation).

A sensor falls silent because (0) the fire reached it, (1) its gateway was lost, or (2) it failed on its own. The operator
sees positions, the sensor-gateway association, and the time of the last packet of every silent sensor. Nothing else.
"""
import ctypes, os, subprocess, tempfile
import numpy as np
from scipy.ndimage import gaussian_filter as gf, distance_transform_edt as edt
G = 64; HERE = os.path.dirname(os.path.abspath(__file__)); _so = os.path.join(os.environ.get('DR_BUILD', tempfile.gettempdir()), 'dr_core.so')
if not os.path.exists(_so) or os.path.getmtime(_so) < os.path.getmtime(HERE + '/core.c'): subprocess.check_call(['gcc', '-O3', '-march=native', '-ffast-math', '-shared', '-fPIC', '-o', _so + str(os.getpid()), HERE + '/core.c', '-lm']); os.replace(_so + str(os.getpid()), _so)
C = ctypes.CDLL(_so); fp = np.ctypeslib.ndpointer(np.float32, flags='C'); ip = np.ctypeslib.ndpointer(np.int32, flags='C')
C.spread.argtypes = [ctypes.c_int, fp, ctypes.c_float, ctypes.c_float, fp]; C.spread.restype = None


def spread(R, e, th, src):
    D = np.where(src, 0, np.inf).astype(np.float32); D[~np.isfinite(D)] = 1e30; C.spread(G, R.astype(np.float32), e, th, D); return D


def snapshots(T, k):
    """what a satellite record does to a fire: k snapshots, distance-interpolated arrival in between"""
    e = np.sort(np.random.default_rng(int(T[np.isfinite(T)].sum() * 1e3) % 2**32).uniform(0, 1, k - 1)); e = np.r_[e, 1.]; C_ = np.full_like(T, np.inf); prev = np.zeros(T.shape, bool); t0 = 0.
    for t in e:
        now = T <= t; new = now & ~prev
        if not new.any(): t0 = t if prev.any() else t0; continue
        dn = edt(np.pad(now, 1))[1:-1, 1:-1]; f = edt(~prev) / (edt(~prev) + dn) if prev.any() else 1 - dn / (dn.max() + 1e-9); C_[new] = (t0 + (t - t0) * f)[new]; prev = now; t0 = t
    return C_


def fire(g):
    """burn periods with their own wind, separated by quiet hours; multi-scale fuel, barriers, spotting. returns arrival time in [0,1], inf = never burns"""
    n = lambda a: (a - a.mean()) / a.std()
    while True:
        f = n(gf(g.standard_normal((G, G)), g.uniform(1., 3))) * g.uniform(0, .6) + n(gf(g.standard_normal((G, G)), g.uniform(4, 12))) * g.uniform(.2, 1.1); R = np.exp(f)
        R[n(gf(g.standard_normal((G, G)), g.uniform(1.5, 5))) > g.uniform(1., 2.6)] *= g.uniform(.01, .1)
        for _ in range(g.integers(0, 4)):      # rivers, roads, ridges
            a = g.uniform(0, np.pi); y, x = np.mgrid[0:G, 0:G]; q = (x - g.uniform(0, G)) * np.sin(a) - (y - g.uniform(0, G)) * np.cos(a) + g.uniform(0, 5) * np.sin(np.linspace(0, g.uniform(3, 12), G))[:, None]; R[(np.abs(q) < .8) & (g.random((G, G)) > .1)] *= g.uniform(.02, .3)
        src = np.zeros((G, G), bool); c = g.integers(8, G - 8, 2)
        for j in range(int(g.choice([1, 1, 1, 2, 3, 5]))): z = np.clip(c + (g.normal(0, 8, 2).astype(int) if j else 0), 3, G - 4); src[z[0], z[1]] = True
        T = np.where(src, 0., np.inf); K = int(g.integers(2, 11)); share = g.dirichlet(np.full(K, g.uniform(.5, 2.))); total = np.exp(g.uniform(np.log(.03), np.log(.4))) * G * G
        t0 = np.sort(np.r_[0, g.uniform(0, .95, K - 1)]); gap = np.diff(np.r_[t0, 1.]); dur = np.clip(gap * g.uniform(.15, 1.05, K), .004, None); th = g.uniform(0, 2 * np.pi); done = 0.; e0 = g.uniform(.35, .95); turn = g.uniform(.1, .9)
        for j in range(K):
            th += g.normal(0, turn); wind = np.clip(e0 + g.normal(0, .15), .05, .96); D = spread(R, wind, th + g.normal(0, .1), np.isfinite(T)); done += share[j] * total; new = np.isinf(T); m = int(np.clip(done - (~new).sum(), 0, new.sum() - 1))
            if m < 1: continue
            q = np.sort(D[new])[m - 1]; b = new & (D <= q); T[b] = np.minimum(t0[j] + dur[j] * (D[b] / max(q, 1e-9)) ** g.uniform(.6, 1.5), 1)
            if g.random() < .15 and j < K - 1:      # ember lands ahead of the front
                z = np.argwhere(b)[g.integers(b.sum())] + (g.uniform(4, 16) * np.array([np.sin(th), np.cos(th)])).astype(int)
                if (z >= 1).all() and (z < G - 1).all() and np.isinf(T[z[0], z[1]]): T[z[0], z[1]] = min(1, t0[j] + dur[j])
        T = T - T.min()
        if np.isfinite(T).sum() < 30 or not T[np.isfinite(T)].max() > .05: continue
        T /= T[np.isfinite(T)].max(); return snapshots(T, int(g.integers(5, 40))) if g.random() < .5 else T


NOMINAL = dict(out=.3, fail=.12, shield=.1, q=1., r=.004, lag=.008, pre=0., lead=.05, feeder=0., proxy=False)


def rates(g):
    """broad prior over failure statistics used for training"""
    if os.environ.get('DR_PLAIN'): return dict(out=g.uniform(0, .8), fail=g.uniform(0, .4), shield=g.uniform(0, .35), q=1. if g.random() < .5 else g.uniform(.4, 1.), r=np.exp(g.uniform(np.log(.002), np.log(.02))), lag=np.exp(g.uniform(np.log(.003), np.log(.02))), proxy=g.random() < .25)      # neither early nor joint cuts
    return dict(out=g.uniform(0, .8), fail=g.uniform(0, .4), shield=g.uniform(0, .35), q=1. if g.random() < .5 else g.uniform(.4, 1.), r=np.exp(g.uniform(np.log(.002), np.log(.02))), lag=np.exp(g.uniform(np.log(.003), np.log(.02))), pre=0. if g.random() < .5 else g.uniform(0, .9), lead=np.exp(g.uniform(np.log(.02), np.log(.12))), feeder=0. if g.random() < .5 else g.uniform(0, 1), proxy=g.random() < .25)


def place(N, g, clustered):
    if not clustered: return g.uniform(0, G, (N, 2))
    k = int(g.integers(3, 12)); c = g.uniform(4, G - 4, (k, 2)); p = c[g.choice(k, N, p=g.dirichlet(np.ones(k)))] + g.normal(0, 1, (N, 2)) * g.uniform(2, 8); u = g.random(N) < g.uniform(.1, .5); p[u] = g.uniform(0, G, (u.sum(), 2)); return np.where((p < 0) | (p >= G), g.uniform(0, G, (N, 2)), p)


def silence(T, t, N, g, out, fail, shield, q, r, lag, pre=0., lead=.05, feeder=0., proxy=False, clustered=False, gw_per=10):
    """T in [0,1] (inf = never), map time t. All returned times are divided by t. cause: 0 fire, 1 gateway, 2 own failure, -1 alive.
    pre: probability that a gateway within a few cells of the fire is cut ahead of the front, by lead on average; feeder: share of cuts that take the
    two nearest gateways with them; proxy: the operator does not know the true association and groups the sensors by location"""
    p = place(N, g, clustered); M = max(4, N // gw_per); z = g.uniform(0, G, (M, 2)) if not clustered else np.clip(p[g.choice(N, M, replace=False)] + g.normal(0, 1.5, (M, 2)), 0, G - 1e-3)
    gw = ((p[:, None] - z[None]) ** 2).sum(-1).argmin(1); at = lambda a: T[a[:, 0].astype(int), a[:, 1].astype(int)]; j = lambda n: np.abs(g.normal(0, lag, n))
    tq = at(z) + j(M); tq[g.random(M) < shield] = np.inf; cut = np.where(g.random(M) < out, g.uniform(0, 1, M), np.inf)
    if pre and np.isfinite(T).any():
        b = np.argwhere(np.isfinite(T)); d = np.sqrt(((z[:, None] - b[None] - .5) ** 2).sum(-1)); n = d.argmin(1); k = (d.min(1) <= g.uniform(1, 10)) & (g.random(M) < pre); cut[k] = np.minimum(cut[k], np.maximum(T[b[n[k], 0], b[n[k], 1]] - g.exponential(lead, k.sum()), 0))
    if feeder:
        for m in np.where(np.isfinite(cut) & (g.random(M) < feeder))[0]: k = ((z - z[m]) ** 2).sum(1).argsort()[1:3]; cut[k] = np.minimum(cut[k], cut[m] + g.uniform(0, r / 2, 2))
    ug = np.minimum(tq, cut); own = np.where(g.random(N) < fail, g.uniform(0, 1, N), np.inf); hit = at(p) + j(N); hit[g.random(N) < shield] = np.inf; cov = g.random(N) < q
    E = np.stack([hit, np.where(cov, ug[gw], np.inf), own]); c = E.argmin(0); d = E.min(0); s = np.maximum(d - g.uniform(0, r, N), 0); dead = (d <= t) & (s <= t); s = np.where(dead, s, t)
    if proxy: z = p[g.choice(N, M, replace=False)] + g.normal(0, .5, (M, 2)); z = np.clip(z, 0, G - 1e-3); gw = ((p[:, None] - z[None]) ** 2).sum(-1).argmin(1); tq = np.full(M, np.inf); cut = np.full(M, np.inf); ug = np.full(M, np.inf)
    return dict(p=p.astype(np.float32), gw=gw.astype(np.int32), z=z.astype(np.float32), s=(s / t).astype(np.float32), alive=(~dead).astype(np.float32), r=np.float32(min(r / t, .2)), cause=np.where(dead, c, -1).astype(np.int8), gfire=(tq < cut), ug=(ug / t).astype(np.float32))


def window(T256, g, c=None):
    """random crop around a real fire so that its extent and position carry no hint. 256 x 256 raster over the bounding square -> 64 x 64 window"""
    c = g.uniform(1.2, 2.4) if c is None else c; f = np.isfinite(T256); w = np.where(f.any(0))[0]; h = np.where(f.any(1))[0]; o = []
    for lo, hi in ((h[0], h[-1] + 1), (w[0], w[-1] + 1)): W = 256 * c; a, b = hi - W, lo; o.append(g.uniform(a, b) if a < b else (a + b) / 2)
    k = (np.arange(G) + .5) * 256 * c / G; y = np.floor(o[0] + k).astype(int); x = np.floor(o[1] + k).astype(int); out = np.full((G, G), np.inf, np.float32); iy = (y >= 0) & (y < 256); ix = (x >= 0) & (x < 256); out[np.ix_(iy, ix)] = T256[np.ix_(y[iy], x[ix])]
    return out / T256[f].max(), c
