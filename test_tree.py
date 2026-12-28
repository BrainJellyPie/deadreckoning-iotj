"""Exactness of tree.py: messages and causes against brute-force enumeration of every joint hypothesis on a dense time grid. usage: test_tree.py <output .json>"""
import itertools, json, sys, numpy as np, torch
from math import erf
from tree import *
torch.set_default_dtype(torch.float64)


def brute(bs, bg, s, alive, r, lag, lo, lc, rho, q, K, ka, lead, n=40001):
    """sum over (k_g, coverage, k_1..k_N) for every u on a dense grid; O((K+1)^(N+1) 2^N n)"""
    N = len(s); u = (np.arange(n) + .5) / n; e = np.arange(K + 1) / K; ah = lambda v, k: 1. if k == K else float(np.clip((e[k + 1] - v) * K, 0, 1)); Phi = np.vectorize(lambda x: .5 * (1 + erf(x / 2 ** .5)))
    sd = lambda rr: (lag ** 2 + rr ** 2 / 12 + 1e-8) ** .5; ht = lambda v, k, rr: 0. * v if k == K else np.maximum((Phi((v - .8 * lag + rr / 2 - e[k]) / sd(rr)) - Phi((v - .8 * lag + rr / 2 - e[k + 1]) / sd(rr))) * K, 0); R = lambda a: a + (1 - a) * rho
    AH = lambda k: np.ones(n) if k == K else np.clip((e[k + 1] - u) * K, 0, 1); 
    tt = (np.arange(400) + .5) / 400      # early cuts by plain quadrature over the arrival time inside the bin
    ed = [0 * u if k == K else np.mean([np.where(u < a, np.exp(-(a - u).clip(0) / lead) / lead, 0) for a in e[k] + tt / K], 0) for k in range(K + 1)]; ec = [0 * u if k == K else np.mean([np.exp(-(a - u).clip(0) / lead) for a in e[k] + tt / K], 0) for k in range(K + 1)]; e1 = [0. if k == K else 1. for k in range(K + 1)]
    pu = [np.exp(-lc * u) * (lc * (ka * (1 - ec[k]) + (1 - ka) * R(AH(k))) + (1 - ka) * (1 - rho) * ht(u, k, 0.) + ka * ed[k]) for k in range(K + 1)]; pn = [np.exp(-lc) * (ka * (1 - e1[k]) + (1 - ka) * R(ah(1., k))) for k in range(K + 1)]; msg = np.zeros((N, K + 1)); mg = np.zeros(K + 1); cz = np.zeros((N, 3)); Z = 0.
    # per child, arrival bin and coverage: evidence as a function of u, split by cause
    def child(i, k, cov):
        if alive[i]: v = np.exp(-lo) * R(ah(1., k)); return (np.zeros(n) if cov else np.full(n, v)), v, None
        f = np.exp(-lo * s[i]) * (1 - rho) * float(ht(np.array(s[i]), k, r)); w = np.exp(-lo * s[i]) * lo * R(ah(s[i], k)); b = (s[i] <= u) if cov else np.ones(n, bool); g = np.where((s[i] <= u) & (s[i] >= u - r), np.exp(-lo * u) * R(AH(k)) / r, 0) if cov else np.zeros(n); return (f + w) * b + g, f + w, (f * b, g, w * b, f, w)
    T = {(i, k, c): child(i, k, c) for i in range(N) for k in range(K + 1) for c in (0, 1)}
    for ks in itertools.product(range(K + 1), repeat=N):
        for cv in itertools.product((0, 1), repeat=N):
            w = np.prod([bs[i][ks[i]] * (q if cv[i] else 1 - q) for i in range(N)])
            if w == 0: continue
            L = np.ones(n); L0 = 1.
            for i in range(N): a = T[i, ks[i], cv[i]]; L = L * a[0]; L0 *= a[1]
            for kg in range(K + 1):
                v = w * ((L * pu[kg]).mean() + L0 * pn[kg]); mg[kg] += v; z = v * bg[kg]; Z += z
                for i in range(N): msg[i, ks[i]] += z / bs[i][ks[i]]
                for i in range(N):
                    if alive[i]: continue
                    a = T[i, ks[i], cv[i]][2]; rest = np.ones(n); r0 = 1.
                    for j in range(N):
                        if j != i: b = T[j, ks[j], cv[j]]; rest = rest * b[0]; r0 *= b[1]
                    cz[i] += w * bg[kg] * np.array([(rest * a[0] * pu[kg]).mean() + r0 * a[3] * pn[kg], (rest * a[1] * pu[kg]).mean(), (rest * a[2] * pu[kg]).mean() + r0 * a[4] * pn[kg]])
    return msg / Z, mg / Z, cz / np.maximum(cz.sum(1, keepdims=True), 1e-300), np.log(Z)


if __name__ == '__main__':
    K = 4; J = (1, 2, 4, 8, 16); out = {j: [] for j in J}; g = np.random.default_rng(0)
    for c in range(24):
        N = int(g.integers(1, 4)); r = float(g.uniform(.03, .15)); u0 = g.uniform(.2, .9); alive = (g.random(N) < .25).astype(float); s = np.where(g.random(N) < .6, np.clip(u0 - g.uniform(0, r, N), 0, 1), g.uniform(0, .98, N)); s = np.where(alive > 0, 1., s)
        bs = g.dirichlet(np.ones(K + 1), N); bg = g.dirichlet(np.ones(K + 1)); lo, lc, rho, q, lag = g.uniform(.05, 1), g.uniform(.05, 1.5), g.uniform(.02, .4), g.uniform(.4, .98), g.uniform(.01, .05); ka, lead = g.uniform(.05, .8), g.uniform(.03, .15); a, b, z, l = brute(bs, bg, s, alive, r, lag, lo, lc, rho, q, K, ka, lead); n = lambda v: v / v.sum(-1, keepdims=True); d = alive == 0
        t = lambda a: torch.as_tensor(a, dtype=torch.float64); ths = {k: torch.full((N,), v) for k, v in dict(lo=lo, rho=rho, q=q).items()}; thg = {k: torch.full((1,), v) for k, v in dict(lc=lc, rho=rho, ka=ka).items()}
        for j in J:
            S = {k: (v.double() if v.dtype == torch.float32 else v) for k, v in structure(s, alive, np.zeros(N, int), 1, np.array([r]), K, j).items()}; Ls, Lg, cz, lZ, st, _ = tree(t(bs), t(bg)[None], t(s), t(alive), torch.zeros(N, dtype=torch.long), t([r]), t([lag]), ths, thg, S, K, t([lead]))
            out[j].append((np.abs(n(np.exp(Ls.numpy())) - n(a)).max(), np.abs(n(np.exp(Lg.numpy()[0])) - n(b)).max(), np.abs(cz.numpy()[d] - z[d]).max() if d.any() else 0., abs(float(lZ[0]) - l)))
    for j in J: o = np.array(out[j]); print('nodes per interval', j, 'max', np.round(o.max(0), 6), 'median', np.round(np.median(o, 0), 6))
    json.dump(dict(cases=24, columns=['sensor message', 'gateway message', 'cause posterior', 'log evidence'], max={j: np.max(v, 0).tolist() for j, v in out.items()}, median={j: np.median(v, 0).tolist() for j, v in out.items()}), open(sys.argv[1], 'w'))
