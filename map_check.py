"""Comparison of the gateway list with the silences, applied before the inference. A sensor that outlasts the joint loss of its gateway, or that stops together
with the joint loss of another gateway nearby, is moved to the gateway that fits. usage: map_check.py  (prints the share of wrong entries before and after the comparison)"""
import numpy as np


def check(c, least=3, share=.5):
    p, z, gw, s, al, r = c['p'].astype(float), c['z'].astype(float), c['gw'].copy(), c['s'].astype(float), c['alive'], float(c['r']) * 1.0001; M = len(z); u = np.full(M, np.inf)
    for g in range(M):      # time of a joint loss: at least `least` sensors and a share of the group stop within one reporting interval
        k = np.where((gw == g) & (al == 0))[0]; n = (gw == g).sum()
        if len(k) < least: continue
        t = np.sort(s[k]); m = np.array([((t >= a) & (t <= a + r)).sum() for a in t]); j = m.argmax()
        if m[j] >= max(least, share * n): u[g] = t[j]
    d = np.sqrt(((p[:, None] - z[None]) ** 2).sum(-1)); new = gw.copy()
    for i in range(len(p)):
        g = gw[i]; late = np.isfinite(u[g]) and (al[i] > 0 or s[i] > u[g] + r); joint = np.isfinite(u[g]) and al[i] == 0 and u[g] <= s[i] <= u[g] + r
        if joint: continue
        o = [h for h in d[i].argsort()[:4] if h != g][:3]; fit = [h for h in o if al[i] == 0 and np.isfinite(u[h]) and u[h] <= s[i] <= u[h] + r]
        if fit: new[i] = fit[0]
        elif late: w = [h for h in o if not np.isfinite(u[h]) or (al[i] == 0 and s[i] < u[h])]; new[i] = w[0] if w else g
    return {**c, 'gw': new.astype(np.int32)}


if __name__ == '__main__':
    from field_conditions import gateway
    from make_tests import grid, subset, EXT
    D = grid(EXT, (120,), (.6, 1.), 'assoc', subset(140), 1, proxy=False); wrong = lambda Q: float(np.mean([(a[0]['gw'] != b[0]['gw']).mean() for a, b in zip(Q, D)]))
    for e in (0., .1, .2, .3): g = np.random.default_rng(5); Q = [gateway(l, e, g) for l in D]; print('share of entries drawn as wrong', e, '| wrong as listed %.4f' % wrong(Q), '| wrong after the comparison %.4f' % wrong([(check(l[0]), *l[1:]) for l in Q]))
