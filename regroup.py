"""Association recovery for networks whose gateway or feeder map is unknown: sensors that fall silent within one reporting interval of a
neighbour form an event group; all other sensors are grouped by location."""
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sim import G


def regroup(c, reach=.8, least=3, slack=1.):
    p, s, al, r = c['p'].astype(float), c['s'], c['alive'], float(c['r']); N = len(p); R = reach * G / np.sqrt(max(4, N // 10)); D = np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1)); nn = np.sort(D + np.eye(N) * 99, 1)[:, 0]; k = (al == 0)
    A = (D <= R) & (np.abs(s[:, None] - s[None]) <= slack * r) & k[:, None] & k[None]; m, l = connected_components(csr_matrix(A), directed=False); size = np.bincount(l, minlength=m); ev = k & (size[l] >= least); gw = np.full(N, -1); u = np.unique(l[ev]); z = []
    for i, q in enumerate(u): gw[ev & (l == q)] = i; z.append(p[ev & (l == q)].mean(0))
    rest = np.where(gw < 0)[0]
    if len(rest): M = max(2, len(rest) // 10); M = min(M, len(rest)); w, a = kmeans2(p[rest], M, minit='++', seed=0); gw[rest] = a + len(u); z += list(w)
    z = np.array(z); return {**c, 'gw': gw.astype(np.int32), 'z': np.clip(z, 0, G - 1e-3).astype(np.float32)}
