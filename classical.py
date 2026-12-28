"""Methods without training. Each returns a burnt map and an arrival map on the 64 x 64 grid. `gate` removes groups of sensors that stopped together on one gateway.
usage: classical.py <test set> <worker> <workers>"""
import os, pickle, sys, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from scipy.spatial import ConvexHull, Delaunay
from sklearn.cluster import DBSCAN
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as CK
from sklearn.svm import SVC
from evaluate import metrics, COLS, CACHE, OUT
from sim import G
QQ = np.stack([a.ravel() for a in np.mgrid[0:G, 0:G] + .5], 1); M_ = lambda v: np.asarray(v).reshape(G, G)


def gate(c):
    """drops every silent sensor that stopped within one reporting interval of another sensor of its gateway group"""
    k = np.ones(len(c['s']), bool)
    for g in np.unique(c['gw']):
        i = np.where((c['gw'] == g) & (c['alive'] == 0))[0]
        if len(i) < 2: continue
        s = c['s'][i]; n = (np.abs(s[:, None] - s[None]) <= c['r']).sum(1); k[i[n >= 2]] = False
    return k


def outage_clusters(p, sil, S):
    """space-time clustering of outages with hulls, after US patent 10345484 (tornado tracking from smart-meter outages)"""
    m = np.zeros(G * G, bool); T = np.full(G * G, 1.)
    if sil.sum() >= 4:
        q = np.c_[p[sil] / 9., S[sil] / .25]; lab = DBSCAN(1., min_samples=4).fit_predict(q)
        for k in range(lab.max() + 1):
            a = p[sil][lab == k]
            try: m |= Delaunay(a[ConvexHull(a).vertices]).find_simplex(QQ) >= 0
            except Exception: pass
    if sil.any(): T = S[sil][((QQ[:, None] - p[sil][None]) ** 2).sum(-1).argmin(1)]
    return M_(m), M_(T)


def knn(p, sil, S): D = np.sqrt(((QQ[:, None] - p[None]) ** 2).sum(-1)); o = D.argsort(1)[:, :7]; w = 1 / (np.take_along_axis(D, o, 1) + .5) ** 2; w /= w.sum(1, keepdims=True); return M_((w * sil[o]).sum(1)) > .5, M_((w * S[o]).sum(1))


def gpc(p, sil, S): gp = GaussianProcessRegressor(CK(.2) * RBF(8., (3, 30)) + WhiteKernel(.05), normalize_y=True, random_state=0).fit(p, S); return M_(GaussianProcessClassifier(CK(4., 'fixed') * RBF(5., 'fixed'), random_state=0).fit(p, sil).predict(QQ)).astype(bool), M_(gp.predict(QQ))


def svm(p, sil, s):
    """support vector machine in space and time, after Farguell et al. (2021)"""
    P3 = np.r_[np.c_[p, np.maximum(s - .06, 0) * 20], np.c_[p[sil], np.minimum(s[sil] + .06, 1.2) * 20], np.c_[p[sil], np.full(sil.sum(), 24.)]]; y3 = np.r_[np.zeros(len(p)), np.ones(2 * sil.sum())]; sv = SVC(C=3., gamma=.02).fit(P3, y3); lv = np.linspace(0, 1, 11); f = np.stack([sv.decision_function(np.c_[QQ, np.full(len(QQ), a * 20)]) > 0 for a in lv]); return M_(f[-1]), M_(np.where(f.any(0), lv[f.argmax(0)], 1.))


os.makedirs(OUT, exist_ok=True); w, i, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); L = pickle.load(open(f'{CACHE}/tests_{w}.pkl', 'rb')); rows = []; t0 = time.time()
for j in range(i, len(L), n):
    c, t, y, m = L[j]; k = gate(c); none = (np.zeros((G, G), bool), np.full((G, G), .5)); a = lambda q: (c['p'][q].astype(float), c['alive'][q] == 0, np.where(c['alive'][q] == 0, c['s'][q], 1.6).astype(float)); f, u = a(k), a(np.ones(len(k), bool)); R = {}
    R['kNN + gateway filter'] = knn(*f) if len(f[0]) >= 7 else none; R['GP classifier + gateway filter'] = gpc(*f) if f[1].any() and not f[1].all() else none; R['SVM'] = svm(u[0], u[1], c['s'].astype(float)) if u[1].any() else none; R['Outage clusters'] = outage_clusters(*u)
    for q, (b, T) in R.items(): rows.append({**m, **dict(zip(COLS[:7], metrics(np.asarray(b, bool), np.clip(T, 0, 1).astype(np.float32), y))), 'method': q, 'seed': 0})
d = pd.DataFrame(rows); d.to_csv(f'{OUT}/{w}__classical{i}_s0.csv.gz', index=False); print(w, i, round(time.time() - t0), d.groupby('method')[['iou', 'mae']].mean().round(4).T.to_dict(), flush=True)
