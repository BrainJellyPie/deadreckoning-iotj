"""The same fire must not be counted twice. PT-FireSprd keeps revised versions of three fires and lists one fire twice, and one Portuguese fire is also in FireSpread_MedEU.
The latest version is kept, and the Portuguese record (more time steps) is kept over the European one. Run this file to see the evidence: it compares all outlines at true scale after aligning centroids."""
import pandas as pd, numpy as np, os; from scipy.ndimage import affine_transform
REPEATED = {('pt', 54): 'CarrazedaAnsiaes_07072022, revised as v3', ('pt', 55): 'Murca_17072022, revised as v2', ('pt', 56): 'VilaReal_21082022, revised as v2', ('pt', 63): 'Nelas_23082023, listed twice', ('medeu', 17): 'EFFIS 205023, the Carrazeda fire of July 2022'}


def distinct(d):
    """rows of a result table whose fire is not a repeated record"""
    return d[[(s, int(f)) not in REPEATED for s, f in zip(d.src, d.fire)]].reset_index(drop=True) if 'fire' in d else d


def norm(T, side, R=24., n=128):
    m = np.isfinite(T) & (T < 1e6)
    if not m.any(): return None
    px = side / m.shape[0]; y, x = np.nonzero(m); s = R / n / px; return affine_transform(m.astype(float), np.diag([s, s]), offset=(y.mean() - s * n / 2, x.mean() - s * n / 2), order=1, output_shape=(n, n)) > .5


if __name__ == '__main__':
    C = os.environ['DR_CACHE'] + '/fires/'; I = {s: (np.load(C + s + '.npz')['T'], pd.read_csv(C + s + '.csv')) for s in ('pt', 'medeu', 'feds', 'gofer')}; [print(k, I[k[0]][1].name[k[1]], '|', v) for k, v in REPEATED.items()]
    N = {s: [norm(t, w) for t, w in zip(T, d.side)] for s, (T, d) in I.items()}; print({s: (len(v), float(np.nanmax(I[s][0][np.isfinite(I[s][0])]))) for s, v in N.items()}); d = I['pt'][1]; print(d[d.name.duplicated(keep=False)].to_string())
    for a, b in (('pt', 'medeu'), ('pt', 'pt'), ('feds', 'feds'), ('medeu', 'medeu'), ('feds', 'gofer')):
        r = [(float((p & q).sum() / (p | q).sum()), I[a][1].name[i], I[b][1].name[j], round(I[a][1].km2[i], 1), round(I[b][1].km2[j], 1)) for i, p in enumerate(N[a]) for j, q in enumerate(N[b]) if (a != b or j > i) and p is not None and q is not None and min(p.sum(), q.sum()) > 30]; r.sort(reverse=True); print(a, b, len(r), 'pairs; most similar:', [(round(x[0], 2), *x[1:]) for x in r[:5]])
