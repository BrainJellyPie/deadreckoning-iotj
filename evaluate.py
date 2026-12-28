"""Metrics of the learned models for every test case. usage: evaluate.py <test group> <folder/name_sSEED.pt below $DR_CACHE ...>  ->  $DR_OUT/<group>__<name>_s<seed>.csv.gz"""
import os, pickle, sys, numpy as np, pandas as pd, torch
from scipy.ndimage import binary_erosion, distance_transform_edt as edt
from nets import *
CACHE = os.environ['DR_CACHE']; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 1))); LV = (.25, .5, .75, 1.)


def boundary(a, b):
    """95th percentile and mean symmetric distance between two outlines, in map cells"""
    if not a.any() or not b.any(): return 64., 64.
    e = lambda m: m & ~binary_erosion(m, border_value=1); A, B = e(a), e(b)
    if not A.any() or not B.any(): return 64., 64.
    d = np.r_[edt(~B)[A], edt(~A)[B]]; return np.percentile(d, 95), d.mean()


def metrics(m, T, y):
    t = y <= 1; i = (m & t).sum(); u = (m | t).sum(); h = []
    for v in LV:
        a, b = m & (T <= v) if v < 1 else m, y <= v
        if b.sum() >= 6: h.append((a & b).sum() / (a | b).sum())
    return (i / max(u, 1), np.abs(T.clip(0, 1) - y)[t].mean() if t.any() else np.nan, np.mean(h) if h else np.nan, *(boundary(m, t) if t.any() else (np.nan, np.nan)), m.sum() / G ** 2, t.sum() / G ** 2)


OUT = os.environ.get('DR_OUT', 'results/v5'); PD = CACHE + '/pred5'
COLS = ['iou', 'mae', 'hist', 'hd95', 'asd', 'area', 'true_area', 'brier', 'nll', 'crps']


@torch.no_grad()
def predict(net, L, bs=40):
    o = []
    for i in range(0, len(L), bs):
        q = L[i:i + bs]; b = collate([l[0] for l in q], [l[1] for l in q], [l[2] for l in q]); l = net(b); p, T, P = readout(l); k = bins(b['y']); nll = -torch.log(P.gather(1, k[:, None])[:, 0].clamp_min(1e-7)).mean((1, 2)); Fc = torch.cumsum(P, 1)[:, :K]; st = (torch.arange(K)[None, :, None, None] >= k[:, None]).float(); crps = ((Fc - st) ** 2).mean(1).mean((1, 2))
        x = dict(p=p.numpy(), T=T.numpy(), nll=nll.numpy(), crps=crps.numpy())
        if isinstance(net, DeadReckoning) and net.exact: a = net.aux; cs = b['cs'].numpy(); x['cause'] = [a['cause'].numpy()[cs == j] for j in range(len(q))]; x['th'] = np.stack([a['th'][k].numpy() for k in ('lo', 'lc', 'rho', 'q')], 1)
        o.append(x)
    R = {k: np.concatenate([x[k] for x in o]) for k in ('p', 'T', 'nll', 'crps')}
    if 'cause' in o[0]: R['cause'] = [c for x in o for c in x['cause']]; R['th'] = np.concatenate([x['th'] for x in o])
    return R


def load(f):
    d = torch.load(f, weights_only=True); n = VARIANTS[d['name']](); n.load_state_dict(d['state'])
    return n.eval(), d


if __name__ == '__main__':
    w = sys.argv[1]; L = pickle.load(open(f'{CACHE}/tests_{w}.pkl', 'rb')); os.makedirs(OUT, exist_ok=True); os.makedirs(PD, exist_ok=True); meta = pd.DataFrame([l[3] for l in L]); Y = [l[2] for l in L]
    for f in sys.argv[2:]:
        n, i = load(f'{CACHE}/{f}'); R = predict(n, L); mk, x = decode(R['p']); d = meta.copy(); d[COLS[:7]] = [metrics(mk[j], R['T'][j], Y[j]) for j in range(len(L))]
        d['brier'] = [((R['p'][j] - (Y[j] <= 1)) ** 2).mean() for j in range(len(L))]; d['nll'] = R['nll']; d['crps'] = R['crps']; d['method'] = i['name']; d['seed'] = i['seed']; nm = f"{w}__{i['name']}_s{i['seed']}"; d.to_csv(f'{OUT}/{nm}.csv.gz', index=False)
        if 'th' in R: np.savez_compressed(f'{PD}/{nm}.npz', th=R['th'])      # estimated failure rates of every incident
        print(nm, len(L), 'cases', d[['iou', 'mae']].mean().round(4).to_dict(), flush=True)
