"""An older perimeter from a satellite or an aircraft combined with the silences. The perimeter states for every location whether it had burnt by the time of the overpass.
The map belief of every method is conditioned on this statement.
usage: perimeter.py <test set> <folder/name_sSEED.pt ...>"""
import os, pickle, sys, numpy as np, pandas as pd, torch, torch.nn.functional as F
from evaluate import load, decode, metrics, COLS, CACHE
from nets import collate, readout, K, G
from repeats import distinct
SH = (.5, .7, .85)      # time of the overpass as a share of the elapsed time


def condition(P, y, a):
    """P: probabilities of the arrival intervals (n, K + 1, G, G), y: true arrival (perimeter known at time a only)"""
    e = torch.arange(K) / K; f = ((a - e) * K).clamp(0, 1); old = (y <= a)[:, None]; w = torch.cat([f, torch.zeros(1)])[None, :, None, None]; Q = torch.where(old, P * w, P * (1 - w)); Q = Q + 1e-9 * torch.where(old, w, 1 - w); return Q / Q.sum(1, keepdim=True)


def read(P):
    b = 1 - P[:, K]; c = torch.cumsum(P[:, :K], 1) / b[:, None].clamp_min(1e-9); j = (c < .5).sum(1, keepdim=True).clamp(max=K - 1); lo = torch.where(j > 0, c.gather(1, (j - 1).clamp_min(0)), torch.zeros_like(b)[:, None]); hi = c.gather(1, j); return b, ((j + ((.5 - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)) / K)[:, 0]


w = sys.argv[1]; L = pickle.load(open(f'{CACHE}/tests_{w}.pkl', 'rb')); L = [l for l in L if l[3]['t'] == 1.] if w == 'background' else [l for l in L if l[3]['t'] == 1. and l[3]['N'] == 120]; os.makedirs('results/perimeter', exist_ok=True); rows = []
for a in SH:
    for l in L: m = l[2] <= a; rows.append({**l[3], **dict(zip(COLS[:7], metrics(m, np.clip(l[2], 0, 1), l[2]))), 'share': a, 'method': 'perimeter', 'seed': 0})
for f in sys.argv[2:]:
    n, i = load(f'{CACHE}/{f}')
    for s in range(0, len(L), 40):
        q = L[s:s + 40]; b = collate([l[0] for l in q], [l[1] for l in q], [l[2] for l in q])
        with torch.no_grad(): P = torch.softmax(F.interpolate(n(b), size=(G, G), mode='bilinear'), 1)
        for a in (0., *SH):
            Q = condition(P, b['y'], a) if a else P; p, T = read(Q); m, x = decode(p.numpy())
            for j, l in enumerate(q): rows.append({**l[3], **dict(zip(COLS[:7], metrics(m[j], T[j].numpy(), l[2]))), 'share': a, 'method': i['name'], 'seed': i['seed']})
    print(f, flush=True)
d = distinct(pd.DataFrame(rows)); d.to_csv(f'results/perimeter/{w}.csv.gz', index=False); print(d.groupby(['method', 'share', 'src', 'fire']).iou.mean().groupby(['method', 'share']).mean().unstack().round(4).to_string())
