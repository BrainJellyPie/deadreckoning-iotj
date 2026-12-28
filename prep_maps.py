"""Cases shown in the figure of reconstructions, simulated outages: median difference in IoU between Dead Reckoning and ConvCNP, measured outages: fixed quantiles of the IoU of Dead Reckoning, with the maps of two networks. usage: prep_maps.py  ->  figs/maps.npy"""
import glob, os, pickle, numpy as np, pandas as pd
from evaluate import load, predict, decode, CACHE; from repeats import distinct
def pick(L, D, E, qs, cond):
    k = ['src', 'fire', 'rep', 'N', 't', 'tag']; d = D[cond(D)].set_index(k).iou.sub(E[cond(E)].set_index(k).iou).reset_index().sort_values('iou').reset_index(drop=True); o = []
    for q in qs: r = d.iloc[int(round(q * (len(d) - 1)))]; j = [i for i, l in enumerate(L) if (l[3]['src'], l[3]['fire'], l[3]['rep'], l[3]['N'], l[3]['t']) == (r.src, r.fire, r.rep, r.N, r.t) and (l[3]['tag'] == r.tag or pd.isna(r.tag) or r.tag == '')]; o.append((L[j[0]], r.iou))
    return o
def level(L, D, qs, cond):
    d = D[cond(D)].groupby(['src', 'fire', 'rep', 'N', 't', 'tag'], dropna=False).iou.mean().reset_index().sort_values('iou').reset_index(drop=True); o = []
    for q in qs: r = d.iloc[int(round(q * (len(d) - 1)))]; j = [i for i, l in enumerate(L) if (l[3]['src'], l[3]['fire'], l[3]['rep'], l[3]['N'], l[3]['t'], l[3]['tag']) == (r.src, r.fire, r.rep, r.N, r.t, r.tag)]; o.append((L[j[0]], r.iou))
    return o
M = pickle.load(open(CACHE + '/tests_main.pkl', 'rb')); N = pickle.load(open(CACHE + '/tests_new.pkl', 'rb')); B = pickle.load(open(CACHE + '/tests_background.pkl', 'rb')); rd = lambda p: distinct(pd.concat([pd.read_csv(f) for f in glob.glob(p)])).fillna({'tag': ''}); m, n, b = rd('results/v5/main__proposed_s0*.gz'), rd('results/v5/new__proposed_s0*.gz'), rd('results/background/background__nets3-proposed_s0*.gz'); m2, n2, b2 = rd('results/v5/main__convcnp_s0*.gz'), rd('results/v5/new__convcnp_s0*.gz'), rd('results/background/background__nets3-convcnp_s0*.gz'); P = []
for L, D, E, s in ((M, m, m2, 'pt'), (M, m, m2, 'feds'), (M, m, m2, 'medeu'), (N, n, n2, 'feds_new')): P += [(*x, 'sim') for x in pick(L, D, E, (.5,), lambda d: (d.src == s) & (d.N == 240) & (d.t == 1))]
b = rd('results/background/background__nets3-proposed_s*.gz'); P += [(*x, 'real') for x in level(B, b, (.9, .75, .5, .25, .1), lambda d: d.t == 1)]; out = [dict(p=l[0]['p'], alive=l[0]['alive'], s=l[0]['s'], y=l[2], src=l[3]['src'], tag=l[3]['tag'], kind=k, i=j, iou=q) for j, (l, q, k) in enumerate(P)]
for k in ('proposed', 'convcnp'):
    net, i = load(f'{CACHE}/nets3/{k}_s0.pt'); R = predict(net, [x[0] for x in P]); mk, x = decode(R['p'])
    for j, o in enumerate(out): o[k] = (mk[j], R['T'][j].astype(np.float32)); o.update(cause=R['cause'][j]) if 'cause' in R else None
np.save('figs/maps.npy', np.array(dict(cases=out), dtype=object), allow_pickle=True)
for o in out: t = o['y'] <= 1; print(o['src'], o['tag'], o['kind'], round(o['iou'], 3), [round((o[k][0] & t).sum() / (o[k][0] | t).sum(), 3) for k in ('proposed', 'convcnp')])
