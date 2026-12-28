"""Glass fire, map after 48 h: data of fig2_real.py. usage: figs/prep_glass.py  ->  figs/glass.npy"""
import os, pickle, numpy as np
C = os.environ['DR_CACHE']; Z = np.load(C + '/real_raw.npz'); L, K = pickle.load(open(C + '/glass5.pkl', 'rb')); hours = [int(l[3]['t']) for l in L]; j = hours.index(48); G = [{**l[0], 'y': l[2]} for l in L]; f = lambda k: dict(M=K[k, 0]['M'][j], T=K[k, 0]['T'][j], cause=None if K[k, 0]['cause'] is None else K[k, 0]['cause'][j])
c = G[j]; g = np.arange(64) + .5; Q = np.stack(np.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2); D = ((Q[:, None] - c['p'][None]) ** 2).sum(-1).argmin(1); naive = dict(M=(c['alive'][D] == 0).reshape(64, 64), T=c['s'][D].reshape(64, 64), cause=None)
np.save('figs/glass.npy', np.array(dict(A=Z['A'], T=Z['T'], hours=hours, glass=G, show=j, proposed=f('proposed'), convcnp=f('convcnp'), naive=naive), dtype=object), allow_pickle=True)
