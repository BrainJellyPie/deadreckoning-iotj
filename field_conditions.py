"""Imperfect information of the operator: wrong entries in the gateway list, lost packets, and an uncertain ignition time."""
import math, numpy as np


def gateway(l, e, g):
    """a share e of the sensors is listed under one of the three nearest other gateways"""
    c = l[0]; p, z, gw = c['p'].astype(float), c['z'].astype(float), c['gw'].copy(); d = np.sqrt(((p[:, None] - z[None]) ** 2).sum(-1)); d[np.arange(len(p)), gw] = np.inf; o = d.argsort(1)[:, :3]; k = g.random(len(p)) < e; gw[k] = o[np.arange(len(p)), g.integers(0, min(3, len(z) - 1), len(p))][k]; return ({**c, 'gw': gw.astype(np.int32)}, *l[1:])


def packets(l, q, g):
    """every packet is lost with probability q; the reporting interval is replaced by the time in which a packet arrives with 95 % probability"""
    c = l[0]; miss = g.geometric(1 - q, len(c['s'])) - 1 if q > 0 else np.zeros(len(c['s'])); s = np.where(c['alive'] > 0, 1., np.maximum(c['s'] - miss * float(c['r']), 0)); m = max(1, math.ceil(math.log(.05) / math.log(q))) if q > 0 else 1; return ({**c, 's': s.astype(np.float32), 'r': np.float32(min(float(c['r']) * m, .2))}, *l[1:])


def ignition(l, e, g):
    """the assumed ignition precedes (e > 0) or follows (e < 0) the true one by a share e of the elapsed time"""
    c = l[0]; f = lambda v: (v + e) / (1 + e); return ({**c, 's': np.where(c['alive'] > 0, 1., np.clip(f(c['s']), 0, 1 - 1e-3)).astype(np.float32), 'r': np.float32(float(c['r']) / (1 + e))}, *l[1:])
