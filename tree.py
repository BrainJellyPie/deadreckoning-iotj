"""Exact inference on the gateway trees.

Unknown: arrival bin k of the fire at every sensor and gateway (K bins over the observation window [0,1], bin K = not yet).
A gateway may be lost once, at time u, because the fire reached it, because the area ahead of the front was cut off
(probability ka), or because its power or backhaul was cut for another reason (rate lc). A covered sensor
(probability q) dies with it. Sensors also die from the fire (unless it spares them, probability rho) or on their own (rate lo).
The last packet is heard up to one reporting interval r before death. Given beliefs b(k) at the sites, each gateway with its
sensors is a tree, so summing over u, over the arrival bins of all the other sensors, over coverage and over causes is exact.
The likelihood is piecewise constant in u between {s_i, s_i + r, bin edges}; `build` in core.c lists these intervals.
"""
import ctypes, numpy as np, torch, torch.nn.functional as F
from sim import C as LIB, fp, ip
LIB.build.argtypes = [ctypes.c_int, ip, ip, fp, fp, fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, fp, fp, ip, ip, ip, ip]; LIB.build.restype = ctypes.c_int
EPS = 1e-12; NORMALIZE = False; TOTAL = []      # NORMALIZE: every arrival interval of the gateway loss density is divided by its total probability, which is kept in TOTAL (norm_check.py)


def structure(s, alive, gid, Ng, r, K, sub=1, last=None):
    """interval and pair lists of a flattened batch (numpy in, torch out). last: time after which a reporting sensor is unobserved (1 = end of the window)"""
    dead = torch.from_numpy(alive == 0)
    if last is not None: s, alive = np.where(alive > 0, last, s).astype(np.float32), np.where((alive > 0) & (last >= 1), 1., 0.).astype(np.float32)
    o = np.argsort(gid, kind='stable').astype(np.int32); off = np.r_[0, np.cumsum(np.bincount(gid, minlength=Ng))].astype(np.int32); nc = np.diff(off); ns = np.bincount(gid, weights=1 - alive, minlength=Ng)
    mm = int((2 * ns + K + 2).sum()) * sub + 8; mp = int((nc * (2 * ns + K + 2)).sum()) * sub + 8; u = np.empty(mm, np.float32); du = np.empty(mm, np.float32); mg = np.empty(mm, np.int32); pm = np.empty(mp, np.int32); ps = np.empty(mp, np.int32); n = np.zeros(1, np.int32)
    m = LIB.build(Ng, off, o, s.astype(np.float32), alive.astype(np.float32), r.astype(np.float32), K, sub, mm, mp, u, du, mg, pm, ps, n); assert m >= 0; p = int(n[0]); t = lambda a: torch.from_numpy(a.copy())
    S = dict(u=t(u[:m]), du=t(du[:m]), mg=t(mg[:m]).long(), pm=t(pm[:p]).long(), ps=t(ps[:p]).long()); sp, up, rp = torch.from_numpy(s.astype(np.float32))[S['ps']], S['u'][S['pm']], torch.from_numpy(r.astype(np.float32))[S['mg'][S['pm']]]
    S['before'] = (sp <= up).float(); S['sync'] = torch.nonzero((sp <= up) & (sp >= up - rp) & dead[S['ps']])[:, 0]; return S


def ahead(u, K):
    """share of arrival bin k that lies after time u"""
    e = torch.arange(1, K + 1, dtype=u.dtype) / K; return torch.cat([((e[None] - u[:, None]) * K).clamp(0, 1), torch.ones_like(u)[:, None]], 1)


def hit(s, r, lag, K):
    """density of a fire-caused last packet at s when the front arrives inside bin k"""
    e = torch.arange(0, K + 1, dtype=s.dtype) / K; sd = torch.sqrt(lag ** 2 + r ** 2 / 12 + 1e-8)[:, None]; c = torch.special.ndtr((s[:, None] - .8 * lag[:, None] + r[:, None] / 2 - e[None]) / sd); return torch.cat([(c[:, :-1] - c[:, 1:]) * K, torch.zeros_like(s)[:, None]], 1).clamp_min(0)


def ahead_cut(u, lead, K):
    """gateway cut a random lead before the front arrives inside bin k: density and distribution function of the cut time at u"""
    e = torch.arange(0, K + 1, dtype=u.dtype) / K; m = lead[:, None]; x = lambda a: torch.exp(-(a[None] - u[:, None]).clamp_min(0) / m); lo, hi = x(e[:-1]), x(e[1:]); d = (lo - hi) * K; past = ((u[:, None] - e[None, :-1]) * K).clamp(0, 1); c = past + m * d
    z = torch.zeros_like(u)[:, None]; return torch.cat([d, z], 1).clamp_min(0), torch.cat([c, z], 1).clamp(0, 1)


def slse(v, g, n):
    """logsumexp per group"""
    m = torch.full((n,), -1e30, dtype=v.dtype).scatter_reduce(0, g, v.detach(), 'amax'); return m + torch.log(torch.zeros(n, dtype=v.dtype).index_add(0, g, torch.exp(v - m[g])) + EPS)


def tree(bs, bg, s, alive, gid, r, lag, th_s, th_g, S, K, lead, last=None):
    """bs (Ns,K+1), bg (Ng,K+1): beliefs that exclude the site's own evidence. th_*: dict of rates per sensor / per gateway.
    last: time after which a reporting sensor is treated as unobserved; None: it is observed until the end of the window
    returns log-messages to sensor sites and gateway sites, cause posteriors, evidence, sufficient statistics"""
    Ng = len(bg); lo, rho, q = th_s['lo'], th_s['rho'], th_s['q']; lc, rg, ka = th_g['lc'], th_g['rho'], th_g['ka']; dead = 1 - alive; open_ = dead if last is None else torch.ones_like(dead); rs = r[gid]; As = ahead(s, K); reach = lambda A, h: A + (1 - A) * h[:, None]
    f = (1 - rho)[:, None] * hit(s, rs, lag[gid], K); own = lo[:, None] * reach(As, rho); sl = torch.ones_like(s) if last is None else last; surv = torch.exp(-lo * sl)[:, None] * reach(ahead(sl, K), rho)      # surv: alive at the end of the window
    o = torch.exp(-lo * s)[:, None] * (own + f); base = torch.where(alive[:, None] > 0, surv, o); B = (bs * base).sum(1).clamp_min(EPS)                                      # child evidence without a gateway event
    pm, ps, sy = S['pm'], S['ps'], S['sync']; u, du, mg = S['u'], S['du'], S['mg']; i, m = ps[sy], pm[sy]; Au = reach(ahead(u[m], K), rho[i]) * torch.exp(-lo[i] * u[m])[:, None]; k_ = q[i] / rs[i]          # sync pairs: gateway kill explains the last packet
    kill = k_ * (bs[i] * Au).sum(1); phi = ((1 - q)[ps] + q[ps] * S['before'] * open_[ps]) * B[ps]; phi = phi.index_add(0, sy, kill); lp = torch.log(phi.clamp_min(1e-20))
    lW = torch.zeros(len(u)).index_add(0, pm, lp); dc, cc = ahead_cut(u, lead[mg], K); kg = ka[mg][:, None]; Ag = kg * (1 - cc) + (1 - kg) * reach(ahead(u, K), rg[mg]); e = torch.exp(-lc[mg] * u)[:, None]; cut = lc[mg][:, None] * Ag; burn = (1 - kg) * (1 - rg[mg])[:, None] * hit(u, r[mg] * 0, lag[mg], K); early = kg * dc; pu = e * (cut + burn + early); one = torch.ones(Ng); pn = torch.exp(-lc)[:, None] * (ka[:, None] * (1 - ahead_cut(one, lead, K)[1]) + (1 - ka[:, None]) * reach(ahead(one, K), rg))
    if NORMALIZE: Z = torch.zeros(Ng, K + 1).index_add(0, mg, pu * du[:, None]) + pn; TOTAL.append(Z.detach().clone()); pu = pu / Z[mg]; pn = pn / Z
    lB = torch.log(B); lN = torch.zeros(Ng).index_add(0, gid, lB); pbar = (bg[mg] * pu).sum(1); lw = torch.log(pbar * du + 1e-30) + lW; l0 = torch.log((bg * pn).sum(1) + 1e-30) + lN; lZ = torch.logaddexp(slse(lw, mg, Ng), l0)
    # to the sensors
    om = torch.exp((lw[pm] - lp - lZ[gid[ps]]).clamp(max=60)); c1 = torch.exp((l0 - lZ)[gid] - lB).index_add(0, ps, om * ((1 - q)[ps] + q[ps] * S['before'] * open_[ps])); Ls = base * c1[:, None]; Ls = Ls.index_add(0, i, (om[sy] * k_)[:, None] * Au)
    # to the gateways
    ev = torch.exp((lW - lZ[mg]).clamp(max=60)) * du; Lg = pn * torch.exp((lN - lZ).clamp(max=60))[:, None]; Lg = Lg.index_add(0, mg, ev[:, None] * pu)
    # posterior causes of every silent sensor: fire here, gateway lost, own failure
    ds = torch.exp(-lo * s); pf = c1 * ds * (bs * f).sum(1); po = c1 * ds * (bs * own).sum(1); pk = torch.zeros_like(s).index_add(0, i, om[sy] * kill); t = (pf + po + pk).clamp_min(EPS); cause = torch.stack([pf, pk, po], 1) / t[:, None] * dead[:, None]
    pe = 1 - torch.exp(l0 - lZ); we = torch.exp(lw - lZ[mg]); pc = torch.zeros(Ng).index_add(0, mg, ev * (bg[mg] * e * cut).sum(1)); pa = torch.zeros(Ng).index_add(0, mg, ev * (bg[mg] * e * early).sum(1)); pb = torch.zeros(Ng).index_add(0, mg, ev * (bg[mg] * e * burn).sum(1)); ue = torch.zeros(Ng).index_add(0, mg, we * u) + (1 - pe)
    past = torch.zeros_like(s).index_add(0, ps, we[pm] * (1 - S['before']) * open_[ps]); Rb = (bs * Ls)[:, :K].sum(1) / (bs * Ls).sum(1).clamp_min(EPS)
    return torch.log(Ls + 1e-20), torch.log(Lg + 1e-20), cause, lZ, dict(own=cause[:, 2], kill=cause[:, 1], fire=cause[:, 0], expo=s if last is None else torch.where(alive > 0, sl, s), cut=pc, expg=ue, unc=pe[gid] * alive + past if last is None else past, spared=Rb * alive, early=pa, burn=pb), torch.stack([pe - pc, pc], 1).clamp(0, 1)


PRIOR = dict(lo=(1.6, 7.), lc=(1.3, 3.), rho=(1.8, 10.), q=(6., 1.), ka=(1., 4.))      # Gamma(a, b) for the rates, Beta(a, b) for the shares; set from the training prior


def start(B): return dict(lo=torch.full((B,), .2), lc=torch.full((B,), .4), rho=torch.full((B,), .15), q=torch.full((B,), .9), ka=torch.full((B,), .15))


def recalibrate(st, cs, cg, B, t):
    """one EM step for the failure rates of every incident (closed form)"""
    A = lambda v, c: torch.zeros(B).index_add(0, c, v); P = PRIOR; w = 1 / t      # own failure and power cut rates are per unit of the window
    lo = (P['lo'][0] + A(st['own'], cs)) / (P['lo'][1] * w + A(st['expo'], cs)); lc = (P['lc'][0] + A(st['cut'], cg)) / (P['lc'][1] * w + A(st['expg'], cg)); a, b = P['rho']; sp, fi = A(st['spared'], cs), A(st['fire'], cs); rho = (a + sp) / (a + b + sp + fi)
    a, b = P['q']; k, n = A(st['kill'], cs), A(st['unc'], cs); c, d = P['ka']; ea, bu = A(st['early'], cg), A(st['burn'], cg); return dict(ka=((c + ea) / (c + d + ea + bu)).clamp(.01, .95), lo=lo.clamp(.005, 6.), lc=lc.clamp(.01, 6.), rho=rho.clamp(.005, .8), q=((a + k) / (a + b + k + n)).clamp(.05, .995))
