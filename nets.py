"""Data pipeline, the proposed model and the learned baselines. All learned models share the simulated incidents, the output, and the map objective."""
import math, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sim import G, NOMINAL, rates, silence
from tree import structure, tree, start, recalibrate
torch.set_flush_denormal(True); K, H = 12, 32; LAG, LEAD = .01, .05


# ---------------------------------------------------------------- batches
def heuristics(c):
    """input features of the learned baselines: state, last packet time, and statistics of the gateway group for every sensor and gateway"""
    gw, s, al, r = c['gw'], c['s'], c['alive'], c['r']; M = len(c['z']); n = np.bincount(gw, minlength=M); d = np.bincount(gw, weights=1 - al, minlength=M); same = gw[:, None] == gw[None]; sync = (same & (np.abs(s[:, None] - s[None]) <= r) & (al[:, None] + al[None] == 0)).sum(1) - (1 - al)
    dark = (d == n) & (n > 0); last = np.full(M, -1.); np.maximum.at(last, gw, np.where(al > 0, -1, s)); last = np.where(last < 0, 1., last); sib = np.maximum(n[gw] - 1, 1)
    S = np.stack([1 - al, s, np.log1p(n[gw]) / 3, (d[gw] - (1 - al)) / sib, sync / sib, dark[gw], last[gw], np.zeros(len(s))], 1); Z = np.stack([dark, last, np.log1p(n) / 3, d / np.maximum(n, 1), np.zeros(M), dark, last, np.ones(M)], 1); return np.concatenate([S, Z]).astype(np.float32)


def collate(cases, ts, Ys=None, heur=True):
    if os.environ.get('DR_SHARE'): ts = [float(os.environ['DR_SHARE'])] * len(cases)      # evaluation: the final duration of the fire is unknown, all constants are taken relative to the elapsed time
    B = len(cases); Ns = [len(c['s']) for c in cases]; Ms = [len(c['z']) for c in cases]; cat = lambda k: np.concatenate([c[k] for c in cases]); cs = np.repeat(np.arange(B), Ns); cg = np.repeat(np.arange(B), Ms); o = np.r_[0, np.cumsum(Ms)[:-1]]
    gid = (cat('gw') + o[cs]).astype(np.int64); r = np.repeat([c['r'] for c in cases], Ms).astype(np.float32); s, al = cat('s'), cat('alive'); last = cat('last').astype(np.float32) if all('last' in c for c in cases) else None; S = structure(s, al, gid, len(cg), r, K, last=last); T = torch.from_numpy; t = np.asarray(ts, np.float32)
    b = dict(B=B, p=T(cat('p')), z=T(cat('z')), s=T(s), alive=T(al), gid=T(gid), cs=T(cs), cg=T(cg), r=T(r), t=T(t), S=S, cause=T(cat('cause').astype(np.int64)), last=None if last is None else T(last))
    if heur:
        n = max(a + m for a, m in zip(Ns, Ms)); X = np.zeros((B, n, 12), np.float32)
        for i, c in enumerate(cases): f = heuristics(c); k = len(f); X[i, :k, :2] = np.r_[c['p'], c['z']] / G; X[i, :k, 2:10] = f; X[i, :k, 10] = np.log(c['r']) / 4 + 1; X[i, :k, 11] = 1
        b['tok'] = T(X)
    if Ys is not None: b['y'] = T(np.stack(Ys).astype(np.float32))
    return b


def sites(b):
    """bilinear stencil between scattered sites (sensors, then gateways) and the H x H map"""
    q = torch.cat([b['p'], b['z']]) * H / G - .5; c = torch.cat([b['cs'], b['cg']]); f = q.floor(); w = q - f; f = f.long(); ix = []; ww = []
    for dy in (0, 1):
        for dx in (0, 1): ix.append(c * H * H + (f[:, 0] + dy).clamp(0, H - 1) * H + (f[:, 1] + dx).clamp(0, H - 1)); ww.append((w[:, 0] if dy else 1 - w[:, 0]) * (w[:, 1] if dx else 1 - w[:, 1]))
    return torch.stack(ix), torch.stack(ww)


def read(m, st): v = m.flatten(2).transpose(1, 2).reshape(-1, m.shape[1]); return (v[st[0]] * st[1][..., None]).sum(0)


class Splat(nn.Module):
    """density-normalized set convolution at three length scales (separable Gaussian as two matrix products)"""
    def __init__(s, scales=(.8, 2., 5.)):
        super().__init__(); x = torch.arange(H).float(); k = torch.stack([torch.exp(-(x[:, None] - x[None]) ** 2 / (2 * a * a)) / (a * math.sqrt(2 * math.pi)) for a in scales]); s.register_buffer('k', torch.where(k < 1e-7, 0., k)); s.n = len(scales)
    def forward(s, f, st, B):
        with torch.autocast('cpu', enabled=False):
            f = f.float(); d = f.shape[1]; v = torch.cat([f, torch.ones(len(f), 1)], 1); g = torch.zeros(B * H * H, d + 1)
            for i in range(4): g = g.index_add(0, st[0][i], v * st[1][i][:, None])
            g = g.view(B, H, H, d + 1).permute(0, 3, 1, 2).reshape(-1, H, H); f2 = lambda k, x: torch.bmm(k.expand(len(x), H, H), x).transpose(1, 2).contiguous(); a = [f2(s.k[i], f2(s.k[i], g)).view(B, d + 1, H, H) for i in range(s.n)]; return torch.cat([x for q in a for x in (q[:, :d] / (q[:, d:] + .02), torch.log1p(q[:, d:] * 20))], 1)


def _total(s, f, st, B):
    """kernel-weighted sums of evidence at the two shorter length scales"""
    with torch.autocast('cpu', enabled=False):
        d = f.shape[1]; g = torch.zeros(B * H * H, d)
        for i in range(4): g = g.index_add(0, st[0][i], f * st[1][i][:, None])
        g = g.view(B, H, H, d).permute(0, 3, 1, 2).reshape(-1, H, H); f2 = lambda k, x: torch.bmm(k.expand(len(x), H, H), x).transpose(1, 2).contiguous(); return torch.cat([torch.asinh(f2(k, f2(k, g)).view(B, d, H, H) * a) for k, a in ((s.k[0], 2.), (s.k[1], 6.))], 1)


Splat.total = _total


class Block(nn.Module):
    def __init__(s, i, o): super().__init__(); s.a = nn.Conv2d(i, o, 3, padding=1); s.n = nn.GroupNorm(8, o); s.b = nn.Conv2d(o, o, 3, padding=1); s.r = nn.Conv2d(i, o, 1) if i != o else nn.Identity()
    def forward(s, x):      # bfloat16 in, bfloat16 out
        c = lambda m, v: F.conv2d(v, m.weight.bfloat16(), m.bias.bfloat16(), padding=m.padding); h = F.gelu(F.group_norm(c(s.a, x), 8, s.n.weight, s.n.bias)); return (c(s.r, x) if isinstance(s.r, nn.Conv2d) else x) + c(s.b, h)


class Att(nn.Module):
    def __init__(s, w, heads=4, kv=None): super().__init__(); s.h = heads; s.n = nn.LayerNorm(w); s.m = nn.LayerNorm(kv or w); s.q = nn.Linear(w, w); s.k = nn.Linear(kv or w, 2 * w); s.o = nn.Linear(w, w); s.f = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 2 * w), nn.GELU(), nn.Linear(2 * w, w))
    def forward(s, x, y=None, mask=None):
        y = x if y is None else y; B, N, w = x.shape; q = s.q(s.n(x)).view(B, N, s.h, -1).transpose(1, 2); k, v = s.k(s.m(y)).view(B, y.shape[1], s.h, -1).transpose(1, 2).chunk(2, -1)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask); x = x + s.o(a.transpose(1, 2).reshape(B, N, w)); return x + s.f(x)


class UNet(nn.Module):
    def __init__(s, i, o, c=(40, 64, 96)):
        super().__init__(); a, b, d = c; s.stem = nn.Conv2d(i, 48, 1); s.a = Block(48, a); s.b = Block(a, b); s.c = Block(b, d); s.pos = nn.Parameter(torch.randn(1, 64, d) * .02); s.t = Att(d); s.e = Block(d + b, b); s.g = Block(b + a, a); s.o = nn.Conv2d(a, o, 1)
    def forward(s, x):
        with torch.autocast('cpu', dtype=torch.bfloat16): return s.run(x.bfloat16()).float()
    def run(s, x):
        P = lambda v: F.avg_pool2d(v, 2); U = lambda v: F.interpolate(v, scale_factor=2, mode='bilinear'); a = s.a(s.stem(x)); b = s.b(P(a)); c = s.c(P(b)); c = s.t(c.flatten(2).transpose(1, 2) + s.pos).transpose(1, 2).view_as(c)
        return s.o(s.g(torch.cat([U(s.e(torch.cat([U(c), b], 1))), a], 1)))


PRI = torch.log(torch.tensor([.12 / K] * K + [.88])); mlp = lambda i, o, w=64: nn.Sequential(nn.Linear(i, w), nn.GELU(), nn.Linear(w, o))


# ---------------------------------------------------------------- proposed
class DeadReckoning(nn.Module):
    """alternates exact cause marginalization on the gateway trees with a learned wildfire prior on the map"""
    def __init__(s, iters=3, w=32, h=16, early=True, raw=False, exact=True, calibrate=True, gateway=True, survivors=True, extrinsic=True, oracle=False, evidence=True, context=True, supervise=True):
        super().__init__(); s.it, s.h, s.exact, s.cal, s.gw, s.sv, s.ex, s.oracle, s.ev, s.cx, s.sup = iters, h, exact, calibrate, gateway, survivors, extrinsic, oracle, evidence and exact, context, supervise
        s.early, s.raw = early, raw; s.p0 = nn.Parameter(PRI.clone()); n = (h + K + 1) * context; s.f = mlp((K + 9 + 12 * raw if exact else 12 + K + 1 + 4 * oracle) + n, w); s.sp = Splat(); s.u = UNet(3 * w + 3 + K + 1 + h + 6 + 2 * K * s.ev, K + 1 + h, (40, 88, 136)); s.g = nn.Parameter(torch.tensor(-1.)); s.rand = iters > 1; s.c = None if exact else mlp(12 + K + 1 + h + 4 * oracle, 3)
    def infer(s, b, bl, th, lag):
        """exact pass over the gateway trees; bl: log-beliefs at the sites without their own evidence"""
        cs, cg, Ns = b['cs'], b['cg'], len(b['s']); be = bl.exp(); ts = {k: v[cs] for k, v in th.items()}; tg = {k: v[cg] for k, v in th.items()}
        if not s.early: tg['ka'] = tg['ka'] * 0 + 1e-6
        if not s.gw: tg['lc'] = tg['lc'] * 0 + 1e-6; tg['ka'] = tg['ka'] * 0 + 1e-6; ts['q'] = ts['q'] * 0 + 1e-4
        return tree(be[:Ns], be[Ns:], b['s'], b['alive'], b['gid'], b['r'], lag, ts, tg, b['S'], K, LEAD / b['t'][cg], b.get('last'))
    def forward(s, b, every=False):
        if s.oracle and s.training and os.environ.get('DR_WRONG'):      # given causes with a random share of errors, 0 to 40 % per incident
            k = b['cause']; e = torch.rand(b['B'])[b['cs']] * .4; w = (k >= 0) & (torch.rand(len(k)) < e); b = {**b, 'cause': torch.where(w, (k + torch.randint(1, 3, k.shape)) % 3, k)}
        B = b['B']; st = sites(b); Ns = len(b['s']); cs, cg = b['cs'], b['cg']; Ng = len(cg); l = s.p0.view(1, -1, 1, 1).expand(B, -1, H, H); hid = torch.zeros(B, s.h, H, H); th = start(B); th['lo'] = th['lo'] * b['t']; th['lc'] = th['lc'] * b['t']; out = []; prev = None; lag = LAG / b['t'][cg]; z = torch.zeros(Ng); causes = []; raw = None
        if s.raw or not s.exact:
            n, m = torch.bincount(cs, minlength=B).tolist(), torch.bincount(cg, minlength=B).tolist(); k = b['tok']; raw = torch.cat([k[j, :a] for j, a in enumerate(n)] + [k[j, a:a + c] for j, (a, c) in enumerate(zip(n, m))]); raw = torch.cat([raw, torch.cat([F.one_hot(b['cause'] + 1, 4).float(), torch.zeros(Ng, 4)])], 1) if s.oracle else raw
        for i in range(s.it + 1):
            la = F.log_softmax(read(l, st), 1); hs = read(hid, st); cx = [hs, la.clamp_min(-9) / 4] if s.cx else []
            if s.exact:
                bl = F.log_softmax(la - torch.sigmoid(s.g) * prev, 1) if prev is not None and s.ex else la
                Ls, Lg, cause, lZ, stat, ev = s.infer(b, bl, th, lag); causes.append(cause)
                if i == s.it: break
                if s.cal:
                    with torch.no_grad(): th = recalibrate({k: v.detach() for k, v in stat.items()}, cs, cg, B, b['t'])
                L = torch.cat([Ls, Lg]); L = (L - L[:, K:]).clamp(-9, 9); mk = torch.ones(len(L), 1)
                if not s.sv: mk = torch.cat([1 - b['alive'], z + 1])[:, None]; L = L * mk
                if not s.gw: L = torch.cat([L[:Ns], L[Ns:] * 0])
                prev = L.detach(); fe = torch.cat([L[:, :K] / 4, torch.cat([cause, torch.zeros(Ng, 3)]), torch.cat([torch.zeros(Ns, 2), ev]), torch.stack([torch.cat([1 - b['alive'], z]), torch.cat([b['s'], z]), torch.cat([torch.zeros(Ns), z + 1]), mk[:, 0]], 1)] + ([raw] if s.raw else []) + cx, 1)
            else:
                causes.append(torch.softmax(s.c(torch.cat([raw, la.clamp_min(-9) / 4, hs], 1))[:Ns], 1) * (1 - b['alive'])[:, None])
                if i == s.it: break
                fe = torch.cat([raw, la.clamp_min(-9) / 4] + cx, 1)
            q = torch.stack([torch.log(th['lo'] / b['t']), torch.log(th['lc'] / b['t']), torch.log(th['rho']), th['q'], torch.log(th['ka']), b['t']], 1)[:, :, None, None].expand(-1, -1, H, H); x = [s.sp(s.f(fe), st, B), l / 4, hid, q]
            if s.ev: x.append(s.sp.total(L[:, :K], st, B))      # log-likelihoods of independent sites add up
            o = s.u(torch.cat(x, 1)); l = l + o[:, :K + 1]; hid = torch.tanh(o[:, K + 1:]); out.append(l)
        s.aux = dict(cause=causes[-1], causes=causes, th=th, gate=ev if s.exact else None, evidence=torch.zeros(B).index_add(0, cg, lZ.detach()) if s.exact else None); return out if every else l
    def cause_loss(s, b):
        if not s.sup: return 0.
        k = b['cause'] >= 0; c = b['cause'][k]; return sum(-torch.log(p[k].gather(1, c[:, None]).clamp_min(1e-6)).mean() for p in s.aux['causes'][1:]) / (len(s.aux['causes']) - 1)


# ---------------------------------------------------------------- baselines
class Fourier(nn.Module):
    def __init__(s, n=16): super().__init__(); s.register_buffer('B', torch.randn(2, n) * 3)
    def forward(s, p): a = p @ s.B * 2; return torch.cat([p, torch.sin(a), torch.cos(a)], -1)


class ConvCNP(nn.Module):
    """set convolution of all raw evidence onto the grid, wide U-Net"""
    def __init__(s, w=40, c=(56, 88, 128)): super().__init__(); s.f = mlp(11, w); s.sp = Splat(); s.u = UNet(3 * w + 3, K + 1, c)
    def forward(s, b): st = sites(b); m = b['tok'][..., 11] > 0; B = b['B']; k = b['tok']; ns = torch.bincount(b['cs'], minlength=B); ng = torch.bincount(b['cg'], minlength=B); x = torch.cat([k[j, :a] for j, a in enumerate(ns.tolist())] + [k[j, a:a + c] for j, (a, c) in enumerate(zip(ns.tolist(), ng.tolist()))]); return s.u(s.sp(s.f(x[:, :11]), st, B)) + PRI.view(1, -1, 1, 1)


class ConvCNPStates(ConvCNP):
    """ConvCNP that knows which sensors are silent but not when they stopped"""
    def forward(s, b): k = b['tok']; m = torch.ones(12); m[[3, 6, 8, 10]] = 0.; return super().forward({**b, 'tok': k * m})


class ConvCNPCause(ConvCNP):
    """ConvCNP with an output for the causes: attention among the sensors of one gateway, which sees all their last packet times, on top of the map belief at each sensor"""
    def __init__(s, d=64): super().__init__(); s.z = mlp(11 + K + 1 + 2, d, d); s.a = nn.ModuleList([Att(d), Att(d)]); s.d = nn.Parameter(torch.tensor([2., 5.])); s.c = mlp(d, 3)
    def forward(s, b):
        l = super().forward(b); st = sites(b); Ns = len(b['s']); lb = F.log_softmax(read(l, st), 1)[:Ns]; sil = 1 - b['alive']; k = b['tok']; ns = torch.bincount(b['cs'], minlength=b['B']).tolist(); x = torch.cat([k[j, :a] for j, a in enumerate(ns)])[:, :11]
        i = (b['s'] * K).long().clamp(0, K - 1)[:, None]; at = lb.gather(1, i); past = torch.log((torch.cumsum(lb.exp(), 1).gather(1, i)).clamp_min(1e-6)); h = s.z(torch.cat([x, lb.clamp_min(-9) / 4, at / 4, past / 4], 1))
        o = torch.argsort(b['gid'], stable=True); g = b['gid'][o]; n = torch.bincount(g, minlength=int(b['cg'].numel())); m = int(n.max()); pos = torch.arange(Ns) - torch.cumsum(n, 0)[g] + n[g]; H_ = torch.zeros(len(n), m, h.shape[1]).index_put((g, pos), h[o]); M = torch.zeros(len(n), m, dtype=torch.bool).index_put((g, pos), torch.ones(Ns, dtype=torch.bool)); S_ = torch.zeros(len(n), m).index_put((g, pos), b['s'][o]); D_ = torch.zeros(len(n), m).index_put((g, pos), sil[o]); keep = n > 0; H_, M, S_, D_ = H_[keep], M[keep], S_[keep], D_[keep]
        r = b['r'][keep]; dt = torch.log1p((S_[:, :, None] - S_[:, None]).abs() / r[:, None, None]); both = D_[:, :, None] * D_[:, None]
        for a, w in zip(s.a, s.d): H_ = a(H_, mask=torch.where(M[:, None], 0., -1e4)[:, None] - w * (dt * both)[:, None] if a is s.a[0] else torch.where(M[:, None], 0., -1e4)[:, None])
        z = H_[M]; back = torch.empty_like(o); back[o] = torch.arange(Ns); c = s.c(z)[back]; s.aux = dict(cause=torch.softmax(c, 1) * sil[:, None]); s.lc = c; return l
    def loss(s, b): l = s(b); k = b['cause'] >= 0; return loss_fn(l, b['y']) + .3 * F.cross_entropy(s.lc[k], b['cause'][k])


def cd(a, b):
    with torch.autocast('cpu', enabled=False): return torch.cdist(a.float(), b.float())


GRID = lambda n: torch.stack(torch.meshgrid((torch.arange(n) + .5) / n, (torch.arange(n) + .5) / n, indexing='ij'), -1).view(-1, 2)


class ANP(nn.Module):
    """attentive neural process with set self-attention"""
    def __init__(s, w=160, layers=3): super().__init__(); s.pe = Fourier(); s.f = mlp(9 + 34, w, w); s.t = nn.ModuleList([Att(w) for _ in range(layers)]); s.q = nn.Linear(34, w); s.x = Att(w); s.l = nn.Parameter(torch.tensor([2., 1.])); s.o = mlp(3 * w, K + 1, w); s.register_buffer('Q', GRID(H))
    def forward(s, b):
        with torch.autocast('cpu', dtype=torch.bfloat16): return s.run(b).float()
    def run(s, b):
        k = b['tok']; m = k[..., 11] > 0; p = k[..., :2]; h = s.f(torch.cat([k[..., 2:11], s.pe(p)], -1)); am = m[:, None, None]
        for t in s.t: h = t(h, mask=am)
        Q = s.Q[None].expand(len(k), -1, -1); d = cd(Q, p); A = [torch.softmax(-(d * torch.exp(l)) ** 2 * 8 - (~m)[:, None] * 1e4, -1) @ h for l in s.l]; return s.o(torch.cat(A + [s.x(s.q(s.pe(Q)), h, am)], -1)).transpose(1, 2).view(len(k), -1, H, H) + PRI.view(1, -1, 1, 1)


class GridTNP(nn.Module):
    """gridded transformer neural process: sensors -> 16 x 16 pseudo-tokens -> vision transformer -> map"""
    def __init__(s, w=128, layers=4): super().__init__(); s.pe = Fourier(); s.f = mlp(9 + 34, w, w); s.t0 = Att(w); s.q = nn.Linear(34, w); s.x = Att(w); s.t = nn.ModuleList([Att(w) for _ in range(layers)]); s.l = nn.Parameter(torch.tensor([2., 1.])); s.m = nn.Linear(3 * w, w); s.o = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 4 * 24)); s.r = nn.Sequential(nn.Conv2d(24, 24, 3, padding=1), nn.GELU(), nn.Conv2d(24, K + 1, 3, padding=1)); s.register_buffer('Q', GRID(16))
    def forward(s, b):
        with torch.autocast('cpu', dtype=torch.bfloat16): return s.run(b).float()
    def run(s, b):
        k = b['tok']; m = k[..., 11] > 0; p = k[..., :2]; am = m[:, None, None]; h = s.t0(s.f(torch.cat([k[..., 2:11], s.pe(p)], -1)), mask=am); Q = s.Q[None].expand(len(k), -1, -1); d = cd(Q, p); A = [torch.softmax(-(d * torch.exp(l)) ** 2 * 8 - (~m)[:, None] * 1e4, -1) @ h for l in s.l]; g = s.m(torch.cat(A + [s.x(s.q(s.pe(Q)), h, am)], -1))
        for t in s.t: g = t(g)
        return s.r(F.pixel_shuffle(s.o(g).transpose(1, 2).view(len(k), 96, 16, 16), 2)) + PRI.view(1, -1, 1, 1)


class GNN(nn.Module):
    """message passing between the 8 nearest sites in four layers; the map is read from the 12 nearest sites"""
    def __init__(s, w=192, layers=4): super().__init__(); s.pe = Fourier(); s.f = mlp(9 + 34, w, w); s.e = nn.ModuleList([mlp(2 * w + 3, w, w) for _ in range(layers)]); s.n = nn.ModuleList([nn.LayerNorm(w) for _ in range(layers)]); s.d = mlp(w + 3, w, w); s.o = mlp(2 * w, 4 * 24, w); s.r = nn.Sequential(nn.Conv2d(24, 24, 3, padding=1), nn.GELU(), nn.Conv2d(24, K + 1, 3, padding=1)); s.register_buffer('Q', GRID(16))
    def forward(s, b):
        with torch.autocast('cpu', dtype=torch.bfloat16): return s.run(b).float()
    def run(s, b):
        k = b['tok']; m = k[..., 11] > 0; p = k[..., :2]; h = s.f(torch.cat([k[..., 2:11], s.pe(p)], -1)); d = cd(p, p) + (~m)[:, None] * 9 + torch.eye(p.shape[1])[None] * 9; j = d.topk(8, largest=False)[1]; B = torch.arange(len(p))[:, None, None]; r = (p[B, j] - p[:, :, None]) * 8; r = torch.cat([r, r.norm(dim=-1, keepdim=True)], -1)
        for f, n in zip(s.e, s.n): q = n(h); h = h + f(torch.cat([q[:, :, None].expand(-1, -1, 8, -1), q[B, j], r], -1)).mean(2)
        Q = s.Q[None].expand(len(p), -1, -1); d = cd(Q, p) + (~m)[:, None] * 9; v, j = d.topk(12, largest=False); r = (p[B, j] - Q[:, :, None]) * 8; f = s.d(torch.cat([h[B, j], r, v[..., None] * 8], -1)); a = torch.softmax(-v * 12, -1)[..., None]; return s.r(F.pixel_shuffle(s.o(torch.cat([(f * a).sum(2), f.amax(2)], -1)).transpose(1, 2).reshape(len(p), 96, 16, 16), 2)) + PRI.view(1, -1, 1, 1)


# ---------------------------------------------------------------- loss, read-out
def bins(y): return torch.where(y <= 1, (y * K).long().clamp(0, K - 1), torch.full_like(y, K, dtype=torch.long))


def loss_fn(l, y, fine=True):
    if fine: l = F.interpolate(l, size=(G, G), mode='bilinear')
    else: y = y[:, 1::2, 1::2]
    ce = F.cross_entropy(l, bins(y)); p = 1 - torch.softmax(l, 1)[:, K]; t = (y <= 1).float(); hit = t.sum((1, 2)) > 0; i = (p * t).sum((1, 2)); d = 1 - (i + 1) / (p.sum((1, 2)) + t.sum((1, 2)) - i + 1); return ce + .4 * (d * hit).mean()


def decode(p):
    """burnt set that maximizes the expected IoU under the predicted probabilities (first-order rule) and its expected IoU; the same rule for all probabilistic models"""
    q = np.sort(p.reshape(len(p), -1), 1)[:, ::-1]; c = np.cumsum(q, 1, dtype=np.float64); k = np.arange(1, q.shape[1] + 1); j = (c / (c[:, -1:] + k - c)).argmax(1); t = q[np.arange(len(p)), j]; m = p >= t[:, None, None]; return m, np.take_along_axis(c / (c[:, -1:] + k - c), j[:, None], 1)[:, 0]


def readout(l):
    """burnt probability and conditional median arrival time on the 64 x 64 map, plus the bin probabilities"""
    P = torch.softmax(F.interpolate(l, size=(G, G), mode='bilinear'), 1); b = 1 - P[:, K]; c = torch.cumsum(P[:, :K], 1) / b[:, None].clamp_min(1e-9); j = (c < .5).sum(1, keepdim=True).clamp(max=K - 1); lo = torch.where(j > 0, c.gather(1, (j - 1).clamp_min(0)), torch.zeros_like(b)[:, None]); hi = c.gather(1, j); T = (j + ((.5 - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)) / K; return b, T[:, 0], P


VARIANTS = {'proposed': lambda: DeadReckoning(), 'no_tree': lambda: DeadReckoning(exact=False), 'one_pass': lambda: DeadReckoning(iters=1), 'no_calibration': lambda: DeadReckoning(calibrate=False), 'no_gateway': lambda: DeadReckoning(gateway=False), 'no_supervision': lambda: DeadReckoning(supervise=False),
            'oracle': lambda: DeadReckoning(exact=False, oracle=True), 'convcnp': ConvCNP, 'convcnp_cause': ConvCNPCause, 'convcnp_states': ConvCNPStates, 'anp': ANP, 'gridtnp': GridTNP, 'gnn': GNN}
