"""usage: train.py <variant> <seed> <steps> [out_dir]. Trains on synthetic wildfires only."""
import copy, json, os, sys, time, numpy as np, torch
from nets import *
from sim import fire, rates, silence
CACHE = os.environ['DR_CACHE']; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))


def case(F_, g, broad=True):
    T = F_[g.integers(len(F_))].astype(np.float32); T = np.rot90(T, g.integers(4)); T = np.fliplr(T) if g.random() < .5 else T; T = np.ascontiguousarray(T); th = rates(g) if broad else NOMINAL
    if g.random() < .08: T = np.full_like(T, np.inf)      # no fire at all: every silence has another cause
    t = g.uniform(.12, 1.); N = int(np.exp(g.uniform(np.log(45), np.log(255)))); return silence(T, t, N, g, clustered=broad and g.random() < .3, gw_per=int(g.integers(6, 16)) if broad else 10, **th), t, np.where(np.isfinite(T), T, 9.) / t


def batch(F_, g, n): L = [case(F_, g) for _ in range(n)]; return collate([l[0] for l in L], [l[1] for l in L], [l[2] for l in L])


@torch.no_grad()
def validate(net, V):
    net.eval(); I = []; M = []; C = []; A = []
    for b in V:
        l = net(b); k = b['cause'] >= 0; A += [(net.aux['cause'][k].argmax(1) == b['cause'][k]).float().mean().item()] if isinstance(net, DeadReckoning) else [0.]; p, T, _ = readout(l); y = b['y']; t = y <= 1; C.append(float(F.cross_entropy(F.interpolate(l, size=(G, G), mode='bilinear'), bins(y)))); m = torch.from_numpy(decode(p.numpy())[0]); k = t.sum((1, 2)) > 0; I += ((m & t).sum((1, 2)) / (m | t).sum((1, 2)).clamp_min(1))[k].tolist(); M += (((T - y).abs() * t).sum((1, 2)) / t.sum((1, 2)).clamp_min(1))[k].tolist()
    net.train(); return np.mean(I), np.mean(M), np.mean(C), np.mean(A)


if __name__ == '__main__':
    name, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); out = sys.argv[4] if len(sys.argv) > 4 else CACHE + '/nets'; os.makedirs(out, exist_ok=True); BS = 24; D = np.load(CACHE + '/synthetic.npz'); Tr, Va = D['train'], D['val']; torch.manual_seed(seed); g = np.random.default_rng(1000 + seed)
    net = VARIANTS[name](); print(name, seed, 'parameters', sum(p.numel() for p in net.parameters()), flush=True); op = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.01); sc = torch.optim.lr_scheduler.OneCycleLR(op, 2.5e-3, total_steps=steps, pct_start=.15); gv = np.random.default_rng(7); V = [batch(Va, gv, 50) for _ in range(6)]; H_ = []; t0 = time.time(); run = 0.; ema = copy.deepcopy(net)
    for k in range(steps):
        b = batch(Tr, g, BS)
        if isinstance(net, DeadReckoning):
            if net.rand: net.it = int(g.integers(2, 5))
            o = net(b, True); w = [.3 ** (len(o) - 1 - i) for i in range(len(o))]; l = sum(a * loss_fn(q, b['y'], i == len(o) - 1) for i, (a, q) in enumerate(zip(w, o))) / sum(w) + .15 * net.cause_loss(b)
        else: l = net.loss(b) if hasattr(net, 'loss') else loss_fn(net(b), b['y'])
        op.zero_grad(); l.backward(); n = nn.utils.clip_grad_norm_(net.parameters(), 1.)
        if torch.isfinite(n): op.step()
        sc.step(); d = min(.998, (k + 1) / (k + 10))
        with torch.no_grad():
            for a, q in zip(ema.parameters(), net.parameters()): a.lerp_(q, 1 - d)
        run = .98 * run + .02 * float(l) if k else float(l)
        if (k + 1) % 400 == 0 or k + 1 == steps: v = validate(ema, V); H_.append((k + 1, run, *map(float, v), time.time() - t0)); print(name, seed, k + 1, 'loss %.4f | val IoU %.4f MAE %.4f CE %.4f cause acc %.3f | %.0f s' % (run, *v, time.time() - t0), flush=True)
    torch.save(dict(state=ema.state_dict(), history=H_, name=name, seed=seed, steps=steps, seconds=time.time() - t0), f'{out}/{name}_s{seed}.pt')
