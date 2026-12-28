"""Method overview (one drawing, no subfigures, no results)."""
import sys; from figstyle import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle, Wedge, Rectangle, PathPatch, RegularPolygon, Arc
from matplotlib.path import Path; from matplotlib.collections import LineCollection, PolyCollection; from scipy.ndimage import gaussian_filter as gf, zoom
import matplotlib.patheffects as pe
setup(); XM, YM = 716, 268; fig = plt.figure(figsize=(W, W * YM / XM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, XM); ax.set_ylim(0, YM); ax.axis('off'); g = np.random.default_rng(8)
ST = [pe.withStroke(linewidth=1.8, foreground='#FFFFFF', alpha=.8)]; T8 = dict(fontsize=8, ha='center', va='center', zorder=30, path_effects=ST); H = lambda x, y, s, c: ax.text(x, y, s, fontsize=9.2, fontweight='bold', color=c, ha='left', va='center', zorder=30)


def panel(x0, x1, y0, y1, c, e):
    b = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=7', fc='none', ec=e, lw=.9, zorder=1); im = ax.imshow(np.linspace(0, 1, 100)[:, None], extent=(x0, x1, y0, y1), aspect='auto', cmap=LSC.from_list('p', [c, '#FFFFFF']), zorder=.5, alpha=.95, origin='lower'); ax.add_patch(b); im.set_clip_path(b)


def curve(p, q, bend=.5, c=NAVY, lw=.6, a=.6, z=6, vertical=False, arrow=False):
    (x0, y0), (x1, y1) = p, q; k = [(x0, y0), (x0, y0 + (y1 - y0) * bend), (x1, y1 - (y1 - y0) * bend), (x1, y1)] if vertical else [(x0, y0), (x0 + (x1 - x0) * bend, y0), (x1 - (x1 - x0) * bend, y1), (x1, y1)]; P = Path(k, [1, 4, 4, 4])
    ax.add_patch(FancyArrowPatch(path=P, arrowstyle='-|>,head_length=3.4,head_width=1.7', mutation_scale=1, color=c, lw=lw, alpha=a, zorder=z, shrinkA=0, shrinkB=0) if arrow else PathPatch(P, fc='none', ec=c, lw=lw, alpha=a, zorder=z, capstyle='round'))


def ribbon(pts, w0, w1, c0, c1, z=5, a=.55, head=True):
    """tapered translucent ribbon through a poly-Bezier path"""
    p = Path(pts, [1] + [4] * (len(pts) - 1)); v = p.interpolated(1).to_polygons(closed_only=False)[0] if False else np.concatenate([[(1 - t) ** 3 * np.array(pts[i]) + 3 * (1 - t) ** 2 * t * np.array(pts[i + 1]) + 3 * (1 - t) * t ** 2 * np.array(pts[i + 2]) + t ** 3 * np.array(pts[i + 3]) for t in np.linspace(0, 1, 60)] for i in range(0, len(pts) - 1, 3)]); d = np.gradient(v, axis=0); n = np.c_[-d[:, 1], d[:, 0]] / (np.hypot(*d.T)[:, None] + 1e-9); s = np.linspace(0, 1, len(v)); w = (w0 + (w1 - w0) * s)[:, None] / 2; L, R = v + n * w, v - n * w; C = LSC.from_list('r', [c0, c1])
    mix = [tuple(a * np.array(C(q)[:3]) + (1 - a) * np.array(to_rgb('#F6F4F2'))) for q in s]; ax.add_collection(PolyCollection([np.array([L[i], L[min(i + 2, len(v) - 1)], R[min(i + 2, len(v) - 1)], R[i]]) for i in range(len(v) - 1)], facecolors=mix[:-1], edgecolors='none', zorder=z, antialiased=False)); ax.plot(*L.T, c=shade(c1, .1), lw=.35, zorder=z + .05, alpha=.7); ax.plot(*R.T, c=shade(c1, .1), lw=.35, zorder=z + .05, alpha=.7)
    if head: e = v[-1]; u = (v[-1] - v[-4]) / np.hypot(*(v[-1] - v[-4])); m = np.array([-u[1], u[0]]); ax.add_patch(Polygon([e + u * 6, e + m * (w1 / 2 + 2.6), e - m * (w1 / 2 + 2.6)], fc=c1, ec='none', zorder=z + .1, alpha=min(1, a + .3)))


def tower(x, y, s=1., c=NAVY, dead=False, z=20):
    for dx in (-3, 3): ax.plot([x + dx * s, x], [y - 5 * s, y + 4 * s], c=c, lw=.9 * s, zorder=z, solid_capstyle='round')
    ax.plot([x - 1.9 * s, x + 1.9 * s], [y - 1.6 * s] * 2, c=c, lw=.7 * s, zorder=z); ax.add_patch(Circle((x, y + 4.6 * s), 1.1 * s, fc=c, ec='none', zorder=z))
    if not dead:
        for r in (3.2, 5.4): ax.add_patch(Arc((x, y + 4.6 * s), 2 * r * s, 2 * r * s, theta1=-38, theta2=38, color=c, lw=.6 * s, zorder=z)); ax.add_patch(Arc((x, y + 4.6 * s), 2 * r * s, 2 * r * s, theta1=142, theta2=218, color=c, lw=.6 * s, zorder=z))
    else: ax.plot([x - 3.6 * s, x + 3.6 * s], [y + 1.2 * s, y + 8 * s], c=CRIM, lw=1.1 * s, zorder=z + 1); ax.plot([x - 3.6 * s, x + 3.6 * s], [y + 8 * s, y + 1.2 * s], c=CRIM, lw=1.1 * s, zorder=z + 1)


def flame(x, y, s=1., z=22):
    f = lambda k: [(x + a * s * k, y + b * s * k) for a, b in ((0, -4), (4.2, -3.6), (4.4, 1.2), (1.6, 3.2), (2.2, 5.4), (.9, 6.6), (-.2, 8), (-.4, 4.4), (-4.6, 3.6), (-4.4, -3.4), (0, -4))]; cd = [1] + [4] * 9 + [2]
    for k, c in ((1, CRIM), (.55, GOLD)): ax.add_patch(PathPatch(Path(f(k), cd), fc=c, ec='none', zorder=z))


def battery(x, y, s=1., z=22): ax.add_patch(FancyBboxPatch((x - 4.4 * s, y - 2.6 * s), 8 * s, 5.2 * s, boxstyle=f'round,pad=0,rounding_size={.8 * s}', fc='white', ec=OCHRE, lw=1.05 * s, zorder=z)); ax.add_patch(Rectangle((x + 3.8 * s, y - 1.2 * s), 1.1 * s, 2.4 * s, fc=OCHRE, ec='none', zorder=z)); ax.add_patch(Rectangle((x - 3.5 * s, y - 1.7 * s), 1.8 * s, 3.4 * s, fc=OCHRE, ec='none', zorder=z))


# ------------------------------------------------ example scene (schematic, simulated)
def build():
    """one simulated fire for the scene and five that stand for the training set"""
    import sim; F = None; T = []
    for k in range(400):
        q = sim.fire(np.random.default_rng(900 + k)); f = np.isfinite(q); yy, xx = np.where(f)
        if .17 < f.mean() < .27 and yy.min() > 6 and yy.max() < 58 and xx.min() > 6 and xx.max() < 58 and len(np.unique((q[f] * 8).astype(int))) >= 8 and (np.ptp(xx) > 36): F = q.astype(float); break
    for sd in range(4000, 4200):
        q = sim.fire(np.random.default_rng(sd))
        if .14 < np.isfinite(q).mean() < .34 and len(T) < 5: T.append((sd % 7, q))
    return dict(scene=F, train=T)


M0 = stored('method', build); F0 = M0['scene']
def scene():
    """hand-spread sensors and five gateways so that the schematic stays legible"""
    r = np.random.default_rng(21); P = []
    while len(P) < 40:
        p = r.uniform(4, 60, 2)
        if all(np.hypot(*(p - q)) > 7.6 for q in P): P.append(p)
        elif r.random() < .002: break
    p = np.array(P); z = np.array([[14, 12], [13, 48], [36, 31], [53, 10], [51, 53]], float); p = p[(((p[:, None] - z[None]) ** 2).sum(-1).min(1) > 40)]; d = p[:, None] - z[None]; p = p[~((np.abs(d[..., 1]) < 6.5) & (d[..., 0] > -17) & (d[..., 0] < 9)).any(1)]; from scipy.ndimage import label; lb, nl = label(np.isfinite(F0)); small = [np.argwhere(lb == i).mean(0) for i in range(1, nl + 1) if (lb == i).sum() < 40]; p = p[[all(np.hypot(*(q - m)) > 6.5 for m in small) for q in p]]; gw = ((p[:, None] - z[None]) ** 2).sum(-1).argmin(1); T = F0[p[:, 0].astype(int), p[:, 1].astype(int)]; N = len(p); c = np.where(np.isfinite(T), 0, -1); lost = 3; c[(gw == lost) & (c != 0)] = 1; free = np.where(c == -1)[0]; c[r.choice(free, 3, replace=False)] = 2
    return dict(p=p, z=z, gw=gw, cause=c, alive=(c < 0).astype(float), s=np.where(c == 0, np.where(np.isfinite(T), T, 1), .5)), lost
S, LOST = scene()
bgr = relief(3)
panel(3, 160, 3, 265, '#F5EBD6', '#D9C79E'); panel(166, 384, 3, 265, '#E4ECF4', '#A9BCD1'); panel(390, 588, 3, 265, '#F6E7DC', '#DDB39A'); panel(594, 713, 3, 265, '#E3ECE5', '#A8BFB2')
H(11, 256, 'Silent sensor network', '#7A5A1C'); H(174, 256, 'Summation over causes', NAVY); H(398, 256, 'Learned wildfire prior', '#94442F'); H(601, 256, 'Fire map, causes', '#3F5F52')

# ------------------------------------------------ network over the hidden fire
P1 = lambda u, v, z=0: (np.asarray(10 + 104 * u + 38 * v), np.asarray(109 + z + 52 * v))
def plane(img, z, cmap, alpha=1., ec=INK, vmin=None, vmax=None, P=P1, zo=4, lw=.7, **k):
    n = img.shape[0]; u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(1, 0, n + 1)); X, Y = P(u, v, z); m = ax.pcolormesh(X, Y, img, cmap=cmap, vmin=vmin, vmax=vmax, alpha=alpha, zorder=zo, shading='flat', rasterized=True, lw=0, antialiased=False); c = [P(a, b, z) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]; ax.add_patch(Polygon([(float(a), float(b)) for a, b in c], fc='none', ec=ec, lw=lw, zorder=zo + .3, joinstyle='round')); return m
plane(bgr[::2, ::2], 0, PAPER, vmin=0, vmax=1); A = np.ma.masked_invalid(np.where(np.isfinite(F0), F0, np.nan)); plane(A, 0, FIRE, vmin=0, vmax=1, zo=4.1)
u, v = np.meshgrid((np.arange(64) + .5) / 64, 1 - (np.arange(64) + .5) / 64); Zs = gf(np.where(np.isfinite(F0), F0, 1.15), .8); ax.contour(*P1(u, v), Zs, [.12, .28, .45, .62, .8], colors='white', linewidths=.5, zorder=4.4); ax.contour(*P1(u, v), Zs, [1.04], colors=[CRIM], linewidths=1., zorder=4.5)
Z2 = 65; plane(np.ones((2, 2)), Z2, LSC.from_list('w', ['#FFFFFF', '#FFFFFF']), alpha=.62, zo=8, ec=NAVY); pos = lambda p, z: P1(p[1] / 64, 1 - p[0] / 64, z)
for a in np.linspace(0, 1, 9)[1:-1]: ax.plot(*zip(P1(a, 0, Z2), P1(a, 1, Z2)), c=NAVY, lw=.25, alpha=.3, zorder=8.2); ax.plot(*zip(P1(0, a, Z2), P1(1, a, Z2)), c=NAVY, lw=.25, alpha=.3, zorder=8.2)
ndead = np.arange(len(S['z'])) == LOST
for i in range(len(S['s'])):
    x, y = pos(S['p'][i], Z2); a = S['alive'][i] > 0; zx, zy = pos(S['z'][S['gw'][i]], Z2); ax.plot([x, zx], [y, zy + 1], c=STEEL if a else GREY, lw=.55, alpha=.75, zorder=9, ls='-' if a else (0, (2, 1.4)))
    if S['cause'][i] == 0: x0, y0 = pos(S['p'][i], 0); ax.plot([x, x0], [y, y0], c=CRIM, lw=.6, alpha=.75, zorder=7.5, ls=(0, (2.5, 1.2))); ax.add_patch(Circle((x0, y0), 1.2, fc=CRIM, ec='white', lw=.3, zorder=7.6))
    ax.add_patch(Circle((x, y), 2.3, fc=SAGE if a else 'white', ec='white' if a else INK, lw=.35 if a else .9, zorder=10))
for m in range(len(S['z'])): tower(*[float(k) for k in pos(S['z'][m], Z2)], s=.95, dead=ndead[m], z=12)
ax.text(11, 239, 'sensors, gateways', fontsize=8, ha='left', va='center', zorder=30); ax.text(11, 100, 'hidden arrival time $T(x)$', fontsize=8, ha='left', va='center', zorder=30)

# ------------------------------------------------ packet record
rows = []; order = [m for m in np.argsort([-(S['alive'][S['gw'] == m] == 0).sum() for m in range(len(S['z']))])]
pick = [([1., 1., .62, 1.], 1.), ([.42, .43, .425, .21], .43), ([.74, 1., .56, 1.], 1.)]; y = 87.5; xa, xb = 26, 152; tt = lambda s: xa + (xb - xa) * s; ends = []
for gi, (sv, ug) in enumerate(pick):
    ys = []
    for s_ in sv: h = np.arange(0, s_, .028) + g.uniform(0, .02); h = h[h < s_]; ax.add_collection(LineCollection([[(tt(a), y - 1.95), (tt(a), y + 1.95)] for a in h], colors=NAVY if s_ == 1 else shade(NAVY, .25), lw=.75, zorder=8)); ends.append((tt(s_), y, s_)); ax.plot([tt(0), tt(1)], [y, y], c=LGREY, lw=.4, zorder=7); ys.append(y); y -= 5.65
    ax.plot([19, 16.5, 16.5, 19], [ys[0] + 2, ys[0] + 2, ys[-1] - 2, ys[-1] - 2], c=NAVY, lw=.7, zorder=8); tower(10, np.mean(ys) - 1, .9, dead=ug < 1)
    if ug < 1: ax.add_patch(Rectangle((tt(.43) - 2.2, ys[-2] - 3), 4.4, ys[0] - ys[-2] + 6, fc=STEEL, alpha=.28, ec='none', zorder=7.8))
    y -= 2.5
for x, yy_, s_ in ends:
    if s_ < 1: ax.add_patch(Circle((x + 1.6, yy_), 1.9, fc='white', ec=CRIM, lw=.95, zorder=9))
ax.annotate('', (149, 10), (111, 10), arrowprops=dict(arrowstyle='-|>,head_length=.35,head_width=.16', lw=.8, color=INK), zorder=9); ax.text(26, 10, 'last packet heard', fontsize=8, ha='left', va='center', zorder=30); ax.text(154, 10, '$t$', fontsize=8.6, ha='center', va='center', zorder=30)

# ------------------------------------------------ competing explanations
bx = [172, 225, 278, 331]; bw, bh, by = 47, 27, 210; t = np.linspace(0, 1, 200)
names = ['fire', 'gateway', 'fault', 'reporting']; cs_ = [CRIM, STEEL, OCHRE, SAGE]
fn = [np.exp(-.5 * ((t - .55) / .06) ** 2) + .02, np.where((t > .5) & (t < .56), 1, .015) + np.where(t < .5, .42 * np.exp(-(.5 - t) / .12), 0), .34 * np.exp(-.5 * t), np.where(t < .72, 1 - .12 * t, .16)]
TW = {'fire': 7.8, 'gateway': 20.8, 'fault': 11.}
for x, n, c, f, i in zip(bx, names, cs_, fn, range(4)):
    ax.add_patch(FancyBboxPatch((x, by), bw, bh, boxstyle='round,pad=0,rounding_size=3', fc='white', ec=c, lw=.9, zorder=6)); X = x + 4 + t * (bw - 8); ax.fill_between(X, by + 4, by + 4 + f * 19, color=c, alpha=.28, lw=0, zorder=7); ax.plot(X, by + 4 + f * 19, c=c, lw=1.3, zorder=8); ax.plot([x + 3, x + bw - 3], [by + 4] * 2, c=INK, lw=.5, zorder=8); tx = x + bw / 2 + (3.5, 2.2, 3.8, 0)[i]; ax.text(tx, by + bh + 6.2, n, color=ink(c, '#EFF3F8'), fontweight=600, **{**T8, 'fontsize': 7.6}); cause_mark(ax, tx - TW.get(n, 0) - 5.2, by + bh + 6, 3., np.eye(3)[i], 25, .4, 0) if i < 3 else None
flame(bx[0] + 9, by + 17, .82); tower(bx[1] + 10, by + 16, .95, c=STEEL, dead=True); battery(bx[2] + 34, by + 21, .95); ax.add_patch(Circle((bx[3] + 38, by + 20), 3, fc=SAGE, ec='white', lw=.6, zorder=22))

# ------------------------------------------------ gateway trees
gx = [204, 275, 346]; gy = 178.5; cy = 135.5; nk = [5, 4, 5]; cd = {}; mix = [[(.86, .06, .08), None, (.1, .05, .85), None, (.8, .1, .1)], [(.07, .9, .03), (.05, .92, .03), (.55, .38, .07), (.06, .9, .04)], [None, (.12, .06, .82), (.9, .04, .06), None, (.75, .1, .15)]]
for a, (x, n) in enumerate(zip(gx, nk)):
    xs = x + (np.arange(n) - (n - 1) / 2) * 13.6
    for j, xc in enumerate(xs):
        for off, c, st in ((-1.1, STEEL, 0), (1.1, CRIM, 1)):
            p, q = ((xc + off, cy + 7.5), (x + off, gy - 9)) if st == 0 else ((x + off, gy - 9), (xc + off, cy + 8)); curve(p, q, .55, c, .75, .8, 9, True, True)
        m = mix[a][j]; cd[a, j] = xc
        if m is None: ax.add_patch(Circle((xc, cy), 4.2, fc=SAGE, ec='white', lw=.8, zorder=14))
        else: cause_mark(ax, xc, cy, 5.4, m, 14, .55, .35)
        ax.plot([xc, xc], [cy - 6, 116], c=GREY, lw=.6, zorder=8)
        b = g.dirichlet(np.ones(6) * .7) if m is None else None; pk = {(0, 0): 1, (0, 4): 2, (1, 2): 3, (2, 2): 4, (2, 4): 3}.get((a, j)); b = np.exp(-.5 * ((np.arange(6) - (pk if pk is not None else 5.4)) / (.8 if pk is not None else .7)) ** 2) + .06; b = b / b.max()
        for k in range(6): ax.add_patch(Rectangle((xc - 5.4 + 1.8 * k, 100), 1.7, 1.5 + 14.5 * b[k], fc=FIRE(k / 5.2), ec='none', zorder=10))
        ax.plot([xc - 6, xc + 6], [100, 100], c=INK, lw=.55, zorder=11)
    ax.add_patch(RegularPolygon((x, gy), 6, radius=10.5, fc='white', ec=NAVY, lw=1.1, zorder=15)); tower(x, gy - .6, .92, dead=a == 1, z=16); zz = np.linspace(-1, 1, 80)
    ax.text(x + 13, gy + 3, '$u_%d$' % (a + 1), fontsize=8.5, ha='left', va='center', zorder=20)
ax.text(270, 91, 'belief $b_i(k)$ at each site', **T8)
ax.text(272, 70.5, r'$L_i(k)\propto\int p(u)\,\phi_i(u,k)\prod_{j\neq i}\Phi_j(u)\,du$', fontsize=9, ha='center', va='center', zorder=30, path_effects=[pe.withStroke(linewidth=2.4, foreground='#F2F6FA', alpha=.95)])
# explanations feed the trees
for x, c in zip(bx, cs_):
    for a in range(3): curve((x + bw / 2, by), (gx[a] + (bx.index(x) - 1.5) * 3.5, gy + 10.5), .5, c, .65, .55, 5, True)
# packet record feeds the children
E_ = [(x, y_) for x, y_, s_ in ends]; ch = [(cd[a, j], cy) for a in range(3) for j in range(nk[a])]
for i, (x, y_, s_) in enumerate(ends): j = min(i + (i >= 5) , 13); curve((x + 3.6 if s_ < 1 else 152, y_), (ch[j][0] - 3, cy - 6.5), .62, CRIM if s_ < 1 else SAGE, .6, .5, 5)

# ------------------------------------------------ self-calibration dials
dx = [187, 214.5, 242, 269.5, 297]; dy = 27.5
for x, l, v_, c in zip(dx, [r'$\lambda_o$', r'$\lambda_c$', r'$\kappa$', r'$\rho$', r'$q$'], (.35, .6, .45, .25, .85), (OCHRE, STEEL, RUST, CRIM, NAVY)):
    for th0 in np.linspace(180, 6, 30): ax.add_patch(Wedge((x, dy), 11.5, th0 - 6.2, th0, width=3.7, fc=shade(c, .72 - .72 * (180 - th0) / 180), ec='none', zorder=8))
    an = np.pi * (1 - v_); ax.plot([x, x + 9.8 * np.cos(an)], [dy, dy + 9.8 * np.sin(an)], c=INK, lw=1.2, zorder=10, solid_capstyle='round'); ax.add_patch(Circle((x, dy), 1.7, fc=INK, ec='white', lw=.4, zorder=11)); ax.text(x, dy - 10, l, fontsize=8.6, ha='center', va='center', zorder=30)
ax.text(242, 47.5, 'failure rates', **T8)
ax.text(345.5, 29.5, 'update in\nclosed form', fontsize=7.8, ha='center', va='center', zorder=30, linespacing=1.12); ax.add_patch(FancyBboxPatch((314.5, 12), 62, 35, boxstyle='round,pad=0,rounding_size=4', fc='white', ec=NAVY, lw=.8, zorder=7)); ax.annotate('', (308, 29), (314.5, 29), arrowprops=dict(arrowstyle='-|>,head_length=.32,head_width=.16', lw=1., color=NAVY), zorder=9)
ribbon([(378, 131), (388, 100), (368, 84), (368, 53)], 2.6, 2.6, STEEL, NAVY, 6, .55)
ribbon([(175, 26), (164, 55), (163, 172), (170, 215)], 2.5, 3.5, NAVY, STEEL, 6, .55); 

# ------------------------------------------------ set convolution planes
def mini(cx, cy_, w, h, s, img, cmap, ec, zo, vmin=0, vmax=1, alpha=1.): P = lambda u, v, z=0: (np.asarray(cx + w * u + s * v), np.asarray(cy_ + h * v)); plane(img, 0, cmap, alpha, ec, vmin, vmax, P, zo, .6); return P
imp = np.zeros((64, 64)); cz = S['cause'] == 0; pp = S['p'].astype(int)
for i in range(len(S['s'])): imp[pp[i, 0], pp[i, 1]] += 1. if S['cause'][i] == 0 else -.6 if S['alive'][i] else .12
PL = []
for k, (sg, yb) in enumerate(((1.6, 200), (3.6, 157), (7.5, 114))): m = gf(imp, sg); m = m / np.abs(m).max(); PL.append(mini(396, yb, 34, 26, 15, m[::2, ::2], SIG, INK, 8, -1, 1))
ax.text(397, 236, 'set convolution', fontsize=8, ha='left', va='center', zorder=30)
for a in range(3):
    for j in range(nk[a]):
        for k in range(3): i = (a * 5 + j * 7 + k * 11) % len(pp); q = PL[k](pp[i, 1] / 64, 1 - pp[i, 0] / 64); curve((cd[a, j] + 2, cy + 5.5), (float(q[0]), float(q[1])), .5, CAUSE[int(np.argmax(mix[a][j]))] if mix[a][j] else SAGE, .45, .42, 7.5 if k else 7.4)

# ------------------------------------------------ U-Net slabs with attention bottleneck
def slab(x, y_, w, h, d, c, z): ax.add_patch(Polygon([(x, y_), (x + w, y_), (x + w, y_ + h), (x, y_ + h)], fc=c, ec=INK, lw=.55, zorder=z)); ax.add_patch(Polygon([(x, y_ + h), (x + w, y_ + h), (x + w + d, y_ + h + d * .6), (x + d, y_ + h + d * .6)], fc=shade(c, .35), ec=INK, lw=.55, zorder=z)); ax.add_patch(Polygon([(x + w, y_), (x + w + d, y_ + d * .6), (x + w + d, y_ + h + d * .6), (x + w, y_ + h)], fc=shade(c, -.18), ec=INK, lw=.55, zorder=z))
uy = 168; sl = [(455, 74, 5, 11, '#E9C9A8'), (467, 50, 6.5, 8, '#DBA27C'), (480, 30, 8, 6, '#C77A57'), (497, 50, 6.5, 8, '#DBA27C'), (510, 74, 5, 11, '#E9C9A8')]
for k, (x, h, w, d, c) in enumerate(sl): slab(x, uy - h / 2, w, h, d, c, 12 + k)
for (a, b, dy_) in ((0, 4, 52), (1, 3, 38)): xa_, xb_ = sl[a][0] + 6, sl[b][0] + 4; ax.add_patch(FancyArrowPatch((xa_, uy + sl[a][1] / 2 + 7), (xb_, uy + sl[b][1] / 2 + 7), connectionstyle='arc3,rad=-.32', arrowstyle='-|>,head_length=2.6,head_width=1.4', mutation_scale=1, lw=.85, color=RUST, zorder=11))
an = np.linspace(0, 2 * np.pi, 9)[:-1]; ax_c, ay_c, ar = 486, 125, 11; pt = np.c_[ax_c + ar * 1.45 * np.cos(an), ay_c + ar * .85 * np.sin(an)]
for i in range(8):
    for j in range(i): ax.plot(*zip(pt[i], pt[j]), c=RUST, lw=.35 + .9 * ((i * j) % 5 == 1), alpha=.55, zorder=12)
for p in pt: ax.add_patch(Circle(p, 2, fc='#C77A57', ec=INK, lw=.45, zorder=13))
ax.plot([484, 486], [uy - 15, ay_c + ar], c=RUST, lw=.8, zorder=11, ls=(0, (2, 1))); ax.text(486, 108.5, 'attention', **T8); ax.text(489, 227.5, 'U-Net', fontweight=600, **T8)
for k, P in enumerate(PL): q = P(1, .5); curve((float(q[0]) + 1, float(q[1])), (454, uy + (1 - k) * 18), .5, RUST, 1.1, .85, 10, False, True)

# ------------------------------------------------ belief volume
BV = []
for k in range(6): e = (k + 1) / 6; m = np.where(np.isfinite(F0), np.exp(-.5 * ((F0 - e + .08) / .11) ** 2), 0); m = gf(m, 1.1); c = LSC.from_list('b', ['#FFFFFF', FIRE(min(k / 5.4, .93))]); BV.append(mini(534, 114 + 15.6 * k, 34, 26, 15, (m / m.max())[::2, ::2], c, INK, 14 + k * .5, 0, 1, .93))
ax.text(556, 234, 'arrival-time\nbeliefs', fontsize=8, ha='center', va='center', zorder=30, linespacing=1.05)
for k in range(6): q = BV[k](0, .5); curve((522, uy + (k - 2.5) * 7), (float(q[0]) - 1, float(q[1])), .5, RUST, .75, .8, 11, False, k in (1, 4))
# feedback of beliefs to the trees
ribbon([(556, 112), (556, 79), (520, 79), (470, 79), (430, 79), (408, 81), (384, 89), (372, 93.5), (366, 94), (361, 94)], 13, 9, '#D98C6E', STEEL, 13, .42)
ax.text(484, 78.6, 'own evidence partly removed', fontsize=8, ha='center', va='center', zorder=31, )
# simulated fires that teach the prior
xs = 397
for bg_, q in M0['train']:
    f = np.isfinite(q)
    a_ = ax.imshow(relief(bg_, 64), extent=(xs, xs + 34, 21, 55), cmap=PAPER, zorder=7, aspect='auto', vmin=0, vmax=1); Z = zoom(gf(np.where(f, q, 1.2), .7), 3, order=1); ax.imshow(np.ma.masked_greater(Z, 1.08), extent=(xs, xs + 34, 21, 55), cmap=FIRE, vmin=0, vmax=1, zorder=7.2, aspect='auto'); ax.add_patch(Rectangle((xs, 21), 34, 34, fc='none', ec=INK, lw=.6, zorder=8)); xs += 37.4
ax.text(489, 13.6, 'prior trained on simulated wildfires', **T8)
for x in (414, 451, 489, 526, 563): curve((x, 55.5), (486 + (x - 489) * .13, 70), .5, GREY, .7, .9, 6, True)
ax.annotate('', (486, 103), (486, 86.5), arrowprops=dict(arrowstyle='-|>,head_length=.3,head_width=.15', lw=.8, color=GREY, ls='-'), zorder=6)

# ------------------------------------------------ outputs
def sq(x0, y0, w, y_, ec=INK):
    ax.imshow(bgr, extent=(x0, x0 + w, y0, y0 + w * .86), cmap=PAPER, zorder=7, aspect='auto', vmin=0, vmax=1); ax.add_patch(Rectangle((x0, y0), w, w * .86, fc='none', ec=ec, lw=.7, zorder=12)); return lambda p: (x0 + p[1] / 64 * w, y0 + (1 - p[0] / 64) * w * .86)
m1 = sq(602.5, 158.2, 102, None); Z = zoom(gf(np.where(np.isfinite(F0), F0, 1.15), 1.1), 4, order=1); E1 = (602.5, 704.5, 158.2, 158.2 + 102 * .86); ax.imshow(np.ma.masked_greater(Z, 1.04), extent=E1, cmap=FIRE, vmin=0, vmax=1, zorder=8, aspect='auto'); X = np.linspace(602.5, 704.5, 256); Yy = np.linspace(E1[3], E1[2], 256); ax.contour(X, Yy, Z, [.12, .26, .4, .54, .68, .82], colors='white', linewidths=.55, zorder=9); ax.contourf(X, Yy, Z, [.985, 1.095], colors=[CRIM], alpha=.16, zorder=8.5); ax.contour(X, Yy, Z, [1.04], colors=[INK], linewidths=1.15, zorder=10)
ax.text(653.5, 152.6, 'arrival and perimeter', **T8)
m2 = sq(602.5, 56, 102, None); ax.contour(X, Yy - 102.2, Z, [1.04], colors=[CRIM], linewidths=.9, zorder=8, linestyles='--')
for i in range(len(S['s'])):
    x, y = m2(S['p'][i])
    if S['alive'][i]: ax.add_patch(Circle((x, y), 1.7, fc=SAGE, ec='white', lw=.3, zorder=10)); continue
    c = S['cause'][i]; w_ = np.full(3, .07); w_[c] = .86; cause_mark(ax, x, y, 3.9, w_, 11, .45, .25)
ax.text(653.5, 49.8, 'cause of each silence', **T8)
for k in range(4): x0 = 602.5 + 25.8 * k; ax.imshow(bgr, extent=(x0, x0 + 24.6, 18.4, 43), cmap=PAPER, zorder=7, aspect='auto', vmin=0, vmax=1); ax.imshow(np.ma.masked_greater(Z, .22 + .27 * k if k < 3 else 1.04), extent=(x0, x0 + 24.6, 18.4, 43), cmap=FIRE, vmin=0, vmax=1, zorder=8, aspect='auto'); ax.add_patch(Rectangle((x0, 18.4), 24.6, 24.6, fc='none', ec=INK, lw=.55, zorder=9))
ax.annotate('', (705, 14.8), (602, 14.8), arrowprops=dict(arrowstyle='-|>,head_length=.3,head_width=.15', lw=.7, color=INK), zorder=9); ax.text(653.5, 8.6, 'any past perimeter', **T8)
for k in range(6): q = BV[k](1, .5); curve((float(q[0]) + 1, float(q[1])), (600, 204 + (k - 2.5) * 9), .5, FIRE(k / 6), .9, .9, 16, False, k in (0, 5))
# posteriors of the causes go straight to the output
ribbon([(381, 128), (388, 115), (386, 28), (392, 12), (398, 4), (440, 5.5), (489, 5.5), (560, 5.5), (589, 0), (591, 40), (592, 80), (592, 98), (596, 100)], 2.2, 2.2, NAVY, SAGE, 4, .6)
fig.savefig(sys.argv[1] + '/fig1_method.pdf'); fig.savefig(sys.argv[1] + '/fig1_method.png', dpi=400) if os.environ.get('PNG') else None; print('fig1 %.3f x %.3f in, %.2f' % (W, W * YM / XM, XM / YM))
