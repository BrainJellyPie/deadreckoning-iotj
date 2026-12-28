"""Recorded silences of a real network: Glass fire and power shutoffs, Sonoma and Napa counties, autumn 2020. usage: fig2_real.py out"""
import sys, os, json, glob; from figstyle import *; import pandas as pd
from matplotlib.lines import Line2D; from matplotlib.path import Path; from matplotlib.patches import PathPatch; from scipy.ndimage import gaussian_filter as gf, zoom
setup(8.5, 8, 9.5); Z = np.load('figs/glass.npy', allow_pickle=True).item(); A, T = Z['A'], Z['T']; idx = pd.date_range('2020-08-01', '2020-11-06', freq='h', tz='UTC', inclusive='left')
NAMES = dict(naive='All silences as fire', proposed='Dead Reckoning', convcnp='ConvCNP', anp='ANP', gridtnp='Grid TNP', gnn='GNN'); ORDER = list(NAMES)[1:]; COL = dict(proposed=CRIM, convcnp=NAVY, anp=STEEL, gridtnp=SAGE, gnn=OCHRE); DASH = dict(anp=(0, (4, 1.2)), gridtnp=(0, (1.6, 1)), gnn=(0, (5, 1, 1.4, 1))); MARK = dict(proposed='o', convcnp='s', anp='^', gridtnp='D', gnn='v')
H = 1.92; fig = plt.figure(figsize=(W, H)); inch = lambda x, y, w, h: [x / W, y / H, w / W, h / H]; top = H - .2; bot = .35

# (a) share of silent sensors through the autumn
a = fig.add_axes(inch(.385, 1.25, 2.08, top - 1.25)); i0 = idx.get_loc(pd.Timestamp('2020-09-14', tz='UTC')); S = pd.DataFrame(A, index=idx); seen = S.cummax() & (S[::-1].cummax()[::-1]); q = ((~S.rolling(3, min_periods=1).max().astype(bool)) & seen).sum(axis=1) / seen.sum(axis=1) * 100; q = q[i0:]; x = np.arange(len(q)) / 24
im = a.imshow(np.linspace(0, 1, 64)[:, None], extent=(x[0], x[-1], 0, 34), aspect='auto', origin='lower', cmap=LSC.from_list('s', [shade(STEEL, .82), shade(STEEL, .1)]), zorder=1)
clip = PathPatch(Path(np.r_[[(x[0], 0)], np.c_[x, q.values], [(x[-1], 0)]]), transform=a.transData, fc='none', ec='none'); a.add_patch(clip); im.set_clip_path(clip); a.plot(x, q.values, c=INK, lw=.7, zorder=3); day = lambda s: (pd.Timestamp(s, tz='UTC') - idx[i0]).total_seconds() / 86400
for s, e, c, t in (('2020-09-27 11:00', '2020-10-05', CRIM, 'Glass fire'), ('2020-10-14 18:00', '2020-10-16 20:00', OCHRE, 'shutoff'), ('2020-10-25 18:00', '2020-10-28 06:00', OCHRE, 'shutoff')): a.axvspan(day(s), day(e), color=c, alpha=.14, lw=0, zorder=0); a.text((day(s) + day(e)) / 2, 42.6, t, ha='center', va='top', fontsize=8, color=ink(c, '#F3E6E6'), fontweight=600)
tk = ['2020-09-15', '2020-10-01', '2020-10-15', '2020-11-01']; a.set_xticks([day(d) for d in tk], ['Sep 15', 'Oct 1', 'Oct 15', 'Nov 1']); a.set_xlim(x[0], x[-1]); a.set_ylim(0, 43); a.set_yticks([0, 10, 20, 30]); a.set_ylabel('Silent (%)'); letter(a, 'a', f'Silent share of {A.shape[1]} sensors', dx=-20)

# (b) inside against outside the burnt area
b = fig.add_axes(inch(.385, bot, 1.0, .535)); gl = Z['glass']; hs = Z['hours']; R = {True: [], False: []}
for c in gl:
    y = c['y']; u = c['p'].astype(int); ins = y[u[:, 0], u[:, 1]] <= 1; d = c['alive'] == 0
    for k in R: n = (ins == k).sum(); s = (d & (ins == k)).sum(); z = 1.96; ph = s / max(n, 1); cc = (ph + z * z / 2 / n) / (1 + z * z / n); hw = z * np.sqrt(ph * (1 - ph) / n + z * z / 4 / n / n) / (1 + z * z / n); R[k].append((ph * 100, (cc - hw) * 100, (cc + hw) * 100, n))
for k, c in ((True, CRIM), (False, STEEL)): r = np.array(R[k]); b.fill_between(hs, r[:, 1], r[:, 2], color=c, alpha=.17, lw=0); b.plot(hs, r[:, 0], '-o' if k else '--s', c=c, ms=3.5, lw=1.4, mec='white', mew=.5, zorder=4)
b.text(54, 56, 'inside', color=ink(CRIM, '#EBD9DB'), fontsize=8, fontweight=600, ha='right'); b.text(73, 26, 'outside', color=ink(STEEL), fontsize=8, fontweight=600, ha='right'); b.set_ylim(0, 104); b.set_xticks([12, 36, 60]); b.set_yticks([0, 50, 100]); b.set_xlim(10, 74); b.set_xlabel('Hours after ignition', labelpad=1); b.set_ylabel('Silent (%)'); letter(b, 'b', 'Glass fire', dx=-20)
# (c) last packet of the sensors inside the burnt area against the arrival of the front
u = fig.add_axes(inch(1.78, bot, .685, .535)); D = pd.read_csv('results/extra/glass_arrivals.csv'); u.plot([0, 42], [0, 42], c=INK, lw=.7, ls=(0, (3, 2)), zorder=1); u.fill_between([0, 42], [-6, 36], [6, 48], color=CRIM, alpha=.12, lw=0, zorder=0)
u.scatter(D.front, D['last'], s=17, c='none', ec=CRIM, lw=1., zorder=4); u.set_xlim(0, 41); u.set_ylim(0, 41); u.set_xticks([0, 20, 40]); u.set_yticks([0, 20, 40]); u.set_xlabel('Front arrives (h)', labelpad=1); u.set_ylabel('Last packet', labelpad=1, y=.47); letter(u, 'c', 'Timing', dx=-22)

# (d)-(f) maps at 48 h
SHOW = 48; c = gl[Z['show']]; bg = relief(9); Tm = np.where(np.isfinite(T), T, 1e9) / SHOW; ext = (0, 64, 64, 0); zo = (22, 60, 14, 52); m_ = 1.48; x0 = 2.6; gap = .045; y0 = top - m_; dd = c['alive'] == 0
def perimeter(ax): X = np.linspace(0, 64, 256); ax.contour(X, X, zoom(gf((Tm <= 1).astype(float), .55), 4, order=1), [.5], colors=[CRIM], linewidths=1.1, linestyles=[(0, (2.6, 1.1))], zorder=5)
def frame(ax): ax.set_xlim(zo[0], zo[1]); ax.set_ylim(zo[3], zo[2]); ax.set_xticks([]); ax.set_yticks([]); [(s.set_visible(True), s.set_linewidth(.6), s.set_color('#8A93A0')) for s in ax.spines.values()]; ax.scatter(c['p'][~dd, 1], c['p'][~dd, 0], s=6., c=SAGE, ec='white', lw=.3, zorder=6)
ax = fig.add_axes(inch(x0, y0, m_, m_)); firemap(ax, np.where(Tm <= 1, Tm, 9), ext, True, bg, outline=0); perimeter(ax); frame(ax); ax.scatter(c['p'][dd, 1], c['p'][dd, 0], s=14, c=FIRE(np.clip(c['s'][dd], 0, 1)), ec=INK, lw=.6, zorder=7); letter(ax, 'd', 'Observed, 48 h')
for k, (mth, l_) in enumerate((('naive', 'e'), ('proposed', 'f'))):
    f = Z[mth]; ax = fig.add_axes(inch(x0 + (k + 1) * (m_ + gap), y0, m_, m_)); firemap(ax, f['T'].astype(float), ext, True, bg, burnt=f['M']); tr = Tm <= 1; iou = (f['M'] & tr).sum() / (f['M'] | tr).sum(); frame(ax); perimeter(ax); letter(ax, l_, NAMES[mth]); ax.text(.03, .97, 'IoU ' + f'{iou:.3f}'[1:], transform=ax.transAxes, fontsize=8, fontweight=600, ha='left', va='top', zorder=12)
    if f['cause'] is not None: [cause_mark(ax, c['p'][i][1], c['p'][i][0], .95, f['cause'][i], z=9, lw=.45, sep=0, sign=-1) for i in np.where(dd)[0]]
    else: ax.scatter(c['p'][dd, 1], c['p'][dd, 0], s=14, c='white', ec=INK, lw=.7, zorder=7)
# key of the maps in one line below them
K = fig.add_axes(inch(x0, .0, W - x0, y0 - .02)); K.axis('off'); K.set_xlim(0, W - x0); K.set_ylim(0, 1); yk = .47; x = .04
from matplotlib.textpath import TextPath; from matplotlib.font_manager import FontProperties as FP
def item(t, draw, w=.1):
    global x
    draw(x); K.text(x + w, yk - .02, t, fontsize=8, va='center', ha='left'); x += w + TextPath((0, 0), t, size=8, prop=FP(family=FAM)).get_extents().x1 / 72 + .08
item('reporting', lambda x: K.scatter([x], [yk], s=8, c=SAGE, lw=0), .07); item('silent', lambda x: K.scatter([x], [yk], s=14, c='white', ec=INK, lw=.7), .08)
for i, n in enumerate(('fire', 'gateway', 'device fault')): item(n, lambda x, i=i: K.scatter([x], [yk], s=(17, 14, 13)[i], marker=SHAPE[i], c=CAUSE[i], ec=INK, lw=.45), .08)
item('inferred', lambda x: K.plot([x - .04, x + .11], [yk] * 2, c=INK, lw=1.1), .15); item('observed', lambda x: K.plot([x - .04, x + .11], [yk] * 2, c=CRIM, lw=1.1, ls=(0, (2.4, 1.2))), .15)
K.text(x - .03, yk - .02, '0', fontsize=8, va='center', ha='left'); K.imshow(np.linspace(0, 1, 128)[None], extent=(x + .06, W - x0 - .3, yk - .24, yk + .24), aspect='auto', cmap=FIRE, zorder=2); K.text(W - x0 - .005, yk - .02, '48 h', fontsize=8, va='center', ha='right'); K.set_xlim(0, W - x0); K.set_ylim(0, 1)

fig.savefig(sys.argv[1] + '/fig2_real.pdf'); fig.savefig(sys.argv[1] + '/fig2_real.png', dpi=400) if os.environ.get('PNG') else None; print('fig2 %.3f x %.3f in, %.2f' % (W, H, W / H))
