"""Reconstructions of test fires. usage: fig5_maps.py out"""
import sys; from figstyle import *; from scipy.ndimage import gaussian_filter as gf, zoom
setup(8.5, 8, 9); pick = np.load('figs/maps.npy', allow_pickle=True).item()['cases']; n = len(pick); rows = ['silences', 'observed', 'Dead Reck.', 'ConvCNP']; TIT = dict(pt='PT', feds='US 16–18', medeu='Med.', feds_new='US 14–15')
left, key, gx, gy, head = .17, .72, .02, .02, .3; sep = .12; cw = (W - left - key - gx * (n - 1) - sep) / n; H = head + 4 * cw + 3 * gy + .02; fig = plt.figure(figsize=(W, H)); inch = lambda x, y, w, h: [x / W, y / H, w / W, h / H]; ns = sum(q['kind'] == 'sim' for q in pick); xl = lambda j: left + j * (cw + gx) + sep * (j >= ns)
def perimeter(ax, m): X = np.linspace(0, 64, 256); ax.contour(X, X, zoom(gf(m.astype(float), .55), 4, order=1), [.5], colors=[CRIM], linewidths=.8, linestyles=[(0, (2.4, 1.))], zorder=5)
for j, q in enumerate(pick):
    c, y = q, q['y']; bg = relief(q['i'] % 11, 128); tr = y <= 1; ext = (0, 64, 64, 0); dd = c['alive'] == 0
    for r in range(4):
        ax = fig.add_axes(inch(xl(j), H - head - (r + 1) * cw - r * gy, cw, cw))
        if r == 0: ax.imshow(bg, extent=ext, cmap=PAPER, vmin=0, vmax=1); ax.scatter(c['p'][~dd, 1], c['p'][~dd, 0], s=1.3, c=SAGE, lw=0, zorder=3); ax.scatter(c['p'][dd, 1], c['p'][dd, 0], s=4.4, c=FIRE(np.clip(c['s'][dd], 0, 1)), ec=INK, lw=.25, zorder=4); ax.set_xlim(0, 64); ax.set_ylim(64, 0); ax.set_xticks([]); ax.set_yticks([]); letter(ax, 'abcdefghijk'[j], TIT[q['src']] if q['kind'] == 'sim' else q['tag'], dy=2.6, size=8.5 if q['kind'] == 'sim' else 8.8, gap=2.2)
        elif r == 1: firemap(ax, y, ext, True, bg, outline=0, lw=.4); perimeter(ax, tr)
        else:
            B, Tq = q[('proposed', 'convcnp')[r - 2]]; firemap(ax, Tq.astype(float), ext, True, bg, burnt=B, outline=.85, lw=.4); perimeter(ax, tr); iou = (B & tr).sum() / (B | tr).sum(); u_ = B | tr
            if r == 2: [ax.scatter(c['p'][dd][k, 1], c['p'][dd][k, 0], s=(4.6, 3.6, 3.6)[i], marker=SHAPE[i], c=CAUSE[i], ec='white', lw=.25, zorder=6) for i in range(3) for k in [q['cause'][dd].argmax(1) == i]]
            z = np.zeros((64, 64)); [z.__setitem__((int(a), int(b)), 1) for a, b in (c['p'][dd] if r == 2 else [])]; u_ = u_ + 2 * z
            cs_ = [(u_[48:, :26].sum(), 2, 61.5, 'left', 'bottom'), (u_[48:, 38:].sum(), 62, 61.5, 'right', 'bottom'), (u_[:16, :26].sum(), 2, 2.5, 'left', 'top'), (u_[:16, 38:].sum(), 62, 2.5, 'right', 'top')]; k_ = min(cs_, key=lambda v: v[0]); import matplotlib.patheffects as pe; ax.text(k_[1], k_[2], f'{iou:.3f}'[1:], fontsize=7.8, fontweight=600, ha=k_[3], va=k_[4], zorder=9, path_effects=[pe.withStroke(linewidth=1.8, foreground='white', alpha=.85)])
        for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(.5); s.set_color('#8A93A0')
        if j == 0: ax.annotate(rows[r], (0, .5), xycoords='axes fraction', xytext=(-2.5, 0), textcoords='offset points', rotation=90, ha='right', va='center', fontsize=8.2, fontweight=600, color=CRIM if r == 2 else INK)
for a, b, t in ((0, ns - 1, 'simulated outages'), (ns, n - 1, 'measured outages')): x0, x1 = xl(a), xl(b) + cw; fig.text((x0 + x1) / 2 / W, 1 - .06 / H, t, fontsize=8.6, fontweight=600, ha='center', va='center'); [fig.add_artist(plt.Line2D([u / W, v / W], [1 - .06 / H] * 2, c=GREY, lw=.6)) for u, v in ((x0, (x0 + x1) / 2 - .52), ((x0 + x1) / 2 + .52, x1))]
kx = W - key + .05; K = fig.add_axes(inch(kx, 0, W - kx, H)); K.axis('off'); K.set_xlim(0, W - kx); K.set_ylim(0, H); mid = lambda r: H - head - (r + .5) * cw - r * gy; T = lambda x, y, t, **k: K.text(x, y, t, **{**dict(fontsize=8, va='center', ha='left'), **k})
K.scatter([.05], [mid(0) + .2], s=6, c=SAGE, lw=0); T(.13, mid(0) + .2, 'reporting'); K.scatter([.05], [mid(0) + .05], s=12, c='white', ec=INK, lw=.6); T(.13, mid(0) + .05, 'silent')
yb, yt = mid(1) - .28, mid(0) - .22; K.imshow(np.linspace(1, 0, 256)[:, None], extent=(0, .1, yb, yt), aspect='auto', cmap=FIRE, zorder=2); T(.13, yt - .04, 'map'); T(.13, yt - .155, 'time'); T(.13, yb + .04, 'ignition', fontsize=7.8)
y2 = mid(2) + .05
for i, t in enumerate(('fire', 'gateway', 'fault')): K.scatter([.05], [y2 + .26 - .14 * i], s=(12, 10, 9)[i], marker=SHAPE[i], c=CAUSE[i], lw=0); T(.13, y2 + .26 - .14 * i, t, fontsize=7.8)
y3 = mid(3) + .22; K.plot([0, .1], [y3] * 2, c=INK, lw=1); T(.13, y3, 'inferred', fontsize=7.8); K.plot([0, .1], [y3 - .15] * 2, c=CRIM, lw=1, ls=(0, (2, 1))); T(.13, y3 - .15, 'observed', fontsize=7.4); K.set_xlim(0, W - kx); K.set_ylim(0, H)
fig.savefig(sys.argv[1] + '/fig5_maps.pdf'); fig.savefig(sys.argv[1] + '/fig5_maps.png', dpi=400) if __import__('os').environ.get('PNG') else None; print('fig5 %.3f x %.3f in, %.2f' % (W, H, W / H))
