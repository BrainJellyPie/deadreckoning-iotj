"""Accuracy of the maps. usage: fig4_accuracy.py out"""
import sys, json, os; from figstyle import *; from matplotlib.lines import Line2D
setup(8.5, 8, 9.5); S = json.load(open('results/summary5.json')); NAMES = dict(proposed='Dead Reckoning', convcnp='ConvCNP', anp='ANP', gridtnp='Grid TNP', gnn='GNN'); LE = list(NAMES); COL = dict(proposed=CRIM, convcnp=NAVY, anp=STEEL, gridtnp=SAGE, gnn=OCHRE); MK = dict(proposed='o', convcnp='s', anp='^', gridtnp='D', gnn='v'); DS = dict(proposed='-', convcnp='-', anp=(0, (4, 1.2)), gridtnp=(0, (1.6, 1)), gnn=(0, (5, 1, 1.4, 1)))
def line(ax, x, y, k, **a): ax.plot(x, y, c=COL[k], ls=DS[k], marker=MK[k], ms=4 if k == 'proposed' else 3.2, mec='white', mew=.45, lw=1.9 if k == 'proposed' else 1.15, zorder=6 if k == 'proposed' else 4, label=NAMES[k], **a)
def gain(ax, x, a, b): ax.fill_between(x, a, b, color=CRIM, alpha=.11, lw=0, zorder=2)
def ends(ax, x, ys, ks, gap, dx):
    o = np.argsort(ys); y = np.array(ys, float)[o]; z = y.copy()
    for _ in range(200):
        for i in range(len(z) - 1):
            if z[i + 1] - z[i] < gap: m = (z[i] + z[i + 1]) / 2; z[i], z[i + 1] = m - gap / 2, m + gap / 2
    for i, j in enumerate(o): ax.plot([x + dx * .3, x + dx * .85], [y[i], z[i]], c=COL[ks[j]], lw=.6, clip_on=False); ax.text(x + dx, z[i], NAMES[ks[j]], fontsize=7.8, color=ink(COL[ks[j]]), fontweight='bold' if ks[j] == 'proposed' else 600, va='center', ha='left')
dec = lambda v, n=2: f'{v:.{n}f}'.replace('0.', '.', 1)
H = 2.68; fig = plt.figure(figsize=(W, H)); inch = lambda x, y, w, h: [x / W, y / H, w / W, h / H]; top = H - .33
# (a) IoU by data set and kind of loss
CL = [k for k in ('smoothing', 'GP classifier + gateway filter', 'kNN + gateway filter', 'SVM', 'Outage clusters', 'average map') if k in S['sim']]; short = {'kNN + gateway filter': 'kNN + filter', 'GP classifier + gateway filter': 'GP class. + filter', 'smoothing': 'Trees + smoothing', 'average map': 'Average map'}; rows = LE + CL; cols = [('sim_src', s) for s in ('pt', 'feds', 'medeu', 'feds_new')] + [('real_tag', t) for t in ('ordinary', 'shutoff')]; M = np.array([[S[a][k][b]['iou'] if k in S[a] else np.nan for a, b in cols] for k in rows])
a = fig.add_axes(inch(1.06, .02, 2.42, top - .02)); a.imshow(M, cmap=LIGHT, vmin=np.nanmin(M) - .02, vmax=np.nanmax(M), aspect='auto')
for i in range(len(rows)):
    for j in range(len(cols)): a.text(j, i + .03, dec(M[i, j], 3), ha='center', va='center', fontsize=7.9, fontweight='bold' if M[i, j] >= np.nanmax(M[:, j]) - 1e-9 else 'normal')
a.set_yticks(range(len(rows)), [NAMES.get(k, short.get(k, k)) for k in rows]); a.set_xticks([]); a.tick_params(length=0, pad=2, labelsize=7.8); a.get_yticklabels()[0].set_color(CRIM); a.get_yticklabels()[0].set_fontweight(600); a.axvline(3.5, c='white', lw=3.4); a.axhline(len(LE) - .5, c='white', lw=2.4); [s.set_visible(False) for s in a.spines.values()]
for j, t in enumerate(('PT', 'US 16–18', 'Med.', 'US 14–15', 'ordinary', 'shutoffs')): a.annotate(t, (j + .06 * (j > 3), 1), xycoords=('data', 'axes fraction'), xytext=(0, 1.5), textcoords='offset points', ha='center', va='bottom', fontsize=7.4)
for x, t in ((1.5, 'simulated outages'), (4.4, 'measured outages')): a.annotate(t, (x, 1), xycoords=('data', 'axes fraction'), xytext=(0, 11.5), textcoords='offset points', ha='center', va='bottom', fontsize=7.8, fontweight=600)
letter(a, 'a', 'IoU', dx=-74, dy=11)
x1, w1, x2 = 3.93, 1.3, 5.76; w2 = W - .05 - x2; h = .8; T2 = H - .2; y1, y0 = T2 - h, .335
# (b) an older perimeter alone and together with the silences, measured outages
b = fig.add_axes(inch(x1, y1, w1, h)); Z = S['perimeter']['background']; sh = ['0.5', '0.7', '0.85']; v = {k: [Z[k][q][0] for q in sh] for k in ('perimeter', 'convcnp', 'proposed')}
b.plot(range(3), v['perimeter'], c=GREY, ls=(0, (4, 1.2)), marker='P', ms=4.4, mec='white', mew=.45, lw=1.2, zorder=5, label='Perimeter alone'); line(b, range(3), v['convcnp'], 'convcnp'); line(b, range(3), v['proposed'], 'proposed'); gain(b, range(3), v['proposed'], v['convcnp'])
b.set_xlim(-.15, 2.15); b.set_xticks(range(3), ['50', '30', '15']); b.set_ylim(.555, .95); b.set_yticks([.6, .7, .8, .9], ['.6', '.7', '.8', '.9']); b.set_xlabel('Age of the perimeter (%)', labelpad=.5); b.set_ylabel('IoU'); letter(b, 'b', 'Older perimeter', dx=-24)
b.legend(handles=[Line2D([], [], c=NAVY, marker='s', ms=3.4, mec='white', mew=.4, lw=1.2), Line2D([], [], c=GREY, ls=(0, (4, 1.2)), marker='P', ms=4.4, mec='white', mew=.4, lw=1.2)], labels=['+ ConvCNP', 'alone'], fontsize=7.4, loc='lower right', handlelength=1.5, labelspacing=.08, borderpad=0, borderaxespad=0, handletextpad=.3)
# (c) lead over ConvCNP against the number of sensors that the fire has reached
c = fig.add_axes(inch(x2, y1, w2, h)); Z = S['reached']; X = np.arange(5); c.axhline(0, c=INK, lw=.7)
for n, cc, mk, ls in (('true', STEEL, 's', (0, (4, 1.2))), ('scaled', CRIM, 'o', '-')): q = np.array([v['diff'] for v in Z[n]]); c.fill_between(X, q[:, 1], q[:, 2], color=cc, alpha=.16, lw=0); c.plot(X, q[:, 0], c=cc, ls=ls, marker=mk, ms=4 if n == 'scaled' else 3.4, mec='white', mew=.45, lw=1.9 if n == 'scaled' else 1.3, zorder=5)
c.set_xticks(X, ['<7', '7\u20139', '10\u201315', '16\u201330', '>30']); c.tick_params(axis='x', labelsize=7.6); c.set_yticks([0, .04, .08], ['0', '.04', '.08']); c.set_ylim(-.032, .092); c.set_xlim(-.2, 4.2); c.set_xlabel('Sensors reached by the fire', labelpad=.5); c.set_ylabel('IoU gain'); letter(c, 'c', 'Size of the fire', dx=-24)
c.text(2.55, .058, 'main test', fontsize=7.8, color=ink(CRIM), fontweight=600, ha='right', va='center'); c.text(4.15, -.018, 'true size, speed', fontsize=7.8, color=ink(STEEL), fontweight=600, ha='right', va='center')
# (d) gain on every fire under measured losses
d = fig.add_axes(inch(x1, y0, w1, h)); v = np.array(S['fire_diff']['diff']); src = np.array(S['fire_diff']['src']); o = np.argsort(-v); v, src = v[o], src[o]; xx = np.arange(len(v)); CS = dict(pt=RUST, feds=shade(NAVY, .4), medeu=OCHRE, feds_new=shade(NAVY, .4)); d.bar(xx, v, width=1., color=[CRIM if q > 0 else NAVY for q in v], lw=0, alpha=.8); d.axhline(0, c=INK, lw=.7)
d.set_xlim(-3, len(v) + 2); d.set_xlabel(f'{len(v)} test fires, sorted', labelpad=.5); d.set_ylabel('IoU gain'); d.text(.985, .95, f'above 0 for\n{(v > 0).mean() * 100:.0f}% of fires', transform=d.transAxes, ha='right', va='top', fontsize=8, linespacing=1.05); letter(d, 'd', 'Against ConvCNP', dx=-24); d.set_xticks([0, len(v) // 2, len(v)]); d.set_yticks([-.1, 0, .1, .2], ['\u2212.1', '0', '.1', '.2'])
# (e) length of training under both kinds of losses
e = fig.add_axes(inch(x2, y0, w2, h)); B = S['steps']; bs = ['1500', '3000', '6000']; xb = np.arange(3)
for t, y_ in (('real', 0), ('sim', 0)):
    Q = {k: np.array([B[n][t][k]['iou'] for n in bs]) for k in ('proposed', 'convcnp')}; [line(e, xb, Q[k], k) for k in Q]; gain(e, xb, Q['proposed'], Q['convcnp']); e.text(2.14, Q['proposed'][-1] / 2 + Q['convcnp'][-1] / 2 + (.008 if t == 'sim' else 0), dict(real='measured\noutages', sim='simulated\noutages')[t], fontsize=7.8, va='center', ha='left', linespacing=1.)
e.set_xlim(-.12, 3.25); e.set_xticks(xb, bs); e.set_xlabel('Training steps', labelpad=.5, x=.33); e.set_ylabel('IoU'); e.set_yticks([.4, .45, .5], ['.40', '.45', '.50']); letter(e, 'e', 'Length of training', dx=-24)
fig.savefig(sys.argv[1] + '/fig4_accuracy.pdf'); fig.savefig(sys.argv[1] + '/fig4_accuracy.png', dpi=400) if os.environ.get('PNG') else None; print('fig4 %.3f x %.3f in, %.2f' % (W, H, W / H))
