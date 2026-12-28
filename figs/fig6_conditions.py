"""Contribution of the components and conditions of deployment. usage: fig6_conditions.py out"""
import sys, json, os; from figstyle import *
setup(8.5, 8, 9.5); S = json.load(open('results/summary5.json')); NAMES = dict(proposed='Dead Reckoning', convcnp='ConvCNP', anp='ANP', gridtnp='Grid TNP'); COL = dict(proposed=CRIM, convcnp=NAVY, anp=STEEL, gridtnp=SAGE); MK = dict(proposed='o', convcnp='s', anp='^', gridtnp='D'); DS = dict(proposed='-', convcnp='-', anp=(0, (4, 1.2)), gridtnp=(0, (1.6, 1)))
def line(ax, x, y, k, **a): ax.plot(x, y, c=COL[k], ls=DS[k], marker=MK[k], ms=4 if k == 'proposed' else 3.2, mec='white', mew=.45, lw=1.9 if k == 'proposed' else 1.15, zorder=6 if k == 'proposed' else 4, label=NAMES[k], **a)
def gain(ax, x, a, b): ax.fill_between(x, a, b, color=CRIM, alpha=.11, lw=0, zorder=2)
dec = lambda v, n=2: f'{v:.{n}f}'.replace('0.', '.', 1)
H = 2.36; fig = plt.figure(figsize=(W, H)); inch = lambda x, y, w, h: [x / W, y / H, w / W, h / H]; L4 = list(NAMES)
F = [('r', 'Report interval', .004), ('checked', 'Wrong gateway', None), ('packets', 'Lost packets', 0.), ('out', 'Power cuts', .3), ('fail', 'Device faults', .12), ('pre', 'Early cuts', 0.), ('feeder', 'Joint cuts', 0.), ('ignition', 'Ignition error', 0.)]; C = S['conditions']
xA = 1.14; wa, ga = .78, .07; x0 = xA + 2 * wa + ga + .47; cw, gw = .845, .265; cw = (W - .05 - x0 - 3 * gw) / 4; h = .72; y1, y0 = H - .2 - .19 - h, .17
for i, (f, t, nom) in enumerate(F):
    ax = fig.add_axes(inch(x0 + (i % 4) * (cw + gw), y1 if i < 4 else y0, cw, h)); D = {float(l): v for l, v in C[f].items()}
    if nom is not None: D[nom] = C['nominal']['0.0']
    lv = sorted(D); ks = L4; num = f in ('ignition',); X = np.array(lv) * 100 if num else np.arange(len(lv)); val = lambda k, q: D[q][k]['iou']
    for k in ks: line(ax, X, [val(k, q) for q in lv], k)
    if f == 'checked': U = [C['nominal']['0.0']['proposed']['iou']] + [C['listed'][str(q)]['proposed']['iou'] for q in lv[1:]]; ax.plot(X, U, c=CRIM, lw=1.1, ls=(0, (1.2, 1.2)), zorder=5)
    ax.set_xticks(X, [('' if num and abs(q) == .1 else f'{q * 100:g}').replace('-', '\u2212') for q in lv]); pad = (X[1] - X[0]) * .25; ax.set_xlim(X[0] - pad, X[-1] + pad); gain(ax, X, [val('proposed', q) for q in lv], [max(val(k, q) for k in ks[1:]) for q in lv]); v_ = [val(k, q) for k in ks for q in lv] + (U if f == 'checked' else []); rg = max(max(v_) - min(v_), .06); md = (max(v_) + min(v_)) / 2; lo, hi = md - rg * .6, md + rg * .6
    st = .02 if hi - lo < .1 else .05; tk = [q for q in np.arange(.1, .7, st).round(3) if lo <= q <= hi]; tk = tk[::2] if len(tk) > 4 else tk; ax.set_ylim(lo, hi); ax.set_yticks(tk, [dec(q) for q in tk]); ax.yaxis.grid(True, lw=.4, c='#DDE1E6', zorder=0); ax.set_axisbelow(True); letter(ax, 'cdefghij'[i], t, dx=-2, dy=3, size=8.7, gap=2.5)
    if i % 4 == 0: ax.set_ylabel('IoU')
h_, l_ = fig.axes[0].get_legend_handles_labels(); fig.legend(h_, l_, loc='upper right', bbox_to_anchor=((W - .02) / W, 1.0), ncols=len(L4), fontsize=8.2, handlelength=2.4, columnspacing=1.9, borderpad=0, borderaxespad=.2, handletextpad=.5)
A = [('proposed', 'Dead Reckoning'), ('no_supervision', 'No cause labels'), ('no_calibration', 'Fixed failure rates'), ('one_pass', 'One iteration'), ('no_tree', 'Learned causes'), ('smoothing', 'Trees + smoothing'), ('no_gateway', 'No gateway groups'), ('convcnp', 'ConvCNP')]; A = [q for q in A if q[0] in S['sim'] and q[0] in S['real']]; Y = len(A) - 1 - np.arange(len(A)); hA = H - .37 - y0
for r, (g, t, l) in enumerate((('sim', 'Simulated', 'a'), ('real', 'Measured', 'b'))):
    ax = fig.add_axes(inch(xA + r * (wa + ga), y0, wa, hA)); m = np.array([S[g][k]['iou'][0] for k, _ in A]); lo, hi = m.min() - np.ptp(m) * .12, m.max() + np.ptp(m) * .62; ax.axvline(m[0], c=CRIM, lw=1., ls=(0, (3, 1.6)), zorder=1)
    for y, (k, n), q in zip(Y, A, m):
        c = CRIM if k == 'proposed' else NAVY if k == 'convcnp' else STEEL
        if k != 'proposed': ax.plot([m[0], q], [y, y], c=shade(c, .5), lw=3.2, solid_capstyle='butt', zorder=2)
        ax.scatter([q], [y], s=17, c=c, ec='white', lw=.4, zorder=5); ax.text(hi, y - .03, dec(q, 3), va='center', ha='right', fontsize=8, zorder=7)
    ax.set_ylim(-.6, len(A) - .4); ax.set_xlim(lo, hi); tk = [q for q in (.25, .3, .35, .4, .45, .5) if lo + .02 < q < m[0] + .01][::2]; ax.set_xticks(tk, [dec(q) for q in tk]); ax.tick_params(axis='y', length=0)
    if r == 0: ax.set_yticks(Y, [n for _, n in A]); ax.get_yticklabels()[0].set_color(CRIM); ax.get_yticklabels()[0].set_fontweight(600)
    else: ax.set_yticks([])
    letter(ax, l, t, dx=-2 if r else -40, size=8.8, gap=2.5)
fig.text(.02 / W, 1 - .085 / H, 'IoU after one change, with two kinds of outages', fontsize=8.6, fontweight=600, va='center', ha='left')
fig.savefig(sys.argv[1] + '/fig6_conditions.pdf'); fig.savefig(sys.argv[1] + '/fig6_conditions.png', dpi=400) if os.environ.get('PNG') else None; print('fig6 %.3f x %.3f in, %.2f' % (W, H, W / H))
