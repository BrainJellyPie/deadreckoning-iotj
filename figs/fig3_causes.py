"""Attribution of silences. usage: fig3_causes.py out"""
import sys, json, os; from figstyle import *; from matplotlib.lines import Line2D
setup(8.5, 8, 9.5); S = json.load(open('results/summary5.json')); J = json.load(open('results/cause5.json')); LAB = ['fire', 'gateway', 'device fault']; CL = [CRIM, STEEL, OCHRE]; A = S['attr']
H = 2.58; fig = plt.figure(figsize=(W, H)); inch = lambda x, y, w, h: [x / W, y / H, w / W, h / H]; top = H - .2; dec = lambda v, n=2: f'{v:.{n}f}'[1:]
SHOW = [('nets3-proposed', 'Dead Reckoning', CRIM, 'o'), ('nets3-no_tree', 'Learned causes', OCHRE, '^'), ('nets3c-convcnp_cause', 'ConvCNP with cause output', NAVY, 's'), ('nets3-convcnp+map', 'ConvCNP map', STEEL, 'D'), ('rule', 'Heuristic rule', GREY, 'v')]; SHOW = [s for s in SHOW if s[0] in A['sim'] and s[0] in A['real']]
# (a) average precision under three kinds of losses
a = fig.add_axes(inch(1.5, .335, 1.42, top - .335 - .02)); COLS = [('simulated outages', A['sim'], 'ap', 0), ('ordinary operation', A['real'], 'ordinary', 1), ('power shutoffs', A['real'], 'shutoff', 1)]; n = len(SHOW); gap = 1.6
for g, (t, D, k, _) in enumerate(COLS):
    y0 = -(g * (n + gap)); a.axhspan(y0 - n + .45, y0 + .55, color=PARCH, zorder=0, lw=0); a.text(-.012, y0 + 1.08, t, fontsize=8.2, fontweight=600, ha='right', va='center', transform=a.get_yaxis_transform())
    for i, (m, nm, c, mk) in enumerate(SHOW): v = D[m][k]; y = y0 - i; a.plot([.4, v], [y, y], c=shade(c, .55), lw=2.2 if i == 0 else 1.4, solid_capstyle='butt', zorder=2); a.scatter([v], [y], s=30 if i == 0 else 20, c=c, marker=mk, ec='white', lw=.5, zorder=4); a.text(v + .022, y - .03, dec(v, 3), fontsize=8, va='center', ha='left', zorder=5); a.text(-.012, y, nm, fontsize=8, ha='right', va='center', transform=a.get_yaxis_transform(), color=ink(c) if i == 0 else INK, fontweight=600 if i == 0 else 'normal')
a.set_xlim(.4, 1.1); a.set_ylim(-(2 * (n + gap)) - n + .4, 1.5); a.set_yticks([]); a.set_xticks([.4, .6, .8, 1.], ['.4', '.6', '.8', '1']); a.set_xlabel('Average precision', labelpad=0); a.spines['left'].set_visible(False); a.xaxis.grid(True, lw=.4, c='#DDE1E6', zorder=0); a.set_axisbelow(True); letter(a, 'a', 'Silences due to fire', dx=-108)
xs = [3.4, 4.83, 6.2]; w = [1.0, 1.02, .88]; h = .755; y1, y0 = top - h, .335; r = np.linspace(0, 1, 101)
# (b) precision against recall during shutoffs
b = fig.add_axes(inch(xs[0], y1, w[0], h)); DS = ['-', (0, (4, 1.2)), (0, (5, 1, 1.4, 1)), (0, (1.6, 1)), (0, (1, 1))]
for i, (m, nm, c, mk) in list(enumerate(SHOW))[::-1]: b.plot(r, A['real']['pr_shutoff'][m], c=c, lw=1.9 if i == 0 else 1.1, ls=DS[i], zorder=9 - i)
b.set_xlim(0, 1.01); b.set_ylim(0, 1.03); b.set_xticks([0, .5, 1], ['0', '.5', '1']); b.set_yticks([0, .5, 1], ['0', '.5', '1']); b.set_xlabel('Recall', labelpad=0); b.set_ylabel('Precision'); letter(b, 'b', 'Power shutoffs', dx=-22)
b.text(.05, .1, 'line colors as in (a)', fontsize=7.8, transform=b.transAxes, va='center')
# (c) confusion
c = fig.add_axes(inch(xs[1] + .1, y1, w[1] - .1, h)); C = np.array(A['sim']['nets3-proposed']['confusion']); c.imshow(C, cmap=LIGHT, vmin=0, vmax=1, aspect='auto')
for i in range(3):
    for j in range(3): c.text(j, i, f'{C[i, j] * 100:.0f}', ha='center', va='center', fontsize=8.5)
c.set_xticks(range(3), ['fire', 'gatew.', 'fault'], fontsize=7.8); c.set_yticks(range(3), ['fire', 'gatew.', 'fault']); c.tick_params(length=0); [s.set_visible(False) for s in c.spines.values()]; c.set_xlabel('Inferred cause', labelpad=0); c.set_ylabel('True cause', labelpad=1); letter(c, 'c', 'Confusion (%)', dx=-40)
# (d) reliability of the cause posterior
d = fig.add_axes(inch(xs[2], y1, w[2], h)); d.plot([0, 1], [0, 1], c=INK, lw=.7, ls=(0, (3, 2)))
for k in range(3): z = np.array(A['sim']['reliability'][k]); d.plot(z[:, 0], z[:, 1], '-' + SHAPE[k], c=CL[k], ms=(3.8, 3.4, 3.2)[k], mec='white', mew=.4, lw=1.3)
d.set_xticks([0, .5, 1], ['0', '.5', '1']); d.set_yticks([0, .5, 1], ['0', '.5', '1']); d.set_xlabel('Posterior', labelpad=0); d.set_ylabel('True share'); d.set_xlim(-.02, 1.02); d.set_ylim(-.02, 1.02); letter(d, 'd', 'Calibration', dx=-22)
for i, (nm, cc) in enumerate(zip(('fire', 'gateway', 'fault'), CL)): d.text(.985, .4 - .155 * i, nm, transform=d.transAxes, fontsize=8, color=ink(cc), fontweight=600, va='center', ha='right')
# (e) failure rates of the incident
e = fig.add_axes(inch(xs[0], y0, w[0] + .12, h)); FN = [('out', STEEL, 's'), ('fail', OCHRE, 'D'), ('q', NAVY, '^')]; e.plot([0, 100], [0, 100], c=INK, lw=.7, ls=(0, (3, 2)))
for f, cc, m in FN: v = J['rates'][f]; x = np.array(sorted(map(float, v))); q = np.array([v[str(k)] for k in x]) * 100; e.fill_between(x * 100, q[:, 1], q[:, 3], color=cc, alpha=.18, lw=0); e.plot(x * 100, q[:, 2], ls='-', marker=m, c=cc, ms=4, mec='white', mew=.5, lw=1.3, zorder=5)
e.set_xlim(-3, 104); e.set_ylim(-3, 104); e.set_xticks([0, 50, 100]); e.set_yticks([0, 50, 100]); e.set_xlabel('True value (%)', labelpad=0); e.set_ylabel('Estimate (%)'); letter(e, 'e', 'Failure rates', dx=-22)
for x_, y_, nm, cc, ha in ((57, 90, 'dependence', NAVY, 'right'), (101, 35, 'power cuts', STEEL, 'right'), (101, 18, 'device faults', OCHRE, 'right')): e.text(x_, y_, nm, fontsize=7.8, color=ink(cc), fontweight=600, va='center', ha=ha)
# (f) maps of one model from true causes with a share of errors, and from the causes that three methods infer
f = fig.add_axes(inch(xs[1] + .1, y0, W - .05 - xs[1] - .1, h)); Z = S['given']; x = np.array(sorted(float(k) for k in Z if k[0] == '0')); v = np.array([Z[f'{k:g}' if k else '0.0']['iou'] for k in x]); f.fill_between(x * 100, v[:, 1], v[:, 2], color=STEEL, alpha=.18, lw=0); f.plot(x * 100, v[:, 0], '-', c=INK, lw=1.3, zorder=4); f.scatter(x * 100, v[:, 0], s=9, c=INK, lw=0, zorder=5); f.text(40.6, .474, 'true causes with errors', fontsize=7.8, color=INK, fontweight=600, ha='right', va='center')
for k, nm, c, mk, dy in (('Dead Reckoning', 'Dead Reckoning', CRIM, 'o', .0045), ('ConvCNP with cause output', 'ConvCNP with cause output', NAVY, 's', -.0015), ('learned causes', 'learned causes', OCHRE, '^', -.0035)): q = Z[k]; f.scatter([q['wrong'] * 100], [q['iou'][0]], s=34 if mk == 'o' else 24, c=c, marker=mk, ec='white', lw=.5, zorder=7); f.text(q['wrong'] * 100 + 1.1, q['iou'][0] + dy, nm, fontsize=7.8, color=ink(c), fontweight=600, ha='left', va='center')
f.set_xlim(-1, 41); f.set_xticks([0, 10, 20, 30, 40]); f.set_ylim(.35, .484); f.set_yticks([.36, .4, .44], ['.36', '.40', '.44']); f.set_xlabel('Wrong causes given to the model (%)', labelpad=0); f.set_ylabel('IoU'); f.yaxis.grid(True, lw=.4, c='#DDE1E6', zorder=0); f.set_axisbelow(True); letter(f, 'f', 'Maps from given causes', dx=-26)
fig.savefig(sys.argv[1] + '/fig3_causes.pdf'); fig.savefig(sys.argv[1] + '/fig3_causes.png', dpi=400) if os.environ.get('PNG') else None; print('fig3 %.3f x %.3f in, %.2f' % (W, H, W / H))
