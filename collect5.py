"""Summary of the per-case results: accuracy, tests, length of training, attribution, unknown gateways, estimated failure rates. Unit of analysis: the fire.
usage: collect5.py  ->  results/summary5.json, results/cause5.json"""
import glob, json, os, re, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
from repeats import distinct, REPEATED
C = os.environ['DR_CACHE']; S = {}; FN = {'pt': 'pt', 'feds': 'feds', 'medeu': 'medeu', 'feds_new': 'feds_new'}
F = {s: pd.read_csv(f'{C}/fires/{s}.csv') for s in FN}; side = lambda d: np.array([F[s].side[int(f)] for s, f in zip(d.src, d.fire)]); hours = lambda d: np.array([F[s].hours[int(f)] for s, f in zip(d.src, d.fire)])
def read(p): return distinct(pd.concat([pd.read_csv(f) for f in sorted(glob.glob(p))], ignore_index=True))
def fires(d, v): return d.groupby(['src', 'fire'])[v].mean()
def boot(x, n=4000, seed=0): g = np.random.default_rng(seed); x = np.asarray(x); m = x[g.integers(0, len(x), (n, len(x)))].mean(1); return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
KEEP = ['proposed', 'convcnp', 'gridtnp', 'anp', 'gnn', 'convcnp_cause', 'kNN + gateway filter', 'GP classifier + gateway filter', 'SVM', 'Outage clusters', 'smoothing', 'average map']; ABL = ['no_tree', 'no_gateway', 'no_calibration', 'one_pass', 'no_supervision']
m = pd.concat([read('results/v5/main__*.csv.gz'), read('results/v5/new__*.csv.gz')], ignore_index=True); m['km'] = m.asd * side(m) * m.c / 64; m['h'] = m.mae * m.t * hours(m)
b = pd.concat([read('results/background/background__nets3-*.csv.gz'), read('results/background/background__nets3c-*.csv.gz')], ignore_index=True); b = pd.concat([b[b.selected], read('results/v5/background__*.csv.gz')], ignore_index=True)
S['n'] = dict(fires_sim=int(m[m.method == 'proposed'].drop_duplicates(['src', 'fire']).shape[0]), fires_real=int(b[b.method == 'proposed'].drop_duplicates(['src', 'fire']).shape[0]), cases_sim=int(len(m[(m.method == 'proposed') & (m.seed == 0)])), cases_real=int(len(b[(b.method == 'proposed') & (b.seed == 0)])), by_src=m[m.method == 'proposed'].drop_duplicates(['src', 'fire']).src.value_counts().to_dict())
def table(d, vs, ms): return {k: {v: boot(fires(d[d.method == k], v)) for v in vs} for k in ms if k in set(d.method)}
S['sim'] = table(m, ['iou', 'mae', 'km', 'h', 'asd'], KEEP + ABL); S['real'] = table(b, ['iou', 'mae'], KEEP + ABL); S['seeds'] = {k: int(m[m.method == k].seed.nunique()) for k in S['sim']}
S['sim_src'] = {k: {s: {v: float(fires(m[(m.method == k) & (m.src == s)], v).mean()) for v in ('iou', 'mae', 'km', 'h')} for s in FN} for k in S['sim']}; S['real_tag'] = {k: {t: {v: float(fires(b[(b.method == k) & (b.tag == t)], v).mean()) for v in ('iou', 'mae')} for t in ('ordinary', 'shutoff')} for k in S['real']}
S['sim_N'] = {k: {str(n): {v: float(fires(m[(m.method == k) & (m.N == n)], v).mean()) for v in ('iou', 'mae')} for n in (60, 120, 240)} for k in S['sim']}; S['sim_hours_median'] = {s: {k: float(fires(m[(m.method == k) & (m.src == s)], 'h').median()) for k in ('proposed', 'convcnp')} for s in FN}; S['sim_km_median'] = {s: {k: float(fires(m[(m.method == k) & (m.src == s)], 'km').median()) for k in ('proposed', 'convcnp')} for s in FN}
def pair(d, a, k, v): x = fires(d[d.method == a], v); y = fires(d[d.method == k], v); z = (x - y).dropna(); g = z if v == 'iou' else -z; return dict(diff=boot(z), p=float(wilcoxon(z).pvalue), wins=float((g > 0).mean()), n=int(len(z)), rel=float(z.mean() / y.mean()))
S['test_sim'] = {k: {v: pair(m, 'proposed', k, v) for v in ('iou', 'mae')} for k in S['sim'] if k != 'proposed'}; S['test_real'] = {k: {v: pair(b, 'proposed', k, v) for v in ('iou', 'mae')} for k in S['real'] if k != 'proposed'}
S['test_new'] = {k: {v: pair(m[m.src == 'feds_new'], 'proposed', k, v) for v in ('iou', 'mae')} for k in ('convcnp',)}; z = (fires(b[b.method == 'proposed'], 'iou') - fires(b[b.method == 'convcnp'], 'iou')).reset_index(); S['fire_diff'] = dict(src=z.src.tolist(), diff=z.iou.tolist()); z = (fires(m[m.method == 'proposed'], 'iou') - fires(m[m.method == 'convcnp'], 'iou')).reset_index(); S['fire_diff_sim'] = dict(src=z.src.tolist(), diff=z.iou.tolist())
S['steps'] = {}
for n, f in ((1500, 'nets3'), (3000, 'nets3_long'), (6000, 'nets3_6k')):
    r = distinct(pd.concat([pd.read_csv(f'results/background/background__{f}-{k}_s0.csv.gz') for k in ('proposed', 'convcnp')])); r = r[r.selected]; g = dict(real=r)
    if n == 1500: g['sim'] = m[(m.seed == 0) & m.method.isin(['proposed', 'convcnp'])]
    else: o = {3000: 'results/v5_3k', 6000: 'results/v5_6k'}[n]; g['sim'] = read(o + '/*_s0.csv.gz') if glob.glob(o + '/*') else None
    S['steps'][str(n)] = {k: {**{q: {v: float(fires(d[d.method == q], v).mean()) for v in ('iou', 'mae')} for q in ('proposed', 'convcnp')}, 'test': {v: pair(d, 'proposed', 'convcnp', v) for v in ('iou', 'mae')}} for k, d in g.items() if d is not None}
a, c = (distinct(pd.read_csv(f'results/background/background__{f}_s0.csv.gz')) for f in ('nets3-proposed', 'nets3_6k-convcnp')); x = fires(b[b.method == 'proposed'], 'iou') - fires(c, 'iou'); S['short_vs_long_real'] = dict(diff=boot(x), p=float(wilcoxon(x).pvalue), wins=float((x > 0).mean()), mae=float((fires(b[b.method == 'proposed'], 'mae') - fires(c, 'mae')).mean()))
# attribution: pooled over silent sensors, intervals from resampling fires
S['attr'] = {}; S['burnt'] = {}; S['gate'] = {}
for w, tests in (('sim', ('main', 'new')), ('real', ('background',))):
    T = {t: (np.load(f'results/extra/attr_{t}__truth.npz'), pd.read_csv(f'results/extra/attr_{t}__cases.csv')) for t in tests}; tag, true, rule, burnt, sub = [], [], [], [], []
    for t in tests: d, e = T[t]; q = np.array([f'{s}|{f}' for s, f in zip(e.src, e.fire)]); ok = np.array([(s, f) not in REPEATED for s, f in zip(e.src, e.fire)]); tag.append(q[d['case']]); true.append(d['true']); rule.append(d['rule']); burnt.append(d['burnt']); sub.append(np.where(ok, e.tag.fillna('').values, 'drop')[d['case']])
    tag, true, rule, burnt, sub = map(np.concatenate, (tag, true, rule, burnt, sub)); keep = sub != 'drop'; u, fi = np.unique(tag[keep], return_inverse=True); true, rule, burnt, sub = true[keep], rule[keep], burnt[keep], sub[keep]; Z = {}
    for f in sorted(glob.glob(f'results/extra/attr_{tests[0]}__*.npz')):
        n = re.sub(r'.*__|\.npz', '', f)
        if n == 'truth' or not all(os.path.exists(f'results/extra/attr_{t}__{n}.npz') for t in tests): continue
        D = [np.load(f'results/extra/attr_{t}__{n}.npz') for t in tests]; base, sd = re.match(r'(.*?)(?:_s(\d))?$', n).groups()
        for k in ('cause', 'map', 'tree'):
            if k in D[0]: q = np.concatenate([d[k] for d in D])[keep]; Z.setdefault(base if k == 'cause' else f'{base}+{k}', []).append(q)
        if 'burnt' in D[0]: S['burnt'].setdefault(w, {}).setdefault(base, []).append(float(AP(burnt, np.concatenate([d['burnt'] for d in D])[keep])))
        if 'gate' in D[0]: g_ = np.concatenate([d['gfire'] for d in D]); p_ = np.concatenate([d['gate'] for d in D]); S['gate'].setdefault(w, {}).setdefault(base, []).append([float(AUC(g_, p_[:, 0])), float(AP(g_, p_[:, 0])), float(g_.mean())]) if g_.any() else None
    Z['rule'] = [rule]; one = lambda q: q if q.ndim == 1 else q[:, 0]; order = np.argsort(fi, kind='stable'); cut = np.searchsorted(fi[order], np.arange(len(u) + 1)); ix = [order[cut[i]:cut[i + 1]] for i in range(len(u))]; g = np.random.default_rng(0); R = [np.concatenate([ix[i] for i in g.integers(0, len(u), len(u))]) for _ in range(200)]; S['attr'][w] = dict(share=[float((true == c).mean()) for c in range(3)], n=int(len(true)))
    for k, q in Z.items():
        r = [float(AP(true == 0, one(v))) for v in q]; o = dict(ap=float(np.mean(r)), each=r, auroc=float(np.mean([AUC(true == 0, one(v)) for v in q])))
        if w == 'real': o.update({t: float(np.mean([AP(true[sub == t] == 0, one(v)[sub == t]) for v in q])) for t in ('ordinary', 'shutoff')}); o['shutoff0'] = float(AP(true[sub == 'shutoff'] == 0, one(q[0])[sub == 'shutoff']))
        if q[0].ndim == 2 and w == 'sim': o['acc'] = float(np.mean([(v.argmax(1) == true).mean() for v in q])); o['confusion'] = np.mean([[[(v.argmax(1)[true == a] == b_).mean() for b_ in range(3)] for a in range(3)] for v in q], 0).tolist()
        B = np.array([AP(true[i] == 0, one(q[0])[i]) for i in R[:100]]); o['ci'] = [float(v) for v in np.percentile(B - B.mean() + o['ap'], [2.5, 97.5])]; o['boot0'] = B.tolist(); S['attr'][w][k] = o
        if k == 'nets3-proposed': E = np.linspace(0, 1, 11); S['attr'][w]['reliability'] = [[[float(q[0][z_, c].mean()), float((true == c)[z_].mean()), int(z_.sum())] for lo, hi in zip(E[:-1], E[1:]) for z_ in [(q[0][:, c] >= lo) & (q[0][:, c] < hi + 1e-9 * (hi == 1))] if z_.sum() > 50] for c in range(3)] if w == 'sim' else [[[float(q[0][z_, 0].mean()), float((true == 0)[z_].mean()), int(z_.sum())] for lo, hi in zip(E[:-1], E[1:]) for z_ in [(q[0][:, 0] >= lo) & (q[0][:, 0] < hi + 1e-9 * (hi == 1))] if z_.sum() > 50]]; S['attr'][w]['ece'] = float(np.mean([sum(abs(a_ - b_) * n_ for a_, b_, n_ in r_) / sum(n_ for *_, n_ in r_) for r_ in S['attr'][w]['reliability']]))
    from sklearn.metrics import precision_recall_curve as PR
    S['attr'][w]['pr'] = {k: [np.interp(np.linspace(0, 1, 101), a_[::-1], p_[::-1]).tolist() for p_, a_, _ in [PR(true == 0, one(Z[k][0]))]][0] for k in Z if not k.startswith(('nets3-anp', 'nets3-gridtnp'))}
    if w == 'real': z_ = sub == 'shutoff'; S['attr'][w]['pr_shutoff'] = {k: [np.interp(np.linspace(0, 1, 101), a_[::-1], p_[::-1]).tolist() for p_, a_, _ in [PR(true[z_] == 0, one(Z[k][0])[z_])]][0] for k in Z}
d = read('results/v5/assoc__*.csv.gz'); S['assoc'] = {k: {n: {v: boot(fires(x, v)) for v in ('iou', 'mae')} for n, x in [('known', q[q.grouping == 'known']), ('location', q[q.grouping == 'location']), ('recovered', q[q.selected])]} for k in d.method.unique() for q in [d[d.method == k]]}
import pickle      # failure rates estimated by Dead Reckoning against their true values
St = pickle.load(open(C + '/tests_stress.pkl', 'rb')); ms = pd.DataFrame([l[3] for l in St]); d = np.load(f'{C}/pred5/stress__proposed_s0.npz')['th']; R = {}
for fac, col, conv in (('fail', 0, lambda v, t: 1 - np.exp(-v / t)), ('out', 1, lambda v, t: 1 - np.exp(-v / t)), ('shield', 2, lambda v, t: v), ('q', 3, lambda v, t: v)): z = (ms.factor == fac).values & np.array([(a_, b_) not in REPEATED for a_, b_ in zip(ms.src, ms.fire)]); v = conv(d[z, col], ms.t[z].values); R[fac] = {str(l): np.percentile(v[ms.level[z].values == l], [10, 25, 50, 75, 90]).tolist() for l in sorted(ms.level[z].unique())}
json.dump(dict(rates=R), open('results/cause5.json', 'w'))
json.dump(S, open('results/summary5.json', 'w')); print('written', list(S))
