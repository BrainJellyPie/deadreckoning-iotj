"""Summaries of the further tests with measured outages (true size and duration, timing of the Glass fire, no outages), by data set and by number of sensors reached, and of the maps from given causes; added to results/summary5.json"""
import glob, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from repeats import distinct
S = json.load(open('results/summary5.json')); read = lambda p: distinct(pd.concat([pd.read_csv(f) for q in p for f in sorted(glob.glob(q))], ignore_index=True)); fires = lambda d, v: d.groupby(['src', 'fire'])[v].mean()
def boot(x, n=4000, seed=0): g = np.random.default_rng(seed); x = np.asarray(x); m = x[g.integers(0, len(x), (n, len(x)))].mean(1); return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
def pair(d): o = {k: {v: boot(fires(d[d.method == k], v)) for v in ('iou', 'mae')} for k in d.method.unique()}; o['diff'] = {v: boot(fires(d[d.method == 'proposed'], v) - fires(d[d.method == 'convcnp'], v)) for v in ('iou', 'mae')}; o['p'] = {v: float(wilcoxon(fires(d[d.method == 'proposed'], v) - fires(d[d.method == 'convcnp'], v)).pvalue) for v in ('iou', 'mae')}; o['n'] = int(d[['src', 'fire']].drop_duplicates().shape[0]); o['cases'] = int(((d.method == 'proposed') & (d.seed == 0)).sum()); o['wins'] = float((fires(d[d.method == 'proposed'], 'iou') > fires(d[d.method == 'convcnp'], 'iou')).mean()); return o
b = read(['results/background/background__nets3-proposed_s*', 'results/background/background__nets3-convcnp_s*']); b = b[b.selected]; z = read(['results/natural/zoom__nets3-*']); one = read(['results/natural/natural__nets3-*']); l = read(['results/natural/link__nets3-*'])
S['true scale'] = dict(second=pair(z), first=pair(one[one.method.isin(['proposed', 'convcnp'])]), other={k: {v: float(fires(q, v).mean()) for v in ('iou', 'mae')} for k, q in one.groupby('method')}, silent=float(z[z.seed == 0].silent.mean()), byfire=float(z[z.seed == 0].byfire.mean()), hours=float(z[z.seed == 0].duration.median()))
S['link'] = dict(all=pair(l[l.method.isin(['proposed', 'convcnp'])]), other={k: float(fires(q, 'iou').mean()) for k, q in l.groupby('method')}, tag={t: {k: float(fires(q, 'iou').mean()) for k, q in x.groupby('method')} for t, x in l.groupby('tag')})
E = [2, 6, 9, 15, 30, 1000]; S['reached'] = {}
for n, d in (('scaled', b), ('true', z)):
    d = d.copy(); d['bin'] = pd.cut(d.inside, E, labels=False); k = ['src', 'fire', 'tag', 'rep', 't'] ; w = d.groupby(k + ['bin', 'method'])[['iou', 'mae']].mean().unstack('method').reset_index(); S['reached'][n] = []
    for i in range(len(E) - 1): q = w[w.bin == i]; x = (q.iou.proposed - q.iou.convcnp); f = x.groupby([q.src, q.fire]).mean(); S['reached'][n].append(dict(n=int(len(q)), diff=boot(f), iou=[float(q.iou.proposed.mean()), float(q.iou.convcnp.mean())], mae=[float(q.mae.proposed.mean()), float(q.mae.convcnp.mean())]))
S['real_src'] = {s: pair(b[b.src == s]) for s in ('pt', 'feds', 'feds_new', 'medeu')}; g = pd.read_csv('results/extra/glass.csv'); c = pd.concat([pd.read_csv(f) for f in glob.glob('results/glassonly/*.gz')]); S['glass_plain'] = {k: {str(int(t)): float(v) for t, v in q.groupby('t').iou.mean().items()} for k, q in c.groupby('method')}; S['glass_extra'] = json.load(open('results/extra/glass_extra.json')); S['glass_area'] = {k: {str(int(t)): [float(v.area.mean()), float(v.true_area.mean())] for t, v in q.groupby('t')} for k, q in g[g.method.isin(['proposed', 'convcnp'])].groupby('method')}
json.dump(S, open('results/summary5.json', 'w'))
if __name__ == '__main__':
    print({k: S['true scale'][k] for k in ('second', 'first')}); print(S['link']); [print(n, i, v) for n in S['reached'] for i, v in enumerate(S['reached'][n])]; print({k: (v['proposed']['iou'][0], v['convcnp']['iou'][0], v['diff']['iou'], v['wins']) for k, v in S['real_src'].items()}); print(S['glass_area'])
S = json.load(open('results/summary5.json')); d = distinct(pd.read_csv('results/corrupted/trained_with_errors.csv.gz')); d['given'] = d.given.astype(str); S['given'] = {k: {**{v: boot(fires(q, v)) for v in ('iou', 'mae')}, 'wrong': float(1 - q.correct.mean())} for k, q in d.groupby('given')}
S['given test'] = {k: dict(diff=boot(fires(d[d.given == 'Dead Reckoning'], 'iou') - fires(d[d.given == k], 'iou')), p=float(wilcoxon(fires(d[d.given == 'Dead Reckoning'], 'iou') - fires(d[d.given == k], 'iou')).pvalue)) for k in ('ConvCNP with cause output', 'learned causes')}
A = []
for t in ('main', 'new'):
    T = np.load(f'results/extra/attr_{t}__truth.npz'); e = pd.read_csv(f'results/extra/attr_{t}__cases.csv')
    from repeats import REPEATED
    ok = np.array([(a, b) not in REPEATED for a, b in zip(e.src, e.fire)])[T['case']]; q = ok & (T['true'] != 1); A.append([(np.load(f'results/extra/attr_{t}__{k}.npz')['cause'].argmax(1)[q] == T['true'][q]) for k in ('nets3-proposed_s0', 'nets3-proposed_s1', 'nets3-proposed_s2')])
S['accuracy without gateways'] = float(np.mean([np.concatenate([a[i] for a in A]).mean() for i in range(3)])); json.dump(S, open('results/summary5.json', 'w')); print({k: (v['iou'], round(v['wrong'], 3), v['mae'][0]) for k, v in S['given'].items()}); print(S['given test'], S['accuracy without gateways'])
S = json.load(open('results/summary5.json')); d = distinct(pd.read_csv('results/natural/no_outages.csv.gz')); S['no outages'] = pair(d); S['real_reliability'] = dict(ece=S['attr']['real']['ece'], bins=S['attr']['real']['reliability'])
A = {k: [] for k in ('smoothing', 'nets3-proposed_s0')}
for t in ('main', 'new'):
    T = np.load(f'results/extra/attr_{t}__truth.npz')['true']
    for k in A: c = np.load(f'results/extra/attr_{t}__{k}.npz')['cause'].argmax(1); A[k].append(((c[T == 1] == 1), (c[T != 1] == T[T != 1])))
S['smoothing causes'] = {k: [float(np.concatenate([a[i] for a in v]).mean()) for i in (0, 1)] for k, v in A.items()}; json.dump(S, open('results/summary5.json', 'w')); print(S['no outages']); print(S['real_reliability']); print(S['smoothing causes'])
