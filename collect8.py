"""Remaining summaries of the supplementary material. usage: collect8.py  ->  results/extra/{states_test,reached_fires,delay,attribution_days}.json"""
import glob, json, os, pickle, zlib, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score as AP
from repeats import distinct, REPEATED
from real_background import starts, QUIET, SHUT, C
read = lambda *p: distinct(pd.concat([pd.read_csv(f) for q in p for f in sorted(glob.glob(q))], ignore_index=True)); fires = lambda d, v: d.groupby(['src', 'fire'])[v].mean()
def boot(x, n=4000, seed=0): g = np.random.default_rng(seed); x = np.asarray(x); m = x[g.integers(0, len(x), (n, len(x)))].mean(1); return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
B = 'results/background/background__'; main = read(B + 'nets3-*.csv.gz'); main = main[main.selected]; dr, cnp = main[main.method == 'proposed'], main[main.method == 'convcnp']; sim = read('results/v5/main__*.csv.gz', 'results/v5/new__*.csv.gz')
# ConvCNP without packet times
st = read(B + 'nets3d-*.csv.gz'); o = {}
for k, d, r in (('states real', st[st.selected], dr), ('convcnp real', cnp, dr), ('states sim', sim[sim.method == 'convcnp_states'], sim[sim.method == 'proposed'])): z = fires(d, 'iou') - fires(r, 'iou'); o[k] = dict(iou=float(fires(d, 'iou').mean()), mae=float(fires(d, 'mae').mean()), diff=float(z.mean()), p=float(wilcoxon(z).pvalue), n=int(len(z)))
json.dump(o, open('results/extra/states_test.json', 'w'))
# accuracy by the number of sensors that the fire has reached, means over fires
o = {}
for n, d in (('scaled', main[main.method.isin(['proposed', 'convcnp'])]), ('true', read('results/natural/zoom__nets3-*'))):
    w = d.assign(bin=pd.cut(d.inside, [2, 6, 9, 15, 30, 1000], labels=False)).groupby(['src', 'fire', 'tag', 'rep', 't', 'bin', 'method'])[['iou', 'mae']].mean().unstack('method').reset_index(); o[n] = []
    for i in range(5): q = w[w.bin == i]; v = {(m, k): q[m][k].groupby([q.src, q.fire]).mean() for m in ('iou', 'mae') for k in ('proposed', 'convcnp')}; o[n].append(dict(n=int(len(q)), fires=int(len(v['iou', 'proposed'])), iou=[float(v['iou', k].mean()) for k in ('proposed', 'convcnp')], mae=[float(v['mae', k].mean()) for k in ('proposed', 'convcnp')], diff=boot(v['iou', 'proposed'] - v['iou', 'convcnp'])))
json.dump(o, open('results/extra/reached_fires.json', 'w'))
# recent hours without a report treated as unobserved
d = read('results/delay/delay__*.csv.gz'); z = fires(d, 'iou') - fires(cnp, 'iou'); e = d[d.seed == d.seed.min()]; ap = []
for f in sorted(glob.glob('results/delay/delay__*.npz')): q = np.load(f); k = np.array([(s, i) not in REPEATED for s, i in zip(e.src, e.fire)])[q['case']]; ap.append(float(AP(q['true'][k] == 0, q['fire'][k])))
json.dump(dict(n=int(len(z)), cases=int(len(e)), proposed=dict(iou=[float(fires(d, 'iou').mean())], mae=[float(fires(d, 'mae').mean())], ap=float(np.mean(ap))), convcnp=dict(iou=[float(fires(cnp, 'iou').mean())], mae=[float(fires(cnp, 'mae').mean())]), diff=boot(z), wins=float((z > 0).mean())), open('results/extra/delay.json', 'w'))
# average precision with measured outages: difference to ConvCNP with cause output, resampled over the days and shutoffs of the record
S = {'ordinary': starts(QUIET), 'shutoff': starts(SHUT)}; T = np.load('results/extra/attr_background__truth.npz'); e = pd.read_csv('results/extra/attr_background__cases.csv'); s = pd.to_datetime([S[a][np.random.default_rng(zlib.crc32(f'{a}|{b}|{c}'.encode())).integers(len(S[a]))] for a, b, c in zip(e.tag, e.src, e.fire)])
day = np.where(e.tag == 'ordinary', s.strftime('%m-%d'), np.where(s < pd.Timestamp('2020-10-20'), 'October 14', 'October 25')); k = np.array([(a, b) not in REPEATED for a, b in zip(e.src, e.fire)])[T['case']]; true, D = T['true'][k] == 0, day[T['case']][k]; q = {m: [np.load(f)['cause'][k, 0] for f in sorted(glob.glob(f'results/extra/attr_background__{m}_s*.npz'))] for m in ('nets3-proposed', 'nets3c-convcnp_cause')}
lead = lambda i: float(np.mean([AP(true[i], v[i]) for v in q['nets3-proposed']]) - np.mean([AP(true[i], v[i]) for v in q['nets3c-convcnp_cause']])); u = np.unique(D); ix = [np.where(D == x)[0] for x in u]; g = np.random.default_rng(1); R = [lead(np.concatenate([ix[j] for j in g.integers(0, len(u), len(u))])) for _ in range(2000)]
json.dump(dict(difference=lead(np.arange(len(true))), interval=[float(v) for v in np.percentile(R, [2.5, 97.5])], shutoffs={x: lead(D == x) for x in ('October 14', 'October 25')}), open('results/extra/attribution_days.json', 'w'))
print({n: json.load(open(f'results/extra/{n}.json')) for n in ('states_test', 'delay', 'attribution_days')}); print('mean share of the region that burnt at true size', round(float(np.mean([(l[2] <= 1).mean() for l in pickle.load(open(C + '/tests_natural.pkl', 'rb'))])), 4))
