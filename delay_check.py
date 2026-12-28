"""Main test with measured outages: reporting sensors whose last report is one or two hours old are treated as unobserved after this report.
usage: delay_check.py build | <folder/name_sSEED.pt ...>"""
import os, pickle, sys, numpy as np, pandas as pd
from real_background import build, score, EXT, C
if sys.argv[1] == 'build':
    build(EXT, 'background_delay', reports=True); B = pickle.load(open(C + '/tests_background_delay.pkl', 'rb')); al = np.concatenate([b[0]['alive'] for b in B]) > 0; n = np.concatenate([np.full(len(b[0]['s']), round(1 / float(b[0]['r']))) for b in B]); h = np.round(n * (1 - np.concatenate([b[0]['last'] for b in B])))[al]
    print('reporting sensors by hours without a report', {int(k): round(float((h == k).mean()), 4) for k in np.unique(h)}); sys.exit()
from evaluate import load, predict, decode, metrics, COLS
os.makedirs('results/delay', exist_ok=True); L = pickle.load(open(C + '/tests_background_delay.pkl', 'rb'))
for f in sys.argv[1:]:
    n, i = load(f'{C}/{f}'); R = predict(n, L); m, x = decode(R['p']); d = pd.DataFrame([l[3] for l in L]); d[COLS[:7]] = [metrics(m[j], R['T'][j], L[j][2]) for j in range(len(L))]; d['method'] = i['name']; d['seed'] = i['seed']; tag = f.replace('/', '-')[:-3]; d.to_csv(f'results/delay/delay__{tag}.csv.gz', index=False)
    k = [l[0]['alive'] == 0 for l in L]; np.savez_compressed(f'results/delay/delay__{tag}.npz', case=np.concatenate([np.full(int(a.sum()), j) for j, a in enumerate(k)]), true=np.concatenate([l[0]['cause'][a] for l, a in zip(L, k)]), fire=np.concatenate([c[a, 0] for c, a in zip(R['cause'], k)])); print(tag, len(L), d.iou.mean().round(4), d.mae.mean().round(4), flush=True)
