"""Unknown gateways with simulated outages: known groups, groups by location, and groups recovered from coinciding silences. The way of grouping is selected for every model with the development fires.
usage: assoc_eval.py <folder/name_sSEED.pt ...>"""
from evaluate import *; from regroup import regroup; from make_tests import grid, subset, EXT
OPT = {'location': None, 'recovered 0.5': (.5, 4), 'recovered 0.8': (.8, 4)}; ap = lambda Q, o: Q if OPT[o] is None else [(regroup(l[0], *OPT[o]), *l[1:]) for l in Q]
P = subset(140); DEV = grid(('gofer',), (120, 240), (.6, 1.), 'assoc', None, 2, proxy=True); TE = {k: grid(EXT, (60, 120, 240), (.6, 1.), 'assoc', P, 1, proxy=k) for k in (False, True)}; os.makedirs(OUT, exist_ok=True)
D = {o: ap(DEV, o) for o in OPT}; T = {o: ap(TE[True], o) for o in OPT}


def score(n, Q): R = predict(n, Q); m, x = decode(R['p']); M = np.array([metrics(m[j], R['T'][j], Q[j][2]) for j in range(len(Q))]); return R, m, x, M


for f in sys.argv[1:]:
    n, i = load(f'{CACHE}/{f}'); nm = f"{i['name']}_s{i['seed']}"; sel = {o: float(score(n, D[o])[3][:, 0].mean()) for o in OPT}; best = max(sel, key=sel.get); rows = []
    for lab, Q in [('known', TE[False])] + [(o, T[o]) for o in OPT]: R, m, x, M = score(n, Q); d = pd.DataFrame([l[3] for l in Q]); d[COLS[:7]] = M; d['grouping'] = lab; d['nll'] = R['nll']; d['selected'] = lab == best; rows.append(d)
    d = pd.concat(rows); d['method'] = i['name']; d['seed'] = i['seed']; d.to_csv(f'{OUT}/assoc__{nm}.csv.gz', index=False); print(nm, 'development fires', {k: round(v, 4) for k, v in sel.items()}, '->', best, flush=True)
