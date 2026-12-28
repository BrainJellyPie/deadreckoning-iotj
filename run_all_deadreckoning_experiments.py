"""Whole pipeline. A step whose output exists is skipped, so that an interrupted run can be started again.
usage: run_all_deadreckoning_experiments.py [first step 1-5] [--dry]
steps: 1 data and test cases, 2 training, 3 evaluation, 4 summaries and tables, 5 figures; --dry prints the commands that would run
environment: DR_CACHE (input data, test cases, checkpoints; default ./cache), DR_JOBS (parallel processes in steps 2 and 3; default 1), OMP_NUM_THREADS (threads per process; default 1)"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); os.chdir(H); C = os.path.abspath(os.environ.get('DR_CACHE', 'cache')); JOBS = int(os.environ.get('DR_JOBS', 1)); a = [x for x in sys.argv[1:] if x != '--dry']; first = int(a[0]) if a else 1; dry = '--dry' in sys.argv
os.environ.update(DR_CACHE=C, DR_BUILD=os.environ.get('DR_BUILD', C), PYTHONPATH=H); os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.pop('DR_SHARE', None); SHARE = dict(DR_SHARE='0.6')      # evaluation only: the final duration of a fire is unknown while it burns
R = 'results/'; ck = lambda d, m, n: [f'{d}/{m}_s{s}.pt' for s in range(n)]; tag = lambda f: f.replace('/', '-')[:-3]
MODELS = dict(proposed=3, convcnp=3, anp=3, gridtnp=3, gnn=2, no_tree=2, one_pass=2, no_calibration=2, no_gateway=1, no_supervision=1); N3 = [f for m, n in MODELS.items() for f in ck('nets3', m, n)]; LONG = [f'{d}/{m}_s0.pt' for d in ('nets3_long', 'nets3_6k') for m in ('proposed', 'convcnp')]; CAUSE = ck('nets3c', 'convcnp_cause', 2); STATES = ck('nets3d', 'convcnp_states', 2); PLAIN = ['nets3e/proposed_s0.pt', *ck('nets3e', 'convcnp', 2)]; DR, CNP = ck('nets3', 'proposed', 3), ck('nets3', 'convcnp', 3); OTHER = [f'nets3/{m}_s0.pt' for m in ('anp', 'gridtnp', 'gnn')]


def run(jobs, parallel=False):
    """jobs: (outputs, command, additional environment)"""
    todo = [j for j in jobs if dry or not j[0] or not all(os.path.exists(p) for p in j[0])]
    def one(j):
        print('$', *[f'{k}={v}' for k, v in j[2].items()], 'python', *j[1], flush=True)
        if not dry: [os.makedirs(os.path.dirname(p) or '.', exist_ok=True) for p in j[0]]; subprocess.run([sys.executable, *map(str, j[1])], check=True, env={**os.environ, **j[2]})
    if parallel and JOBS > 1 and not dry:
        with ThreadPoolExecutor(JOBS) as p: list(p.map(one, todo))
    else: [one(j) for j in todo]


def data():
    c = lambda *n: [f'{C}/{x}' for x in n]
    run([(c('synthetic.npz'), ('make_synthetic.py', 24000, 1500, os.cpu_count()), {}), (c('fires/feds_new.npz'), ('prepare_fires.py', C + '/raw/', C + '/fires'), {}), (c('real_raw.npz'), ('real_silence.py',), {}), ([R + 'extra/glass_arrivals.csv'], ('glass_arrivals.py',), {}),
         *[(c(f'tests_{g}.pkl'), ('make_tests.py', g), {}) for g in ('dev', 'main', 'new', 'stress')], (c('tests_background.pkl', 'tests_background_dev.pkl'), ('real_background.py', 'build'), {}), (c('tests_natural.pkl', 'tests_link.pkl'), ('natural.py', 'build'), {}), (c('tests_natural_dev.pkl'), ('natural.py', 'dev'), {}), (c('tests_background_delay.pkl'), ('delay_check.py', 'build'), {}), ([R + 'exactness.json'], ('test_tree.py', R + 'exactness.json'), {})])


def train():
    job = lambda f, steps, env={}: ([f'{C}/{f}'], ('train.py', f.split('/')[1][:-3].rsplit('_s', 1)[0], f[-4], steps, f"{C}/{f.split('/')[0]}"), env)
    run([job(f, 1500) for f in N3] + [job(f, 3000 if 'long' in f else 6000) for f in LONG] + [job(f, 3000) for f in CAUSE] + [job(f, 1500) for f in STATES] + [job(f, 1000, dict(DR_PLAIN='1')) for f in PLAIN] + [job('nets3f/oracle_s0.pt', 1500, dict(DR_WRONG='1'))], True)


def evaluate():
    ev = lambda g, f, d='v5', **e: ([f"{R}{d}/{g}__{f.split('/')[1][:-3]}.csv.gz"], ('evaluate.py', g, f), {**SHARE, **e}); j = lambda out, *c, **e: ([R + o for o in out], c, {**SHARE, **e})
    run([ev(g, f) for g in ('main', 'new') for f in N3 + CAUSE + STATES] + [ev('stress', DR[0])] + [ev(g, f, d, DR_OUT=R + d) for f in LONG for g in ('main', 'new') for d in ['v5_3k' if 'long' in f else 'v5_6k']]
        + [j([f'background/grouping__{tag(f)}.json'], 'real_background.py', 'select', f) for f in N3 + LONG + CAUSE + STATES + PLAIN]
        + [j(['extra/attribution_settings.json'], 'attribution.py', 'tune'), j(['extra/smoothing_settings.json'], 'tree_smoothing.py', 'tune'), j(['extra/glass.csv'], 'glass5.py')], True)
    run([j([f'background/background__{tag(f)}.csv.gz'], 'real_background.py', 'eval', f) for f in N3 + LONG + CAUSE + STATES + PLAIN] + [j([f'extra/attr_{g}__{tag(f)}.npz'], 'attribution.py', g, f) for g in ('main', 'new', 'background') for f in [x for x in N3 if not x.startswith(('nets3/anp_s1', 'nets3/anp_s2', 'nets3/gridtnp_s1', 'nets3/gridtnp_s2', 'nets3/one_pass', 'nets3/no_calibration'))] + LONG + CAUSE]
        + [j([f'v5/{g}__classical{i}_s0.csv.gz'], 'classical.py', g, i, 2) for g in ('main', 'new', 'background') for i in (0, 1)] + [j([f'v5/{g}__smoothing_s0.csv.gz', f'extra/attr_{g}__smoothing.npz'], 'tree_smoothing.py', g) for g in ('main', 'new', 'background')] + [j([f'v5/{g}__floor_s0.csv.gz'], 'floor_map.py', g) for g in ('main', 'new', 'background')]
        + [j([f"v5/assoc__{f.split('/')[1][:-3]}.csv.gz"], 'assoc_eval.py', f) for f in N3 if f.split('/')[1].startswith(('proposed', 'convcnp', 'anp', 'gridtnp', 'gnn'))] + [j([f'conditions/{tag(f)}.csv.gz'], 'conditions.py', f) for f in DR + CNP + OTHER[:2]]
        + [j([f'natural/{w}__{tag(f)}.csv.gz' for w in ('natural', 'link')], 'natural.py', 'eval', f) for f in DR + CNP + OTHER] + [j([f'natural/zoom__{tag(f)}.csv.gz'], 'zoom.py', 'natural', 2.5, f) for f in DR + CNP] + [j(['natural/no_outages.csv.gz'], 'no_outages.py', *DR, *CNP), j(['corrupted/trained_with_errors.csv.gz'], 'corrupted2.py')]
        + [j([f'perimeter/{g}.csv.gz'], 'perimeter.py', g, *DR, *CNP) for g in ('main', 'background')] + [j([f'delay/delay__{tag(f)}.csv.gz'], 'delay_check.py', f) for f in DR] + [j(['extra/glass_extra.json'], 'glass_extra.py')], True)
    run([j(['glassonly/glassonly__classical0_s0.csv.gz'], 'classical.py', 'glassonly', 0, 1, DR_OUT=R + 'glassonly'), j(['glassonly/glassonly__smoothing_s0.csv.gz'], 'tree_smoothing.py', 'glassonly', DR_OUT=R + 'glassonly'),
         j(['perimeter/growth.csv.gz'], 'perimeter_growth.py'), j(['extra/normalization.csv'], 'norm_check.py', *DR), j(['windows.json'], 'windows.py')])


def summarize(): [run([([], (f,), SHARE)]) for f in ('collect5.py', 'collect6.py', 'collect7.py', 'collect8.py', 'tables.py')]


def figures():
    if not dry: os.makedirs('figs/out', exist_ok=True)
    run([(['figs/maps.npy'], ('prep_maps.py',), SHARE), (['figs/glass.npy'], ('figs/prep_glass.py',), {})]); run([([], (f'figs/{f}.py', 'figs/out'), {}) for f in ('fig1_method', 'fig2_real', 'fig3_causes', 'fig4_accuracy', 'fig5_maps', 'fig6_conditions')])


for i, f in enumerate((data, train, evaluate, summarize, figures), 1):
    if i >= first: print(f'== step {i}: {f.__name__}', flush=True); f()
