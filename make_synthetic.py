"""Simulated wildfires for training and validation. usage: make_synthetic.py <training fires> <validation fires> <workers>  ->  $DR_CACHE/synthetic.npz"""
import os, sys, time, numpy as np
from multiprocessing import Pool
from sim import fire
def part(a): seed, n = a; g = np.random.default_rng([seed, 77]); return np.stack([fire(g) for _ in range(n)]).astype(np.float16)
if __name__ == '__main__':
    n, v, w = map(int, sys.argv[1:4]); t = time.time(); m = 500
    with Pool(w) as p: A = np.concatenate(p.map(part, [(i, m) for i in range((n + v + m - 1) // m)], chunksize=1))
    np.savez(os.environ['DR_CACHE'] + '/synthetic.npz', train=A[:n], val=A[n:n + v]); print('synthetic fires', A.shape, round(time.time() - t), 's')
