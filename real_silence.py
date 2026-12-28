"""Hourly record of the PurpleAir network of Sonoma and Napa counties, autumn 2020 (doi 10.5065/xq6t-v944), and the Glass fire (observed front: hourly GOFER perimeters).
The feeders that power the households are unknown, so the sensors are grouped by location (k-means, one group per ten sensors).
usage: real_silence.py  ->  $DR_CACHE/tests_real.pkl (maps of the Glass fire), $DR_CACHE/real_raw.npz (sensor positions, record, observed arrival times)
"""
import io, os, pickle, re, sys, zipfile, numpy as np, pandas as pd, shapefile, shapely
from scipy.cluster.vq import kmeans2
from sim import G
RAW = os.environ['DR_CACHE'] + '/raw/'; BOX = (38.18, 38.88, -123.14, -122.25)      # monitored region: the counties, not the fire


def telemetry():
    z = zipfile.ZipFile(RAW + '404_buchholz.zip'); idx = pd.date_range('2020-08-01', '2020-11-06', freq='h', tz='UTC', inclusive='left'); P = []; A = []
    for f in sorted(z.namelist()):
        m = re.search(r'PurpleAir_(\d+)_(.*)_(-?\d+\.\d+)_(-?\d+\.\d+)\.csv$', f)
        if not m or not (BOX[0] < float(m[3]) < BOX[1] and BOX[2] < float(m[4]) < BOX[3]): continue
        a = pd.read_csv(z.open(f)); t = pd.to_datetime(a.iloc[:, 0], errors='coerce', utc=True); ok = a.iloc[:, 3:7].notna().any(axis=1) & t.notna() & (t.dt.year == 2020); on = idx.isin(t[ok].dt.floor('h'))
        if on.sum() > 48: P.append((float(m[3]), float(m[4]))); A.append(on)
    return np.array(P), np.array(A).T, idx


def to_grid(lat, lon): return np.c_[(BOX[1] - lat) / (BOX[1] - BOX[0]) * G, (lon - BOX[2]) / (BOX[3] - BOX[2]) * G]


def glass():
    z = zipfile.ZipFile(RAW + 'GOFER.zip'); p = 'GOFER/GOFER_Combined/GOFERC_fireProg'; r = shapefile.Reader(shp=io.BytesIO(z.read(p + '.shp')), shx=io.BytesIO(z.read(p + '.shx')), dbf=io.BytesIO(z.read(p + '.dbf'))); d = pd.DataFrame([x.as_dict() for x in r.records()]); d = d[d.fname == 'Glass'].copy(); d['t'] = pd.to_datetime(d.tUTC, utc=True); d = d.sort_values('t'); q = 4; n = G * q; lat = BOX[1] - (np.arange(n) + .5) / n * (BOX[1] - BOX[0]); lon = BOX[2] + (np.arange(n) + .5) / n * (BOX[3] - BOX[2]); X, Y = np.meshgrid(lon, lat); T = np.full((n, n), np.inf); t0 = d.t.iloc[0]
    from prepare_fires import smooth_steps
    for i, t in zip(d.index, d.t):
        g = shapely.make_valid(shapely.geometry.shape(r.shape(int(i)).__geo_interface__)); m = np.zeros_like(T, bool); u = np.isinf(T); m[u] = shapely.contains_xy(g, X[u], Y[u]); T[m] = (t - t0).total_seconds() / 3600
    T = smooth_steps(T); T = T.reshape(G, q, G, q).transpose(0, 2, 1, 3).reshape(G, G, -1); n_ = np.isfinite(T).sum(-1); return np.where(n_ >= q * q / 2, np.where(np.isfinite(T), T, 1e9).min(-1), np.inf), t0


def case(P, A, idx, t0, hours, dead=3, t=1.):
    """operator view at t0 + hours: sensors that were online when the window opened; silent = nothing heard for `dead` hours"""
    i0 = int(np.searchsorted(idx, t0)); i1 = i0 + int(hours); on = A[i0 - dead:i0 + 1].any(0); W = A[i0:i1 + 1][:, on]; H_ = np.arange(len(W)); last = np.where(W.any(0), (W * (H_[:, None] + 1)).max(0) - 1, 0); alive = last > len(W) - 1 - dead; p = to_grid(*P[on].T).astype(np.float32); N = len(p); M = max(4, N // 10)
    z, gw = kmeans2(p.astype(float), M, minit='++', seed=0); return dict(p=p, gw=gw.astype(np.int32), z=z.astype(np.float32), s=np.where(alive, 1., np.minimum((last + 1) / hours, 1 - 1e-3)).astype(np.float32), alive=alive.astype(np.float32), r=np.float32(1. / hours), cause=np.full(N, -1, np.int8), gfire=np.zeros(M, bool), ug=np.full(M, np.inf, np.float32)), t


if __name__ == '__main__':
    P, A, idx = telemetry(); T, t0 = glass(); L = []; print('sensors in region', len(P), 'burnt share of region', np.isfinite(T).mean().round(3), 'ignition', t0)
    for h in (12, 18, 24, 30, 36, 48, 60, 72):
        c, t = case(P, A, idx, t0, h); y = np.where(np.isfinite(T), T, 1e9).astype(np.float32) / h; u = c['p'].astype(int); inside = y[u[:, 0], u[:, 1]] <= 1; L.append((c, t, y, dict(src='glass', fire=0, rep=h, N=len(c['s']), t=h, tag='glass'))); print(h, 'h: online at start', len(c['s']), 'silent', int((c['alive'] == 0).sum()), '| inside the burnt area', int(inside.sum()), 'of which silent', int((inside & (c['alive'] == 0)).sum()), '| burnt share', (y <= 1).mean().round(3))
    for d in ('2020-10-14 18:00', '2020-10-25 18:00'): c, t = case(P, A, idx, pd.Timestamp(d, tz='UTC'), 48); print('power shutoff,', d, 'and 48 h: online', len(c['s']), 'silent', int((c['alive'] == 0).sum()))
    pickle.dump(L, open(os.environ['DR_CACHE'] + '/tests_real.pkl', 'wb')); np.savez(os.environ['DR_CACHE'] + '/real_raw.npz', P=P, A=A, T=T, box=BOX)
