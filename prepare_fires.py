"""Real fire progressions -> continuous arrival-time rasters (256 x 256 over the final bounding square).

GOFER       28 California fires, hourly, geostationary (development only)
PT-FireSprd Portugal 2015-2024, sub-daily, airborne/ground/satellite (external test)
FEDS        western US 2014-2018, 12-hourly, VIIRS (external test; 2014 and 2015 were held out until all methods and settings were fixed)
MedEU       Mediterranean/Europe 2017-2023, daily, PlanetScope (external test)

Perimeters are snapshots. Inside every growth increment the arrival time is interpolated between the two snapshots in
proportion to the distance from the older perimeter: T = t0 + (t1 - t0) d_old / (d_old + d_new).
Selection rules are fixed here, before any model is evaluated: at least MIN_STEP perimeter times and no single increment
larger than MAX_JUMP of the final area.
usage: prepare_fires.py <folder with the raw files> <output folder> [gofer pt medeu feds feds_new]
"""
import io, os, re, sys, zipfile, warnings
import numpy as np, pandas as pd, shapefile, shapely
from scipy.ndimage import distance_transform_edt as edt, label
warnings.filterwarnings('ignore')
RAW, OUT = (sys.argv[1:3] + ["", ""])[:2]; R = 256
MIN_STEP = dict(gofer=5, pt=5, feds=8, medeu=4); MAX_JUMP = .7


def arrival(polys, times, lonlat):
    """polys: shapely geometries, times: hours; cumulative burnt area at each time. returns raster (inf = never burnt), side in km"""
    o = np.argsort(times, kind='stable'); polys = [polys[i] for i in o]; times = np.asarray(times, float)[o]
    b = np.array([p.bounds for p in polys if not p.is_empty]); x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    kx = np.cos(np.radians((y0 + y1) / 2)) * 111.32 if lonlat else 1e-3; ky = 110.57 if lonlat else 1e-3
    side = max((x1 - x0) * kx, (y1 - y0) * ky) * 1.02; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; g = (np.arange(R) + .5) / R - .5
    X, Y = np.meshgrid(cx + g * side / kx, cy - g * side / ky); T = np.full((R, R), np.inf)
    for p, t in zip(polys, times):
        if p.is_empty: continue
        n = np.isinf(T)
        if not n.any(): break
        shapely.prepare(p); m = np.zeros((R, R), bool); m[n] = shapely.contains_xy(p, X[n], Y[n]); T[m] = t
    return T, side


def smooth_steps(T):
    """continuous arrival inside every increment"""
    u = np.unique(T[np.isfinite(T)]); C = np.full_like(T, np.inf); prev = np.zeros(T.shape, bool); t0 = u[0] - (np.median(np.diff(u)) if len(u) > 1 else 1.)
    for t in u:
        now = T <= t; new = now & ~prev; dn = edt(np.pad(now, 1))[1:-1, 1:-1]
        if prev.any(): do = edt(~prev); f = do / (do + dn)
        else: f = 1 - dn / (dn.max() + 1e-9)
        C[new] = (t0 + (t - t0) * f)[new]; prev = now; t0 = t
    return C - C[np.isfinite(C)].min()


def keep(name, T, side, src, store, minimum):
    fin = np.isfinite(T); a = fin.sum(); u, c = np.unique(T[fin], return_counts=True)
    ok = len(u) >= minimum and c.max() / max(a, 1) <= MAX_JUMP and side > 2.
    if ok: store.append(dict(name=name, src=src, T=smooth_steps(T).astype(np.float32), side=side, steps=len(u), jump=c.max() / a, hours=u[-1] - u[0], km2=a * (side / R) ** 2))
    return ok


def geom(r, i): return shapely.make_valid(shapely.geometry.shape(r.shape(i).__geo_interface__))


def reader(z, p, **k): return shapefile.Reader(shp=io.BytesIO(z.read(p + '.shp')), shx=io.BytesIO(z.read(p + '.shx')), dbf=io.BytesIO(z.read(p + '.dbf')), **k)


def by_index(z, p):
    """polygons through the index file only; edited shapefiles keep deleted shapes in the .shp stream, which strict readers reject"""
    x = np.frombuffer(z.read(p + '.shx')[100:], '>i4').reshape(-1, 2); b = z.read(p + '.shp'); out = []
    for o, n in x:
        c = b[o * 2 + 8:o * 2 + 8 + n * 2]; ty = int(np.frombuffer(c[:4], '<i4')[0])
        if ty not in (5, 15, 25): out.append(shapely.Polygon()); continue
        np_, nq = np.frombuffer(c[36:44], '<i4'); parts = np.r_[np.frombuffer(c[44:44 + 4 * np_], '<i4'), nq]; q = np.frombuffer(c[44 + 4 * np_:44 + 4 * np_ + 16 * nq], '<f8').reshape(-1, 2); O = []; H = []
        for i, j in zip(parts[:-1], parts[1:]):
            r = q[i:j]
            if len(r) < 4: continue
            (O if ((r[1:, 0] - r[:-1, 0]) * (r[1:, 1] + r[:-1, 1])).sum() > 0 else H).append(shapely.make_valid(shapely.Polygon(r)))
        g = shapely.union_all(O) if O else shapely.union_all(H); out.append(shapely.make_valid(shapely.difference(g, shapely.union_all(H))) if O and H else g)
    return out


def gofer(S):
    r = reader(zipfile.ZipFile(RAW + 'GOFER.zip'), 'GOFER/GOFER_Combined/GOFERC_fireProg'); d = pd.DataFrame([x.as_dict() for x in r.records()]); n = 0
    for (f, y), q in d.groupby(['fname', 'fyear']):
        T, s = arrival([geom(r, int(i)) for i in q.index], q.timestep.astype(float).values, True); n += 1; keep(f'{f} {y}', T, s, 'gofer', S, MIN_STEP['gofer'])
    return n


def pt(S):
    z = zipfile.ZipFile(RAW + 'ZENODO_PT-FireSprd_v2.0.zip'); n = 0; seen = set()
    for a in sorted(x for x in z.namelist() if x.startswith('L1') and x.endswith('.shp')):
        try: r = reader(z, a[:-4], encoding='latin1')
        except KeyError: continue
        F = [f[0] for f in r.fields[1:]]
        if 'date_hour' not in F or 'type' not in F: continue
        nm = re.sub(r'\.shp$', '', os.path.basename(a)); y = a.split('/')[1]
        if nm in seen: continue
        seen.add(nm); n += 1; d = pd.DataFrame([x.as_dict() for x in r.iterRecords()])
        if 'date_hour' not in d: print('no records', nm); continue
        t = pd.to_datetime(d.date_hour.astype(str), errors='coerce', format='mixed'); ok = t.notna()
        if ok.sum() < 3: continue
        
        G = by_index(z, a[:-4])
        if len(G) != len(d): print('length mismatch', nm, len(G), len(d)); continue
        b = [q for q in G if not q.is_empty][0].bounds; ll = abs(b[0]) < 180 and abs(b[1]) < 90; h = (t - t[ok].min()).dt.total_seconds() / 3600
        und = [g for g, k in zip(G, ok) if not k]; T, s = arrival([g for g, k in zip(G, ok) if k] + und, list(h[ok]) + [1e6] * len(und), ll)
        if (T == 1e6).any():      # burnt at an unknown time: take the time of the nearest dated pixel
            un = T == 1e6; share = un.sum() / np.isfinite(T).sum(); ix = edt(un | np.isinf(T), return_distances=False, return_indices=True); T[un] = T[ix[0][un], ix[1][un]]
            if share > .25: continue
        keep(f'{re.sub("progress(ion|ao)_?", "", nm, flags=re.I)} {y}', T, s, 'pt', S, MIN_STEP['pt'])
    return n


def medeu(S):
    r = reader(zipfile.ZipFile(RAW + 'FireSpread_MedEU.zip'), 'FireSpread_MedEU', encoding='latin1'); d = pd.DataFrame([x.as_dict() for x in r.records()]); n = 0
    t = pd.to_datetime(d.Acqu_date.astype(str) + ' ' + d.Acqu_time.fillna('12:00:00').astype(str), errors='coerce')
    for f, q in d.groupby('EFFIS_id'):
        q = q[(q['BA (ha)'].notna()) & t[q.index].notna()]; q = q[[r.shape(int(i)).shapeType != 0 and len(r.shape(int(i)).points) > 3 for i in q.index]]; n += 1
        if len(q) < 3: continue
        h = (t[q.index] - t[q.index].min()).dt.total_seconds() / 3600; T, s = arrival([geom(r, int(i)) for i in q.index], h.values, False); keep(f'EFFIS {f}', T, s, 'medeu', S, MIN_STEP['medeu'])
    return n


def feds(S, years=(2016, 2017, 2018)):
    import pyarrow.parquet as pq
    n = 0
    for y in years:
        f = pq.ParquetFile(f'{RAW}feds_western_us_{y}_af_postprocessed.parquet'); a = f.read(columns=['mergeid', 'farea', 't', 'fireID', 'invalid', 'ftype']); a.validate(full=True); a = a.to_pandas()
        for c in ('t', 'fireID'):
            if c not in a: a[c] = a.index.get_level_values(c)
        a = a.reset_index(drop=True); m = a.groupby('mergeid').agg(area=('farea', 'max'), nt=('t', 'nunique')); big = m[(m.area > 40) & (m.nt >= 8)].index; h = f.read(columns=['hull']); h = h.column('hull') if 'hull' in h.column_names else h.column(0)
        for k in big:
            q = a[a.mergeid == k].sort_values('t'); n += 1; G = [shapely.make_valid(shapely.from_wkb(h[int(i)].as_py())) for i in q.index]; hr = (q.t - q.t.min()).dt.total_seconds() / 3600
            T, s = arrival(G, hr.values, abs(G[0].bounds[0]) < 181); keep(f'FEDS {int(k)} {y}', T, s, 'feds', S, MIN_STEP['feds'])
        print(y, len(big), flush=True)
    return n


def feds_new(S): return feds(S, (2014, 2015))      # held-out fires


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); rows = []
    for fn in [globals()[k] for k in (sys.argv[3:] or ['gofer', 'pt', 'medeu', 'feds', 'feds_new'])]:
        S = []; n = fn(S); T = np.stack([s.pop('T') for s in S]); d = pd.DataFrame(S); np.savez_compressed(f'{OUT}/{fn.__name__}.npz', T=T); d.to_csv(f'{OUT}/{fn.__name__}.csv', index=False)
        print(fn.__name__, 'candidates', n, 'kept', len(S), '| km2 median', round(d.km2.median(), 1), 'steps median', d.steps.median(), 'hours median', round(d.hours.median()), 'burnt/box', round(float(np.isfinite(T).mean()), 2), flush=True)
