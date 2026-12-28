"""Glass fire: last report of every sensor inside the burnt area before its first silence of at least 3 h after ignition, against the arrival of the observed front (hourly GOFER perimeters). -> results/extra/glass_arrivals.csv"""
import os, numpy as np, pandas as pd
G = 64; Z = np.load(os.environ['DR_CACHE'] + '/real_raw.npz'); A, T, P, B = Z['A'], Z['T'], Z['P'], Z['box']; idx = pd.date_range('2020-08-01', '2020-11-06', freq='h', tz='UTC', inclusive='left'); t0 = pd.Timestamp('2020-09-27 10:00', tz='UTC'); i0 = idx.get_loc(t0)
lat, lon = P.T; u = np.c_[(B[1] - lat) / (B[1] - B[0]) * G, (lon - B[2]) / (B[3] - B[2]) * G]; on = A[i0 - 3:i0 + 1].any(0); f = T[u[:, 0].astype(int), u[:, 1].astype(int)]; rows = []
for i in np.where(on & (f <= 72))[0]:
    w = A[i0:i0 + 100, i]; last = 0
    for h in range(1, 97):
        if w[h]: last = h
        elif h - last >= 3: break
    rows.append(dict(sensor=int(i), front=float(f[i]), last=float(last + 1), silent=not w[last + 1:last + 4].any()))
d = pd.DataFrame(rows).sort_values('front'); d['difference'] = d['last'] - d.front; d.to_csv('results/extra/glass_arrivals.csv', index=False); print(d.round(1).to_string()); print('within 6 h', (d.difference.abs() <= 6).sum(), 'median', d.difference.median(), d.difference.abs().median())
