import numpy as np, pandas as pd, re, glob, os
B = 'dso files only all faults collected/'   # folder of the raw DSO exports (not public)
D = {'healthy': 'healthy', 'brb': 'broken rotor bar', 'ber': 'broken end ring', 'inner': 'inner raceway fault', 'outer': 'outer racway fault', 'ball': 'ball drilled fault'}
rows, X = [], []
for c, d in D.items():
    for f in sorted(glob.glob(B + d + '/*.csv')):
        stem = os.path.basename(f)[:-4]; load = int(re.sub(r'\D', '', stem))
        a = pd.read_csv(f, skiprows=2, header=None).values.astype(float)
        t, v = a[:, 0], a[:, 1]
        txt = open(f[:-4] + '.txt').read()
        ch = re.search(r'Ch (\d) Scale ([\d.]+)mV/, Pos ([-\d.]+)mV', txt); fr = re.search(r'Frequency\(1\), Cur ([\w.]+)', txt); pk = re.search(r'Pk-Pk\(1\), Cur ([\w. ]+)', txt)
        dt = np.median(np.diff(t))
        rows.append(dict(cls=c, load=load, file=stem, n=len(v), fs=round(1 / dt), ch=int(ch.group(1)), scale_mV=float(ch.group(2)), pos_mV=float(ch.group(3)),
                         dso_freq=fr.group(1) if fr else '', dso_pkpk=pk.group(1).strip() if pk else '', nan=int(np.isnan(v).sum())))
        X.append(v[:50000] if len(v) >= 50000 else np.pad(v, (0, 50000 - len(v)), constant_values=np.nan))
X = np.array(X, np.float32); M = pd.DataFrame(rows); np.save('dso_X.npy', X); M.to_csv('dso_meta.csv', index=False)
print(M.groupby('cls')[['n', 'fs', 'ch', 'scale_mV', 'pos_mV', 'nan']].agg(['min', 'max']).to_string())
print(M.groupby(['cls', 'ch']).size())
