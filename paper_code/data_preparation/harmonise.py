"""Channel harmonisation: low-pass + decimate every recording to fs = 1.667 kHz (FIR anti-alias, zero phase), keeping
only the band (< ~650 Hz) where the Ch 1 and Ch 2 noise floors agree. Also re-quantised to the 8.04 mV grid (prep_dso)."""
import numpy as np
from scipy.signal import decimate
S = np.load('dso_segs.npy', allow_pickle=True)
H = [decimate(np.asarray(x, float), 6, ftype='fir', zero_phase=True).astype(np.float32) for x in S]
np.save('dso_h.npy', np.array(H, dtype=object), allow_pickle=True); print('fs 1666.7 Hz; lengths', min(map(len, H)), max(map(len, H)))
