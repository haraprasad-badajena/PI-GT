"""Spectral front end of PI-GT (Section III-B of the paper) and the global descriptors of the feature branch.

For every view of a stator-current record:
  1. locate the fundamental f1 in a Hann-windowed, zero-padded spectrum;
  2. fit the odd harmonics h*f1 (h = 1, 3, ..., 13) by least squares and take the residual r = x - A c;
  3. compute the residual spectrum R(f) in dB relative to the fundamental, Eq. (14);
  4. estimate the rotor frequency fr from the strongest pair f1 -/+ fr and the slip s = 1 - p fr / f1;
  5. read the line levels and local floors that form the eight features of each of the 19 graph nodes (Table I).
Because the fit is linear, a sensor gain scales A_h and r alike, so every graph feature is gain-invariant.

The defaults reproduce Dataset A (22-kW, 4-pole, 50-Hz motor; currents decimated to fs = 1666.7 Hz; bearings
6309/6310). For another machine, change MotorConfig (sampling rate, rotor-frequency search range, pole pairs,
bearing defect factors).
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.stats import kurtosis, skew

from .graph import HARMONICS, BANDS_HZ


@dataclass
class MotorConfig:
    fs: float = 1e4 / 6                   # sampling rate of the (harmonised) current, Hz
    view_len: int = 4096                  # samples per view (2.46 s at 1666.7 Hz)
    nfft: int = 1 << 15                   # zero-padded FFT length for the residual spectrum
    f1_range: tuple = (45.0, 55.0)        # search range of the supply frequency, Hz
    fr_grid: tuple = (22.5, 24.99, 0.02)  # rotor-frequency search grid (start, stop, step), Hz
    pole_pairs: int = 2
    bearing_factors: dict = field(default_factory=lambda: {'FTF': 0.3805, '2BSF': 3.936, 'BPFO': 3.042, 'BPFI': 4.9575})
    line_tol_hz: float = 0.25             # a line level is the maximum of R within +-0.25 Hz
    floor_halfwidth_hz: float = 5.0       # the local floor is the median of R within +-5 Hz
    supply_hz: float = 50.0               # sixth global descriptor (nominal supply frequency)


DATASET_A = MotorConfig()


class _Grid:
    """Frequency grids and window for one configuration (computed once)."""
    def __init__(self, cfg):
        self.f = np.fft.rfftfreq(cfg.nfft, 1 / cfg.fs)
        self.w = np.hanning(cfg.view_len)
        self.t = np.arange(cfg.view_len) / cfg.fs
        self.fq = np.fft.rfftfreq(cfg.view_len, 1 / cfg.fs)
        self.g = np.linspace(0, 500, 800, endpoint=False)


_GRIDS = {}


def _grid(cfg):
    key = (cfg.fs, cfg.view_len, cfg.nfft)
    if key not in _GRIDS:
        _GRIDS[key] = _Grid(cfg)
    return _GRIDS[key]


def analyse_view(x, cfg=DATASET_A):
    """Graph features of one view.

    Returns (nodes, a1, f1, fr, s): nodes is a (19, 8) array in the order of pigt.graph.NODE_NAMES; a1 is the fitted
    fundamental amplitude (the operating-point variable of Eq. (15)), f1 the supply frequency, fr the rotor
    frequency and s the slip."""
    G = _grid(cfg); f, w, t = G.f, G.w, G.t; FS = cfg.fs
    x = np.asarray(x, float); x = x - x.mean()
    P0 = np.abs(np.fft.rfft(x * w, cfg.nfft))
    f1 = f[np.argmax(P0 * ((f > cfg.f1_range[0]) & (f < cfg.f1_range[1])))]
    cols = []
    for h in HARMONICS:
        cols += [np.cos(2 * np.pi * h * f1 * t), np.sin(2 * np.pi * h * f1 * t)]
    A = np.stack(cols, 1); c, *_ = np.linalg.lstsq(A, x, rcond=None)
    amp = np.hypot(c[0::2], c[1::2]); r = x - A @ c
    R = 10 * np.log10(np.abs(np.fft.rfft(r * w, cfg.nfft)) ** 2 / (amp[0] * w.sum() / 2) ** 2 + 1e-18)   # Eq. (14)

    def lv(q, tol=cfg.line_tol_hz):          # line level R_+-(q)
        return R[np.abs(f - abs(q)) <= tol].max() if abs(q) < FS / 2 - 1 else -120.0

    def fl(q):                               # local floor
        return np.median(R[np.abs(f - abs(q)) <= cfg.floor_halfwidth_hz]) if abs(q) < FS / 2 - 6 else -120.0

    cand = np.arange(*cfg.fr_grid)
    fr = cand[int(np.argmax([lv(f1 - q) + lv(f1 + q) for q in cand]))]
    s = 1 - cfg.pole_pairs * fr / f1
    nodes = []
    for i, h in enumerate(HARMONICS):                                      # harmonic nodes
        hf = h * f1; a = 0.0 if h == 1 else 20 * np.log10(amp[i] / amp[0])
        nodes.append([a, lv(hf - 2 * s * f1), lv(hf + 2 * s * f1), lv(hf - fr), lv(hf + fr), fl(hf),
                      lv(hf - 2 * s * f1) - fl(hf), lv(hf + 2 * s * f1) - fl(hf)])
    nodes.append([lv((1 - 2 * s) * f1), lv((1 + 2 * s) * f1), lv((1 - 4 * s) * f1), lv((1 + 4 * s) * f1),       # rotor
                  lv((1 - 2 * s) * f1) - fl(f1), lv((1 + 2 * s) * f1) - fl(f1), 100 * s, fr / 25])
    nodes.append([lv(f1 - fr), lv(f1 + fr), lv(f1 - 2 * fr), lv(f1 + 2 * fr), lv(3 * f1 - fr), lv(3 * f1 + fr),  # mechanical
                  lv(fr), lv(2 * fr)])
    for k, cf in cfg.bearing_factors.items():                              # bearing nodes
        fd = cf * fr
        nodes.append([lv(f1 - fd), lv(f1 + fd), lv(f1 - 2 * fd), lv(f1 + 2 * fd), lv(3 * f1 - fd), lv(3 * f1 + fd),
                      lv(f1 - fd) - fl(f1 - fd), lv(f1 + fd) - fl(f1 + fd)])
    for lo, hi in BANDS_HZ:                                                # residual band nodes
        b = R[(f >= lo) & (f < hi)]; lin = 10 ** (b / 10)
        nodes.append([np.median(b), np.percentile(b, 90), b.max(), 10 * np.log10(np.exp(np.mean(np.log(lin))) / lin.mean()),
                      b.std(), kurtosis(lin), np.mean(b), np.percentile(b, 10)])
    return np.array(nodes, np.float32), amp[0], f1, fr, s


def global_descriptors(x, cfg=DATASET_A):
    """106 inputs of the feature branch: six waveform statistics and 100 log band energies of 0-500 Hz."""
    G = _grid(cfg); w = G.w
    x = np.asarray(x, float); x = x - x.mean()
    P = np.abs(np.fft.rfft(x * w)) ** 2
    Pg = np.interp(G.g, G.fq, P)
    st = [x.std() / (np.sqrt(P.max()) * 2 / w.sum() + 1e-12), kurtosis(x), skew(x), np.abs(x).max() / (x.std() + 1e-12),
          np.mean(np.abs(np.diff(x))) / (x.std() + 1e-12), cfg.supply_hz]
    be = 10 * np.log10(np.add.reduceat(Pg, np.arange(0, 800, 8)) / P.sum() + 1e-14)
    return np.concatenate([st, be]).astype(np.float32)


def view_offsets(n_samples, n_views, cfg=DATASET_A):
    """Start indices of n_views overlapping views spread evenly over a record."""
    return np.linspace(0, n_samples - cfg.view_len, n_views).astype(int)


def record_features(x, n_views=9, cfg=DATASET_A):
    """Features of one record: G (V, 19, 8) graph features, OP (V, 4) = [a1, f1, fr, s], H (V, 106)."""
    x = np.asarray(x, float)
    if len(x) < cfg.view_len:
        raise ValueError(f'record has {len(x)} samples, a view needs {cfg.view_len}')
    G = np.zeros((n_views, 19, 8), np.float32); OP = np.zeros((n_views, 4), np.float32); H = np.zeros((n_views, 106), np.float32)
    for v, o in enumerate(view_offsets(len(x), n_views, cfg)):
        seg = x[o:o + cfg.view_len]
        G[v], a1, f1, fr, s = analyse_view(seg, cfg); OP[v] = [a1, f1, fr, s]; H[v] = global_descriptors(seg, cfg)
    return G, OP, H
