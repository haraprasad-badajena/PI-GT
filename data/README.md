# Data

## Dataset A (this work)

22-kW, 415-V, 40-A, four-pole, delta-connected ABB squirrel-cage induction motor (28 rotor bars, bearings
6309/6310, rated 1460 r/min), fed at 50 Hz through an ABB drive and loaded by a 24-kW separately excited dc
generator. One phase current was measured with a clamp-on Hall-effect probe (Fluke i1010) and a digital storage
oscilloscope at 10 kHz for 5 s. Six conditions, each recorded at 23 loads (0-22 kW in 1-kW steps): healthy,
broken rotor bar (BRB), broken end ring (BER), and inner-raceway, outer-raceway and rolling-element bearing defects
(Section IV-A and Fig. 5 of the paper). 138 records.

Preprocessing (`scripts/prepare_dataset_a.py`): longest run of valid samples, requantisation to the 8.04-mV grid of
the healthy records (taken on another oscilloscope channel), FIR low-pass and decimation by 6 to fs = 1666.7 Hz.

| File | Content |
|---|---|
| `dataset_a/meta.csv` | one row per record: `record`, `cls`, `load` (kW), oscilloscope `file` and `dso_channel`, `samples_10kHz` kept |
| `dataset_a/features_9views.npz` | `G` (138, 9, 19, 8) graph features of 9 views per record, node order of `pigt/graph.py`; `OP` (138, 9, 4) operating point [a1, f1, fr, s] = fitted fundamental amplitude, supply frequency (Hz), rotor frequency (Hz), slip; `H` (138, 9, 106) global descriptors of the feature branch |
| `dataset_a/noisy/features_9views_snr{40,30,20,10}.npz` | the same arrays computed after adding white Gaussian noise at 40, 30, 20 and 10 dB SNR (`scripts/make_noisy_features.py`) |
| `dataset_a/recording_quality.csv` | per record: valid duration, supply frequency, fundamental amplitude, quantisation step and noise-floor levels before preprocessing |

All graph features are levels in dB relative to the fitted fundamental (gain-invariant); the rotor node also holds
100 s and fr/25. The raw current recordings are not included.

## Public datasets used in the paper

* Dataset B: Paderborn University bearing dataset (KAt-DataCenter), C. Lessmeier et al., PHME 2016,
  <https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter> (CC BY-NC 4.0).
* Dataset C: A. E. Treml et al., "Experimental database for detecting and diagnosing rotor broken bar in a
  three-phase induction motor," IEEE DataPort, 2020, doi:10.21227/fmnm-bn95.

They are not redistributed here; download them from the sources above.
