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

## Digital twin (`digital_twin/`)

Features of the coupled-circuit digital twin of the same motor (Section II of the paper), computed with
`scripts/extract_dt_features.py` from the 50-Hz DT runs: six conditions x 23 loads = 138 runs of 10 s at 5 kHz,
each of the three phases treated as a separate record (414 records, 69 per class), decimated to 1666.7 Hz and cut
into nine views like the measurements. The stored DT currents are quantised to 32 amplitude levels.

| File | Content |
|---|---|
| `digital_twin/features_9views.npz` | `G` (414, 9, 19, 8), `OP` (414, 9, 4), `H` (414, 9, 106), as for Dataset A |
| `digital_twin/meta.csv` | `cls`, `load` (kW, 0 = no load), `phase` (0 = R, 1 = Y, 2 = B) |

These rows enter PI-GT only through DT-measurement fusion (`configs/pigt_dataset_a_dt.yaml`). The DT simulator
and its raw outputs are not part of this repository.

## Public datasets used in the paper

* Dataset B: Paderborn University bearing dataset (KAt-DataCenter), C. Lessmeier et al., PHME 2016,
  <https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter> (CC BY-NC 4.0).
* Dataset C: A. E. Treml et al., "Experimental database for detecting and diagnosing rotor broken bar in a
  three-phase induction motor," IEEE DataPort, 2020, doi:10.21227/fmnm-bn95.

They are not redistributed here. To run PI-GT on them or on your own recordings:

1. Download the data from the sources above and read each stator-current record into a 1-D array (one phase).
2. Set the motor in a YAML file like `configs/motor_example_60hz.yaml` (sampling rate after resampling, search
   ranges of the supply and rotor frequencies, pole pairs, bearing defect-frequency factors) and, for a supply
   other than 50 Hz, `F1_NOMINAL` in `pigt/graph.py`.
3. Extract features with `pigt.features.record_features(x, n_views=9, cfg=motor_config('your.yaml'))` for every
   record and save `G`, `OP`, `H` (stacked over records) to an `.npz` file, with a `meta.csv` holding `cls` (healthy,
   brb, ber, inner, outer, ball) and `load` for every record.
4. Run `scripts/run_pigt.py --features your.npz --meta your_meta.csv --out results/your.jsonl` and score it with
   `scripts/score.py --meta your_meta.csv results/your.jsonl`. The `load5` split puts every fifth load level in
   each test fold, so the `load` column should hold integer load levels.
