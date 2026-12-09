# PI-GT: Digital-Twin-Assisted Physics-Informed Graph Transformer for Induction-Motor Fault Diagnosis

Code, processed data and run logs for the article

> H. Badajena, R. Nutenki, B. Chakraborty, M. Jenamani, A. Routray, and T. P. Yuvaraj, "Digital-Twin-Assisted
> Physics-Informed Graph Transformer for Multi-Fault Diagnosis of Induction Motors Under Unseen Loads,"
> submitted to *IEEE Transactions on Industry Applications*.

PI-GT diagnoses six conditions of an induction motor (healthy, broken rotor bar, broken end ring, inner-race,
outer-race and rolling-element bearing faults) from **one stator current** at **loads not seen in training**.
Its graph nodes sit at the fault-signature frequencies of motor current signature analysis (MCSA), placed from the
estimated slip and verified on a coupled-circuit digital twin (DT) of the test motor; the signature levels are
learned from measured current.

![PI-GT architecture](docs/architecture.png)

*(a) Spectral front end: least-squares harmonic fit and residual spectrum R(f). (b) 19-node physics graph with 43
fixed edges and the operating-point residual. (c) Graph transformer whose attention is restricted to physically
related nodes. (d) Attention pooling, group-first decision, feature branch and averaging over views and members.*

## Contents

| Part of the method | Where |
|---|---|
| Physics-based features and fault-signature frequencies | `pigt/features.py`, `pigt/signatures.py`, `scripts/signature_table.py` |
| Digital twin: features of the DT runs and DT-measurement fusion | `scripts/extract_dt_features.py`, `data/digital_twin/`, `configs/pigt_dataset_a_dt.yaml` |
| Graph construction (19 nodes, 43 edges, attention mask) | `pigt/graph.py`, [`docs/graph_construction.md`](docs/graph_construction.md) |
| Graph-transformer architecture | `pigt/model.py` |
| Training and testing under the protocols of the paper | `pigt/train.py`, `scripts/run_pigt.py` |
| Fault-classification pipeline for new recordings | `pigt/pipeline.py`, `scripts/train_final.py`, `scripts/classify.py` |
| Evaluation metrics and plotting | `pigt/metrics.py`, `scripts/score.py`, `scripts/plot_results.py`, `figures/` |
| Data and download instructions | `data/README.md` |
| Configuration and reproducibility | `configs/*.yaml`, [Reproducing the paper](#reproducing-the-paper), `results/dataset_a/` |

```
pigt/          features.py  signatures.py  graph.py  model.py  train.py  pipeline.py  metrics.py  config.py
scripts/       run_pigt.py  score.py  plot_results.py  train_final.py  classify.py  signature_table.py
               prepare_dataset_a.py  extract_dt_features.py  make_noisy_features.py  demo_synthetic.py
configs/       pigt_dataset_a.yaml  pigt_dataset_a_dt.yaml  pigt_noise.yaml  motor_dataset_a.yaml  motor_example_60hz.yaml
data/          dataset_a/ (features of 138 records, metadata, noisy copies)   digital_twin/ (features of 414 DT records)
results/       dataset_a/ (run logs behind every Dataset A number of the paper, scores per seed)
figures/       confusion matrix, per-class recall, noise robustness and ablation drawn from the logs
paper_code/    the research scripts as they were run for the paper, including the 14 compared methods
docs/          architecture.png, graph_construction.md
```

## Installation

Python 3.9 or later.

```bash
git clone https://github.com/haraprasad-badajena/PI-GT.git
cd PI-GT
pip install -r requirements.txt
```

PyTorch on the CPU is enough; a run of the full protocol takes about 75 min on one CPU thread.
`torch_geometric` is needed only for the comparison methods in `paper_code/`.

## Quick start

```bash
# smoke test on synthetic currents (about 1 min, no data needed)
python scripts/demo_synthetic.py

# fault-signature frequencies of an operating point (Eqs. (10)-(12))
python scripts/signature_table.py --f1 50 --speed 1460

# PI-GT on Dataset A, seed 0, first fold of the interleaved protocol (about 5 min on one CPU thread)
python scripts/run_pigt.py --config configs/pigt_dataset_a.yaml --seeds 0 --folds 0 --out results/check.jsonl

# the full protocol of the paper (5 folds x 3 seeds, 3 members each; about 75 min on one thread)
python scripts/run_pigt.py --config configs/pigt_dataset_a.yaml --out results/pigt.jsonl
python scripts/score.py results/pigt.jsonl

# with digital-twin/measurement fusion, and the noise test
python scripts/run_pigt.py --config configs/pigt_dataset_a_dt.yaml --out results/pigt_dt.jsonl
python scripts/run_pigt.py --config configs/pigt_noise.yaml --out results/noise.jsonl

# figures from the logs of the paper (into figures/)
python scripts/plot_results.py all

# train once on all records and classify a new recording (one phase current, here sampled at 10 kHz)
python scripts/train_final.py --out models/pigt_dataset_a.pt
python scripts/classify.py --model models/pigt_dataset_a.pt --fs 10000 my_recording.csv
```

Every option of a config file can be overridden on the command line; `run_pigt.py --help` lists the protocols
(`--split load5 | extrap_lh | extrap_hl | fewN`), the ablation switches (`--no-residual`, `--no-group`,
`--no-supcon`, `--no-feature-branch`, `--members`) and all hyperparameters.

## Reproducing the paper

Every Dataset A number of the paper can be recomputed from the logs in `results/dataset_a/`:

```bash
python scripts/score.py results/dataset_a/*.jsonl
```

| Paper item | Log |
|---|---|
| Table IV, PI-GT and the 14 published methods | `res_ext_pigt.jsonl`, `res_ext_pigtdt.jsonl`, `res_ext_b.jsonl`, `res_ext_c.jsonl`, `res_ext_gan.jsonl` |
| Fig. 8 and Table S-VI, ablation | `res_abl.jsonl`, `res_ext_b.jsonl` (`gt1`, `bb_*`), `res_ext_proto.jsonl` (`pigt5nr`) |
| Table V, load extrapolation and few-shot training | `res_ext_proto.jsonl` |
| Fig. 9, noise robustness | `res_ext_pigt.jsonl` (clean-trained), `res_ext_naug.jsonl` (noise-aware) |
| Table III (lower part), training on DT records | `res_transfer.jsonl` |
| Fig. 6 and Table III (upper part), signature verification | `audit_dso.csv` |

`python scripts/plot_results.py all` draws the confusion matrix, per-class recall, noise curves and ablation of
these logs into `figures/`.

Main results on Dataset A (interleaved leave-loads-out protocol, mean over three seeds, %):

| Method | T1 | T2 | T3 | T4 (macro-F1) | Accuracy |
|---|---|---|---|---|---|
| PI-GT | 97.8 | 97.8 | 95.1 | 82.3 ± 3.6 | 82.9 |
| PI-GT + DT fusion | 98.2 | 98.4 | 93.8 | 83.5 ± 1.3 | 83.8 |
| Graph transformer only (one model, no feature branch) | 99.2 | 98.7 | 87.8 | 77.4 ± 4.0 | 78.0 |
| Best published method (MM-HCAN, one seed) | 90.6 | 92.4 | 76.3 | 60.8 | 60.9 |

T1: rotor-fault diagnosis (none, BRB, BER); T2: rotor-fault detection; T3: fault group (healthy, rotor, bearing);
T1-T3 are balanced accuracies. The logs also hold the limits discussed in the paper: under load extrapolation
(train 0-11 kW, test 12-22 kW) PI-GT reaches 31.7% macro-F1, and the clean-trained model falls to 17.3% at 30 dB
SNR (78.3% with noise-aware training).

**Reproducibility checks.** With this code (PyTorch 2.15, CPU, one thread):

* `scripts/run_pigt.py --seeds 0` gives predictions identical to the logged run in `res_ext_pigt.jsonl` for all
  138 records (five folds), and with `--noisy` also identical predictions at 40, 30, 20 and 10 dB (fold 0 checked);
* the same run driven by `--config configs/pigt_dataset_a.yaml` gives the same predictions (seed 0, fold 0 checked);
* DT-measurement fusion (`--dt data/digital_twin/features_9views.npz`), using the DT features produced by
  `scripts/extract_dt_features.py`, gives predictions identical to `res_ext_pigtdt.jsonl` (seed 0, fold 0 checked);
* `scripts/prepare_dataset_a.py` applied to the raw recordings reproduces `data/dataset_a/features_9views.npz`
  bit for bit;
* noise-aware training (`--noise-aware`) agrees exactly with the archived scripts in `paper_code/`, but both differ
  slightly from `res_ext_naug.jsonl`, which was logged with an earlier revision of the research code (seed 0,
  fold 0: 29, 30, 28, 26 and 21 of 30 records identical for clean, 40, 30, 20 and 10 dB).

Other hardware or library versions can change the last digits of floating-point sums, and with them individual
predictions.

## Data

**Dataset A** (this work): 22-kW, 415-V, four-pole ABB induction motor loaded by a dc generator; one phase current
recorded with a clamp-on Hall-effect probe and an oscilloscope at 10 kHz for 5 s; six conditions at 23 loads
(0-22 kW in 1-kW steps), 138 records. `data/dataset_a/` contains the features used by PI-GT (graph features,
operating point and global descriptors of nine views per record), the record list and the quantisation table used
in preprocessing; `data/README.md` describes the arrays. The raw current recordings are not included in this
repository.

**Digital twin.** `data/digital_twin/` holds the features of the 50-Hz runs of the coupled-circuit DT of the
test motor (138 runs, three phases each, 414 records), extracted with `scripts/extract_dt_features.py`; they
reproduce the DT-measurement fusion of the paper. The DT simulator itself and its raw outputs are not part of this
repository.

**Public benchmarks** used in the paper: Paderborn bearing dataset (Dataset B,
<https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter>) and the broken-rotor-bar database of
Treml *et al.* (Dataset C, IEEE DataPort, doi:10.21227/fmnm-bn95). They are not redistributed; `data/README.md`
gives the steps to run PI-GT on them or on your own recordings.

## Using PI-GT on another machine

Everything that is specific to the motor sits in `pigt.features.MotorConfig` (sampling rate, view length, the search
ranges of the supply and rotor frequencies, pole pairs, bearing defect-frequency factors, nominal supply frequency)
and, for the graph, in `F1_NOMINAL` of `pigt/graph.py`, which decides the band each harmonic node is linked to.
The defaults are those of Dataset A (50 Hz, four poles, currents resampled to 1666.7 Hz, bearings 6309/6310).
For example, for a four-pole 60-Hz motor sampled at 2 kHz (set `F1_NOMINAL = 60.0` in `pigt/graph.py` first):

```python
import numpy as np
from pigt.features import MotorConfig, record_features
from pigt.train import fit_predict

cfg = MotorConfig(fs=2000.0, f1_range=(55.0, 65.0), fr_grid=(28.0, 29.99, 0.02), pole_pairs=2, supply_hz=60.0,
                  bearing_factors={'FTF': 0.40, '2BSF': 4.70, 'BPFO': 3.58, 'BPFI': 5.42})   # factors of your bearing
feats = [record_features(x, n_views=9, cfg=cfg) for x in records]      # records: 1-D current arrays, >= 4096 samples
G, OP, H = map(np.stack, zip(*feats))
pred = fit_predict(G, OP, H, y, train_idx, test_idx, seed=0)           # y: 0 healthy, 1 BRB, 2 BER, 3 inner, 4 outer, 5 ball
```

The residual-spectrum bands of the graph end at 650 Hz, so the sampling rate must be at least 1.4 kHz. The
six-class head and the three fault groups (`pigt.model.GROUPS`) follow the paper; other class sets need the
`n_classes` and `groups` arguments of `PIGT`.

## Citation

If you use this code or data, please cite the article above (the entry will be updated on publication) and the
conference paper that introduced the digital twin:

```bibtex
@article{badajena2026pigt,
  author  = {Badajena, Haraprasad and Nutenki, Ratnakar and Chakraborty, Bivash and Jenamani, Mamata and
             Routray, Aurobinda and Yuvaraj, T. P.},
  title   = {Digital-Twin-Assisted Physics-Informed Graph Transformer for Multi-Fault Diagnosis of
             Induction Motors Under Unseen Loads},
  journal = {IEEE Transactions on Industry Applications},
  note    = {submitted},
  year    = {2026}
}

@inproceedings{badajena2025icpee,
  author    = {Badajena, Haraprasad and Nutenki, Ratnakar and Chakraborty, Bivash and Jenamani, Mamata and
               Routray, Aurobinda and Yuvaraj, T. P.},
  title     = {A Physics-Informed Digital Twin for Induction Motor Fault Modeling and Validation},
  booktitle = {Proc. Int. Conf. Power Electronics and Energy (ICPEE)},
  pages     = {1--6},
  year      = {2025},
  doi       = {10.1109/ICPEE65973.2025.11410948}
}
```

## Licence and acknowledgment

Code under the MIT licence (see `LICENSE`). This work was sponsored by GAIL (India) Limited through the Sponsored
Research and Industrial Consultancy (SRIC), IIT Kharagpur.

Contact: Haraprasad Badajena, Department of Electrical Engineering, IIT Kharagpur (haraprasadbadajena@gmail.com).
