# Graph construction

PI-GT represents every 2.46-s view of one stator current as a graph whose 19 nodes sit at the frequencies where
the faults of an induction motor appear in motor current signature analysis (MCSA). The graph is the same for
every record and every class: it is fixed by the physics of the machine, not learned from labels.

## 1. Spectral front end (`pigt/features.py`)

1. **Supply frequency.** f1 is the peak of the Hann-windowed, zero-padded spectrum between 45 and 55 Hz.
2. **Harmonic fit.** The odd harmonics h f1 (h = 1, 3, ..., 13) are fitted by least squares,
   x(t) = sum_h (a_h cos 2 pi h f1 t + b_h sin 2 pi h f1 t) + r(t), giving the amplitudes A_h and the residual r(t).
3. **Residual spectrum.** R(f) is the spectrum of r(t) in dB relative to the fundamental, Eq. (14). Because the fit
   is linear, a sensor gain scales A_h and r alike, so R(f) and every graph feature are gain-invariant.
4. **Rotor frequency and slip.** fr is the frequency in the search grid (22.5-25 Hz for Dataset A) that maximises
   R(f1 - fr) + R(f1 + fr); the slip is s = 1 - p fr / f1.
5. **Line levels.** A line level R+-(q) is the maximum of R within +-0.25 Hz of q; the local floor is the median
   of R within +-5 Hz.

## 2. Nodes and features (Table I of the paper)

| Type | Nodes | Eight features per node |
|---|---|---|
| Harmonic | 7 (h = 1, 3, ..., 13) | 20 log10(A_h / A_1); R(h f1 -+ 2 s f1); R(h f1 -+ fr); floor at h f1; two sideband-to-floor ratios |
| Rotor | 1 | R((1 -+ 2s) f1); R((1 -+ 4s) f1); two sideband-to-floor ratios; 100 s; fr / 25 |
| Mechanical | 1 | R(f1 -+ fr); R(f1 -+ 2 fr); R(3 f1 -+ fr); R(fr); R(2 fr) |
| Bearing | 4 (FTF, 2 BSF, BPFO, BPFI) | R(f1 -+ fv); R(f1 -+ 2 fv); R(3 f1 -+ fv); two line-to-floor ratios, with fv = factor x fr |
| Band | 6 (2-50, 50-100, 100-200, 200-350, 350-500, 500-650 Hz) | median, 90th percentile, maximum, flatness, spread, kurtosis, mean and 10th percentile of R in the band |

The signature frequencies come from Eqs. (10)-(12) of the paper; `pigt/signatures.py` implements them and
`python scripts/signature_table.py --f1 50 --speed 1460` prints them for an operating point.

## 3. Edges (`pigt/graph.py`)

43 undirected edges, fixed for every record:

* consecutive harmonics (h1-h3, h3-h5, ..., h11-h13);
* the fundamental with the rotor, mechanical and four bearing nodes;
* rotor with mechanical;
* the four bearing nodes with each other;
* neighbouring bands;
* each harmonic with the band that contains it (h f1 for the nominal supply frequency, `F1_NOMINAL`);
* the bearing nodes with the three lowest bands (bearing lines lie below 200 Hz);
* the mechanical node with the lowest band.

`ADJ` holds the edge weights W_ij (1 on an edge) used in the attention score, Eq. (18); `MASK` holds the
admissible pairs of the masked attention, Eq. (17): the graph neighbours of a node and the node itself. Attention
between physically unrelated quantities is therefore not possible, which matters with about 20 training loads.

## 4. Operating-point residual (`pigt/train.py`, Eq. (15))

The level of most lines changes with load as well as with faults. For every node feature, a quadratic trend
beta0 + beta1 a + beta2 a^2 in the fitted fundamental amplitude a is fitted on the healthy records of the training
fold, and each node receives its eight features together with their departures from that trend (16 inputs). All
inputs are standardised with training-fold statistics only; no test record or label is used.

## 5. From graph to decision (`pigt/model.py`)

Type-specific two-layer encoders (GELU) map the 16 inputs of a node to d = 64; a learned node embedding is added;
three graph-transformer layers with four heads apply the masked attention with the learned edge scale
(initialised at zero), post-layer-norm residual blocks and a feed-forward block of width 128; attention pooling
gives the record embedding z; a group head (healthy, rotor, bearing) and a within-group class head give
log p(c | z) = log p(g(c) | z) + log p(c | g(c), z), Eq. (22). An MLP on 106 global descriptors adds its
log-probabilities, and the decision averages over nine views and three ensemble members, Eq. (25).
