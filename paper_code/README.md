# Research code as run for the paper

These are the scripts that produced the logs in `results/dataset_a/`, kept unchanged except for the raw-data path
in `data_preparation/load_dso.py`. For new work use the `pigt` package and `scripts/` at the top of the
repository, which implement the same method with the same order of random draws (they reproduce the logged PI-GT
predictions exactly) and without hard-coded paths.

The scripts expect the layout of the original workspace: `methods.py` in `/home/claude/w2`, everything else and
the feature files in `/home/claude/w3`. To run them elsewhere, replace these two paths, for example
`sed -i 's#/home/claude/w2#'$PWD'#; s#/home/claude/w3#'$PWD'#' *.py`, and copy
`data/dataset_a/features_9views.npz` to `dso_feats9.npz` and `data/dataset_a/meta.csv` to `dso_meta.csv`.
With that layout, `NT=1 python run_ext.py --methods pigt5 --seeds 0 --split load5` reproduces the PI-GT predictions
of `res_ext_pigt.jsonl` (checked on seed 0).

| File | Role |
|---|---|
| `methods.py` | graph-transformer layer and PI-GT model (`GTLayer`, `PIGT2`), feature-branch MLP (`DANN`), and the reimplementations of Plavos et al., GNN-ASE and Zhang et al. |
| `run_dso.py` | PI-GT training loop (`PIGT4`: group-first output; supervised contrastive loss), physics graph, operating-point residual; ablation runs (`res_abl.jsonl`) |
| `run_ext.py` | full benchmark: PI-GT (`pigt5`), DT fusion (`pigt5dt`), the 14 compared methods, GNN backbones, protocols, noise (`res_ext_*.jsonl`) |
| `methods_gnn.py` | MRF-GCN, DAGCN, ChebNet-GAT, Res-GCN, MM-HCAN and the GNN backbones on the physics graph |
| `methods_gan.py` | ACGAN, cWGAN-GP, few-shot GAN, CycleGAN and the classifiers they feed |
| `score_ext.py`, `make_tables_ext.py`, `wrap_tables.py` | scores and LaTeX table rows |
| `feat_noise.py`, `fig_noise.py` | noisy test copies and the noise figure |
| `audit_dso.py`, `fig_audit.py` | signature verification of measured and DT records (`audit_dso.csv`, Fig. 6) |
| `run_transfer.py`, `dt_feat.py`, `dt_feat9.py`, `dt_spec9.py` | DT feature extraction and training on DT records (need the DT simulations, not included) |
| `data_preparation/` | `load_dso.py` -> `prep_dso.py` -> `harmonise.py` -> `dso_feat.py` (`NVIEW=9`): raw oscilloscope exports to the feature file |

`data_preparation/dso_feat.py` is the feature extractor without the block that built the DT healthy reference used
by the method of Chen et al. (it needs the DT simulations); the graph features, operating points and global
descriptors it writes are identical to those of the paper. The compared methods are reimplementations from the
published descriptions, not the authors' code; the adaptations to one phase current are listed in the headers of
these files and in the supplementary material.
