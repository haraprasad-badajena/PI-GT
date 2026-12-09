# Run logs of the paper (Dataset A)

Each `.jsonl` line is one test fold of one seed: `method`, `split` (`load5`: interleaved leave-loads-out;
`extrap_lh`/`extrap_hl`: load extrapolation; `fewN`: N training records per class; suffix `_naug`: noise-aware
training), `snr` (`clean` or the test SNR in dB), `seed`, `fold`, `te` (test record indices, rows of
`data/dataset_a/meta.csv`) and `pred` (predicted class, 0 healthy, 1 BRB, 2 BER, 3 inner, 4 outer, 5 ball).
`res_abl.jsonl` and `res_transfer.jsonl` carry an `ablation` field instead of `split` and `snr`.

| File | Methods |
|---|---|
| `res_ext_pigt.jsonl` | PI-GT (`pigt5`), clean and noisy test sets |
| `res_ext_pigtdt.jsonl` | PI-GT with DT-measurement fusion (`pigt5dt`) |
| `res_ext_b.jsonl` | Chen, Ji, Zhang, Plavos, GNN-ASE, MRF-GCN, DAGCN, ChebNet-GAT; GCN, ChebNet, GAT, GIN, GraphSAGE on the physics graph (`bb_*`); graph transformer only (`gt1`) |
| `res_ext_c.jsonl` | Res-GCN and MM-HCAN (one seed) |
| `res_ext_gan.jsonl` | ACGAN, cWGAN-GP, few-shot GAN, CycleGAN (DT to measured) |
| `res_ext_naug.jsonl` | noise-aware training |
| `res_ext_proto.jsonl` | load extrapolation, few-shot training, PI-GT without the operating-point residual (`pigt5nr`) |
| `res_abl.jsonl` | ablation of Fig. 8 (`P0_graph` ... `P5_mlp`, `MLP_only`) |
| `res_transfer.jsonl` | graph transformer trained on DT records only, measured only, and fused (Table III) |
| `audit_dso.csv` | signature verification: median change of each signature relative to the healthy record at the same load, sign consistency and Bonferroni-corrected Wilcoxon p value, measured (`real`) and DT (`dt`) |
| `dt_runs_meta.csv` | class, load and phase of the DT runs |
| `scores_per_seed.csv`, `summary.txt` | output of `python scripts/score.py results/dataset_a/*.jsonl --per-seed ...` |
| `ablation_all_tasks.csv` | Table S-VI of the supplementary material |
