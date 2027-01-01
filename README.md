# Cross-network transfer benchmark for unsupervised intrusion detectors (four NetFlow-v3 datasets)

Code and result tables for the manuscript "Unsupervised Anomaly Detectors under Cross-Network Transfer: A Controlled Benchmark and Evaluation-Protocol Audit on Four NetFlow Datasets" (under preparation).

## What it does
Six unsupervised detectors (Isolation Forest, PCA reconstruction error, kNN distance, one-class SVM, LOF, autoencoder) are fitted on benign traffic of a source network and scored on a target network, in all 12 directions among CIC-IDS-2018, UNSW-NB15, ToN-IoT and BoT-IoT (NetFlow-v3), with three preprocessing variants and 10 seeds (2,160 runs). Thresholds come from source validation data only (p90, p95, p99, mean+3SD). A target-label oracle threshold (maximum Youden index, not F1-optimal) is computed only to audit label-based tuning. CPU only.

## Data (not included)
NetFlow-v3 files (Luay et al., arXiv:2503.04404; https://staff.itee.uq.edu.au/marius/NIDS_datasets/). The data are distributed under a non-commercial licence; do not redistribute them, download them from the source and check the licence. Record version, download date and SHA-256 of each file before release: [TODO].
- `src/make_subsets.py` (CIC-IDS-2018, UNSW-NB15) and `src/prep_ext.py` (ToN-IoT, BoT-IoT) build the ~1.5M-flow subsets: stratified by attack class (benign counted as one class), floor 2000 rows per class, seed 42, 47 common numeric features, inf/NaN set to 0, timestamps, addresses, ports and attack type dropped.
- `prep_ext.py` expects the ToN/BoT CSV paths (`data_ext/...`) and `data/cic_mid.parquet` as it was used on the cluster; edit the paths for your layout.
- md5 of the CIC and UNSW subsets used for the earlier two-dataset run: `cic_mid.parquet` 4b0580204e56374cbbeee91d480e0d08, `unsw_mid.parquet` 7e73e3c5b5007caf9c6fcfc3271fc6f3. Checksums of the ToN and BoT subsets: [TODO].
- Subset facts: BoT-IoT subset has 4,605 benign flows and a 99.7% attack share in test draws; this is a limitation (see manuscript).

## Run
```
pip install -r requirements.txt
python src/n32_benchmark4.py --data CIC=data/cic_mid.parquet UNSW=data/unsw_mid.parquet TON=data_four/ton_mid.parquet BOT=data_four/bot_mid.parquet \
  --out results --seeds 10 --nmax 100000 --methods iforest,pca,knn,ocsvm,lof,ae --pre std_src,std_tgt_unlabeled,quantile_src
python scripts/make_figures.py results
python scripts/make_tables.py results
```
The run is resumable (`<out>/checkpoint.jsonl`); on Slurm use `run_benchmark.sbatch` (set account/partition). Exit code 75 means it stopped after a checkpoint on SIGUSR1/SIGTERM.

## Results included
`results/summary.csv` (216 rows: mean, SD, bootstrap 95% CI of AUROC; F1 gaps; observed FPR per threshold rule; fit time), `rank_stability.csv` (Kendall tau and winner changes between preprocessing variants), `preprocessing_tests.csv` (paired Wilcoxon), `config.json`. The per-seed table (`per_seed.csv`, 2,160 rows) and checkpoint are [TODO: add from the cluster run].

## Notes
- `src/n32_benchmark4.py` is the script that produced the reported results (job 7912, 2160/2160 runs). Comments are in Indonesian. The copy here was re-typed from the cluster file and differs only in whitespace runs inside comments and one aligned assignment (cluster file SHA-256 3a87dbe369453450e229f4ce549febe4bd4081fd2ddb73649a217c0b51c359b9, 10,050 bytes) [TODO: replace by a byte-exact copy before release].
- The cross-direction rank correlation code is disabled (`if False`) in this version.
- Environment: see `requirements.txt` (recorded versions; confirm they match the four-dataset run).

## Citation and licence
See `CITATION.cff` and `LICENSE` (MIT proposed; the author decides).
