#!/bin/bash
#SBATCH --job-name=n32_four
#SBATCH --account=<your-account>   # site-specific: set your own account and partition (CPU only, no GPU)
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@300        # 5 min before the limit: ask the script to checkpoint and exit (code 75)
#SBATCH --output=n32_four_%j.out
# The run is resumable: re-submit the same command and it continues from <out>/checkpoint.jsonl.
python src/n32_benchmark4.py \
  --data CIC=data/cic_mid.parquet UNSW=data/unsw_mid.parquet TON=data_four/ton_mid.parquet BOT=data_four/bot_mid.parquet \
  --out results --seeds 10 --nmax 100000 --methods iforest,pca,knn,ocsvm,lof,ae --pre std_src,std_tgt_unlabeled,quantile_src
