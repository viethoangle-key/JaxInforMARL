#!/usr/bin/env bash
# Run once from the repository root after checking the paths below.
# Expected output/benchmark/v283, output/{logs,gifs,wandb}/v283
# and output/compare-versions/v253-v283. Keep all original logs and GIFs.
set -eu
cd output

# Keep incomplete runs and leftover files out of the comparison inputs.
mkdir -p archive compare-versions/history
mv -n coverage_*summary.csv compare-versions/history/
mv -n B1/coverage_evaluation_summary.csv compare-versions/history/b1-evaluation.csv
mv -n B1/comparison.csv compare-versions/history/b-vs-b1.csv

# Keep W&B filenames, including the run ID. v177 has no evaluation yet.
mkdir -p wandb/v183
mv -n wandb/*_qutqqfbx* wandb/v183/
mkdir -p wandb/v191
mv -n wandb/*_lpawkh51* wandb/v191/
mkdir -p wandb/v197
mv -n wandb/*_2xiyaik7* wandb/v197/
mkdir -p wandb/v208
mv -n wandb/*_5m8g17yc* wandb/v208/
mkdir -p wandb/v214
mv -n wandb/*_xpkqdzdv* wandb/v214/
mkdir -p wandb/v225
mv -n wandb/*_me7zrvqc* wandb/v225/
mkdir -p wandb/v241
mv -n wandb/*_odxiy1bq* wandb/v241/
mkdir -p wandb/v253
mv -n wandb/*_hzdfoakc* wandb/v253/
mkdir -p wandb/v278
mv -n wandb/*_mr7j35t6* wandb/v278/
mkdir -p wandb/v283
mv -n wandb/*_wu5jfbgf* wandb/v283/
mkdir -p wandb/v177
mv -n wandb/*_em0wmw32* wandb/v177/

# Historical B and B1 evaluations use the same weights with different physics.
mkdir -p {logs,gifs}/v183
mv -n logs/v183_* logs/v183/
mv -n gifs/v183_* gifs/v183/
mkdir -p {logs,gifs}/v191
mv -n logs/v191_* logs/v191/
mv -n gifs/v191_* gifs/v191/
mkdir -p {logs,gifs}/v197
mv -n logs/v197_* logs/v197/
mv -n gifs/v197_* gifs/v197/
mkdir -p {logs,gifs}/v208
mv -n logs/v208_* logs/v208/
mv -n gifs/v208_* gifs/v208/
mkdir -p {logs,gifs}/v214
mv -n logs/v214_* logs/v214/
mv -n gifs/v214_* gifs/v214/
mkdir -p {logs,gifs}/v225
mv -n logs/v225_* logs/v225/
mv -n gifs/v225_* gifs/v225/
mkdir -p benchmark/v208
mv -n benchmarks/v208_*.csv benchmark/v208/
mkdir -p benchmark/v214
mv -n benchmarks/v214_*.csv benchmark/v214/
mkdir -p benchmark/v225
mv -n benchmarks/v225_*.csv benchmark/v225/
mkdir -p {benchmark,logs,gifs}/v208-b1
mv -n B1/logs/v208_* logs/v208-b1/
mv -n B1/gifs/v208_* gifs/v208-b1/
mv -n B1/benchmarks/v208_*.csv benchmark/v208-b1/
mkdir -p {benchmark,logs,gifs}/v214-b1
mv -n B1/logs/v214_* logs/v214-b1/
mv -n B1/gifs/v214_* gifs/v214-b1/
mv -n B1/benchmarks/v214_*.csv benchmark/v214-b1/
mkdir -p {benchmark,logs,gifs}/v225-b1
mv -n B1/logs/v225_* logs/v225-b1/
mv -n B1/gifs/v225_* gifs/v225-b1/
mv -n B1/benchmarks/v225_*.csv benchmark/v225-b1/

# Use the steps copy of v253 by default. Retain both other evaluations.
mkdir -p {benchmark,logs,gifs}/v241
mv -n G1/logs/coverage-b1-v241-v253_* logs/v241/
mv -n G1/gifs/coverage-b1-v241-v253_* gifs/v241/
mv -n G1/benchmarks/coverage-b1-v241-v253_*.csv benchmark/v241/
mkdir -p {benchmark,logs,gifs}/v253
mv -n steps/logs/coverage-b1-g1-4m-v253-v278_* logs/v253/
mv -n steps/gifs/coverage-b1-g1-4m-v253-v278_* gifs/v253/
mv -n steps/benchmarks/coverage-b1-g1-4m-v253-v278_*.csv benchmark/v253/
mkdir -p {benchmark,logs,gifs}/v253/with-v241
mv -n G1/logs/coverage-b1-g1-v241-v253_* logs/v253/with-v241/
mv -n G1/gifs/coverage-b1-g1-v241-v253_* gifs/v253/with-v241/
mv -n G1/benchmarks/coverage-b1-g1-v241-v253_*.csv benchmark/v253/with-v241/
mkdir -p {benchmark,logs,gifs}/v253/with-v283
mv -n G2/logs/coverage-b1-g1-v253-v283_* logs/v253/with-v283/
mv -n G2/gifs/coverage-b1-g1-v253-v283_* gifs/v253/with-v283/
mv -n G2/benchmarks/coverage-b1-g1-v253-v283_*.csv benchmark/v253/with-v283/
mkdir -p {benchmark,logs,gifs}/v278
mv -n steps/logs/coverage-b1-g1-8m-v253-v278_* logs/v278/
mv -n steps/gifs/coverage-b1-g1-8m-v253-v278_* gifs/v278/
mv -n steps/benchmarks/coverage-b1-g1-8m-v253-v278_*.csv benchmark/v278/
mkdir -p {benchmark,logs,gifs}/v283
mv -n G2/logs/coverage-b1-g1-g2-v253-v283_* logs/v283/
mv -n G2/gifs/coverage-b1-g1-g2-v253-v283_* gifs/v283/
mv -n G2/benchmarks/coverage-b1-g1-g2-v253-v283_*.csv benchmark/v283/

# Keep the original experiment tables alongside the version comparisons.
mkdir -p compare-versions/v241-v253
mv -n versions/comparison-v241-v253.csv compare-versions/v241-v253/saved.csv
mkdir -p compare-versions/v241-v278
mv -n versions/comparison-v241-v278.csv compare-versions/v241-v278/saved.csv
mkdir -p compare-versions/v241-v283
mv -n versions/comparison-v241-v283.csv compare-versions/v241-v283/saved.csv
mkdir -p compare-versions/v253-v278
mv -n versions/comparison-v253-v278.csv compare-versions/v253-v278/saved.csv
mkdir -p compare-versions/v253-v283
mv -n versions/comparison-v253-v283.csv compare-versions/v253-v283/saved.csv
mkdir -p compare-versions/v278-v283
mv -n versions/comparison-v278-v283.csv compare-versions/v278-v283/saved.csv
mv -n G1/comparison-v241-v253.csv compare-versions/v241-v253/original.csv
mv -n G1/training-v241-v253.csv compare-versions/v241-v253/training.csv
mv -n G2/comparison-v253-v283.csv compare-versions/v253-v283/original.csv
mv -n G2/training-v253-v283.csv compare-versions/v253-v283/training.csv
mv -n steps/comparison-v253-v278.csv compare-versions/v253-v278/original.csv
mv -n steps/training-v253-v278.csv compare-versions/v253-v278/training.csv

# Preserve incomplete traces, unmatched CSVs and any other files in the old folders.
mv -n B1 G1 G2 steps versions benchmarks smoke-v214-2Jc9 error.log archive/
