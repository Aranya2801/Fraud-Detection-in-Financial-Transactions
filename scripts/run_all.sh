#!/usr/bin/env bash
# Reproduces every number and figure in the README.
# About 3 hours on a 2-core laptop; most of it is the random forest on
# SMOTE data and the 1000-epoch GNN runs. Finished runs are skipped, so the
# script can be stopped and restarted.
set -euo pipefail
cd "$(dirname "$0")/.."

python -m fraudlab.run_creditcard --split time --unsupervised
python -m fraudlab.run_creditcard --split random --strategies none
python -m fraudlab.analyze_creditcard

python -m fraudlab.run_elliptic
python -m fraudlab.analyze_elliptic

python -m fraudlab.scorer
