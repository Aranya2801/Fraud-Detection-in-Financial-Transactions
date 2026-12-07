# Contributing

Issues and pull requests are welcome. A few things that make them easy to review:

- Run `make lint` and `make test` before opening a PR. The tests use small synthetic data and don't need the Kaggle files.
- If a change moves any number in the README, rerun the affected part of `scripts/run_all.sh` and commit the updated `results/*/tables.md` and figures in the same PR.
- New models go in `fraudlab/models.py` (tabular) or `fraudlab/graph.py` (graph). Add them to the runner instead of writing a separate script, so they get the same splits, seeds and metrics.
- Keep the test set out of every decision: thresholds, early stopping and calibration are fitted on the validation slice only.
