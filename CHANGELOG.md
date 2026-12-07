# Changelog

## 1.0.0 (2026-12-07)

Rewrote the project from scratch. The earlier README described a large platform (Kafka, Neo4j, Next.js dashboard, LLM assistant) whose code was never in the repository, and its numbers could not be reproduced. Everything in this version runs from the repository, and every number in the README comes from a file in `results/`.

- `fraudlab` package: data loading and splits, cost-based metrics, imbalance strategies, calibration, graph models in plain PyTorch.
- Credit card study: 3 classifiers x 4 imbalance strategies x 5 seeds on a chronological split, plus isolation forest, an autoencoder and a random-split comparison.
- Elliptic study: logistic regression, random forest, XGBoost, MLP, GCN and GraphSAGE on the temporal split of Weber et al. (2019), with per-time-step results around the dark market shutdown.
- Scoring API (FastAPI) with calibrated probabilities, the Bayes decision rule and TreeSHAP contributions.
- Tests and GitHub Actions.
