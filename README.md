<div align="center">

[![tests](https://github.com/Aranya2801/Fraud-Detection-in-Financial-Transactions/actions/workflows/tests.yml/badge.svg)](https://github.com/Aranya2801/Fraud-Detection-in-Financial-Transactions/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

</div>

# Fraud detection in financial transactions

A lot of fraud detection notebooks run SMOTE on the Kaggle credit card data, report 99.9% accuracy on a random split, and stop there. I wanted to know which of those habits hold up once the evaluation looks like the real job: train on the past, score the future, and count money instead of rows. This repo has the code and results for two studies.

1. Card fraud (ULB credit card data). Does resampling (class weights, undersampling, SMOTE) help, and what does it do to the probabilities? How much does a random split overstate performance? How much money does a model save once each alert costs a review?
2. Bitcoin money laundering (Elliptic). Do graph neural networks beat tree models on a transaction graph, and what happens to every model when the criminal market itself changes?

Every number below is read from `results/`, written by the analysis scripts. `scripts/run_all.sh` reruns everything from the raw Kaggle files on a laptop CPU.

## Contents

- [Findings](#findings)
- [Data](#data)
- [Study 1: card fraud](#study-1-card-fraud)
- [Study 2: Elliptic](#study-2-elliptic)
- [Scoring API](#scoring-api)
- [Limitations](#limitations)
- [Running it](#running-it)
- [Repository layout](#repository-layout)
- [References](#references)

## Findings

Card fraud, chronological split, 5 seeds:

1. A random split overstates AUPRC by 0.08 to 0.10. XGBoost drops from 0.872 on a random split to 0.795 when it has to score the last eight hours using only earlier data; random forest from 0.865 to 0.789 and logistic regression from 0.790 to 0.695. The two test sets hold different frauds, so the gap is not exact, but every one of the 15 random-split runs scores above the best chronological run of the same model.
2. Resampling helps the linear model and does nothing for XGBoost. Class weights or SMOTE add about 0.08 AUPRC to logistic regression. For XGBoost no strategy beats plain training: the bootstrap intervals for weights, undersampling and SMOTE all include zero. Random forest gains 0.02-0.03 from weights or SMOTE, with intervals that just touch zero. Undersampling, which throws away 99.8% of the legitimate transactions, never helps and costs logistic regression 0.19.
3. Resampling wrecks the probabilities, and that costs real money. Undersampled XGBoost gives an average fraud probability of 0.12 on a test window where the true rate is 0.13%. Plugging those numbers into the expected-loss rule flags about 9,600 of 57,000 transactions, and the total cost ends up 11 times what the fraud would have cost with no model at all (savings of -10.3). The closed-form undersampling correction or Platt scaling on the validation slice fixes this: ECE for the undersampled models goes from 0.11-0.13 to 0.001 or less, and the same models save money again.
4. Expected-loss decisions beat a tuned threshold. With calibrated probabilities, flagging a transaction when p × amount > review cost beat a single threshold tuned on validation in 9 of 12 model and strategy combinations. The three exceptions are all random forests, whose vote fractions are too coarse to calibrate well. The best configuration overall was random forest with SMOTE plus Platt scaling (savings 0.687); plain XGBoost with Platt scaling reached 0.603.
5. F1 is the wrong target here. 45 of the 75 test frauds are under 10 EUR, cheaper than the review that would catch them. XGBoost with the expected-loss rule raises 58 alerts and catches only 22 frauds, but those 22 carry 5,270 of the 7,729 EUR at stake.
6. The label-free baselines are far behind. Isolation forest reaches AUPRC 0.07 and the autoencoder 0.27 (± 0.10 across seeds), against about 0.80 for the supervised models. With a tuned threshold, the isolation forest loses money.

Elliptic, train on steps 1-34, test on 35-49:

7. Tree models beat the graph networks by a wide margin. XGBoost on all features plus simple neighbour aggregates reaches illicit F1 0.821, random forest 0.810 (the paper reported 0.788), GraphSAGE 0.618 at best and GCN 0.525. Weber et al. found the same ordering.
8. Extra graph information adds almost nothing to the trees. Adding hand-made one-hop aggregates or the GCN's learned embeddings to the 165 features moves random forest F1 by less than 0.01. Elliptic's own 72 aggregate features already carry most of what the graph has to say. Where the graph does help is the networks themselves: GraphSAGE, which keeps a separate weight for the node's own features, beats GCN by 0.07-0.17 F1.
9. The dark market shutdown hurts more than any choice of model. Before step 43, the trees on all features score F1 0.90-0.91. From step 43 on, every model, tree or graph, catches less than 15% of illicit transactions and most catch under 2%; F1 falls to 0.003-0.054. The criminals changed, and nothing trained on the old behaviour noticed.

## Data

| | ULB credit card | Elliptic |
|---|---|---|
| what | card transactions, Sept 2013, two days | Bitcoin transactions, 49 snapshots about two weeks apart |
| size | 284,807 transactions, 492 frauds (0.17%) | 203,769 nodes, 234,355 edges; 4,545 illicit, 42,019 licit, rest unlabelled |
| features | 28 PCA components, amount, time | 93 local + 72 neighbourhood aggregates (anonymised) |
| source | [Kaggle mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | [Kaggle ellipticco/elliptic-data-set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) |

Neither dataset is in the repo. `scripts/get_data.sh` downloads both with the Kaggle CLI and checks row counts and checksums.

## Study 1: card fraud

### Protocol

Transactions are sorted by time and cut 60/20/20. The model never sees a transaction from the future of anything it is tested on.

| slice | transactions | frauds | fraud rate | fraud losses |
|---|---|---|---|---|
| train (hours 0-33.4) | 170,884 | 360 | 0.21% | 40,168 EUR |
| validation (33.4-40.3) | 56,961 | 57 | 0.10% | 12,231 EUR |
| test (40.3-48.0) | 56,962 | 75 | 0.13% | 7,729 EUR |

The fraud rate halves between train and validation, which is already a small dose of drift. Validation is used for XGBoost early stopping, for picking thresholds and for calibration. The test slice is touched once, at the end.

Features are V1-V28, log(1 + amount) and the hour of day as sine and cosine. Raw `Time` is dropped: it counts seconds from the start of the recording, so every test value would be larger than anything seen in training.

Models: logistic regression, random forest (200 trees) and XGBoost (depth 5, learning rate 0.05, early stopping on validation AUPRC). Each is trained four ways:

- `none`: the data as it is;
- `weight`: class weights inversely proportional to frequency;
- `under`: keep every fraud and an equal number of random legitimate transactions;
- `smote`: SMOTE oversampling to 1:1 (Chawla et al., 2002).

Each combination runs with 5 seeds. Isolation forest and an autoencoder trained only on legitimate transactions are there as label-free baselines.

For money, a missed fraud costs its amount. Every alert costs a fixed review fee, 10 EUR by default (a few minutes of an analyst's time plus a call to the cardholder); the plot further down sweeps it from 1 to 100 EUR. *Savings* is the share of fraud losses avoided compared with having no model, minus review costs, as in Correa Bahnsen et al. (2014). A model that raises a thousand alerts to catch one fraud can have negative savings.

Three ways of turning scores into alerts:

1. threshold 0.5;
2. one threshold chosen to minimise cost on the validation slice;
3. the Bayes minimum-risk rule: flag when p × amount > review cost. This needs p to be an actual probability, so it is applied both to the raw output and after calibration. Undersampled models get the closed-form prior correction of Dal Pozzolo et al. (2015); every other model gets Platt scaling fitted on validation.

### Results

Test set, mean over 5 seeds (± is the standard deviation across seeds). P@100 and R@100 are precision and recall for a queue of the 100 highest-scored transactions. ECE uses 15 equal-mass bins.

#### Ranking and calibration

| model | imbalance | AUPRC | ROC-AUC | P@100 | R@100 | ECE raw | ECE calibrated |
|---|---|---|---|---|---|---|---|
| Logistic regression | none | 0.695 ± 0.000 | 0.973 | 0.55 | 0.73 | 0.0007 | 0.0003 |
| Logistic regression | weight | 0.778 ± 0.000 | 0.981 | 0.59 | 0.79 | 0.1004 | 0.0003 |
| Logistic regression | under | 0.506 ± 0.170 | 0.982 | 0.48 | 0.63 | 0.1156 | 0.0008 |
| Logistic regression | smote | 0.780 ± 0.001 | 0.980 | 0.60 | 0.80 | 0.0917 | 0.0002 |
| Random forest | none | 0.789 ± 0.004 | 0.943 | 0.59 | 0.78 | 0.0006 | 0.0002 |
| Random forest | weight | 0.812 ± 0.006 | 0.942 | 0.60 | 0.81 | 0.0003 | 0.0002 |
| Random forest | under | 0.787 ± 0.007 | 0.987 | 0.59 | 0.79 | 0.1319 | 0.0009 |
| Random forest | smote | 0.819 ± 0.002 | 0.962 | 0.61 | 0.81 | 0.0073 | 0.0002 |
| XGBoost | none | 0.795 ± 0.004 | 0.982 | 0.59 | 0.79 | 0.0002 | 0.0002 |
| XGBoost | weight | 0.797 ± 0.005 | 0.973 | 0.59 | 0.79 | 0.0017 | 0.0001 |
| XGBoost | under | 0.770 ± 0.010 | 0.987 | 0.58 | 0.77 | 0.1090 | 0.0010 |
| XGBoost | smote | 0.766 ± 0.010 | 0.968 | 0.58 | 0.77 | 0.0230 | 0.0002 |
| Isolation forest | none | 0.070 ± 0.003 | 0.952 | 0.07 | 0.09 | - | - |
| Autoencoder | none | 0.271 ± 0.097 | 0.944 | 0.34 | 0.46 | - | - |

#### Money

Review cost 10 EUR. A savings of 1.0 would mean every lost euro recovered at no review cost.

| model | imbalance | F1 @0.5 | savings @0.5 | savings, val-tuned threshold | savings, Bayes rule raw p | savings, Bayes rule calibrated p |
|---|---|---|---|---|---|---|
| Logistic regression | none | 0.631 | 0.271 | 0.504 ± 0.000 | 0.517 | 0.548 ± 0.000 |
| Logistic regression | weight | 0.048 | -2.844 | 0.539 ± 0.000 | -9.422 | 0.610 ± 0.000 |
| Logistic regression | under | 0.057 | -2.449 | 0.414 ± 0.127 | -11.721 | 0.448 ± 0.068 |
| Logistic regression | smote | 0.048 | -2.801 | 0.538 ± 0.001 | -8.539 | 0.623 ± 0.001 |
| Random forest | none | 0.795 | 0.462 | 0.541 ± 0.028 | 0.422 | 0.532 ± 0.010 |
| Random forest | weight | 0.782 | 0.391 | 0.591 ± 0.003 | 0.563 | 0.582 ± 0.061 |
| Random forest | under | 0.094 | -1.007 | 0.559 ± 0.020 | -13.301 | 0.505 ± 0.033 |
| Random forest | smote | 0.837 | 0.581 | 0.565 ± 0.013 | -0.602 | 0.687 ± 0.011 |
| XGBoost | none | 0.808 | 0.472 | 0.469 ± 0.060 | 0.610 | 0.603 ± 0.015 |
| XGBoost | weight | 0.765 | 0.567 | 0.542 ± 0.052 | 0.439 | 0.601 ± 0.011 |
| XGBoost | under | 0.067 | -1.793 | 0.430 ± 0.010 | -10.340 | 0.493 ± 0.053 |
| XGBoost | smote | 0.368 | 0.296 | 0.559 ± 0.009 | -2.134 | 0.624 ± 0.044 |
| Isolation forest | none | - | - | -0.223 | - | - |
| Autoencoder | none | - | - | 0.285 | - | - |

#### Is the AUPRC difference real?

Paired bootstrap over test transactions (500 resamples, frauds and legitimate transactions resampled separately), mean of the 5 seeds, relative to the same model without resampling.

| model | strategy | AUPRC change vs. none | 95% bootstrap interval |
|---|---|---|---|
| Logistic regression | weight | +0.084 | [+0.043, +0.123] |
| Logistic regression | under | -0.188 | [-0.229, -0.143] |
| Logistic regression | smote | +0.085 | [+0.045, +0.123] |
| Random forest | weight | +0.023 | [-0.003, +0.049] |
| Random forest | under | -0.002 | [-0.029, +0.025] |
| Random forest | smote | +0.030 | [-0.000, +0.061] |
| XGBoost | weight | +0.003 | [-0.012, +0.017] |
| XGBoost | under | -0.025 | [-0.057, +0.001] |
| XGBoost | smote | -0.028 | [-0.062, +0.001] |

#### Random vs chronological split

No resampling, 5 seeds. In the random split the seed also changes which transactions land in the test set, hence the larger spread.

| model | AUPRC, random split | AUPRC, chronological split |
|---|---|---|
| Logistic regression | 0.790 ± 0.030 | 0.695 ± 0.000 |
| Random forest | 0.865 ± 0.023 | 0.789 ± 0.004 |
| XGBoost | 0.872 ± 0.035 | 0.795 ± 0.004 |

<p align="center">
<img src="figures/cc_reliability.png" width="88%"><br>
<em>Calibration of XGBoost (seed 0) on the test set. Left: raw output; undersampling and SMOTE push the probabilities up by one to three orders of magnitude. Right: after the prior correction or Platt scaling, all four agree with the observed fraud rate.</em>
</p>

<p align="center">
<img src="figures/cc_savings_vs_cost.png" width="60%"><br>
<em>Savings as the review cost changes. Solid: Bayes rule on calibrated probabilities. Dashed: a single threshold tuned on validation.</em>
</p>

<p align="center">
<img src="figures/cc_pr_curves.png" width="75%">
</p>

## Study 2: Elliptic

### Protocol

Same split as the paper that released the data (Weber et al., 2019): train on time steps 1-34, test on 35-49. Only labelled nodes count in training and evaluation; the graph networks still see unlabelled nodes and every edge, which is the usual transductive setting. The time step is never a feature. Results are for the illicit class at threshold 0.5, so they can be compared with the paper's Table 1.

Feature sets:

- `local`: the 93 features of the transaction itself;
- `all`: those plus Elliptic's 72 neighbourhood aggregates;
- `all + neighbour agg.`: `all` plus my own one-hop aggregates of the local features (mean, max, log degree), the cheapest way to give a tree model graph information;
- `all + GCN embedding`: `all` plus the 100-d hidden layer of a trained GCN (the paper's "RF + NE").

Models: logistic regression, random forest (50 trees, 50 features per split, the paper's setting), XGBoost, a one-hidden-layer MLP, a two-layer GCN (Kipf and Welling, 2017) and two-layer GraphSAGE with mean aggregation (Hamilton et al., 2017). The networks use the paper's training setup: Adam, learning rate 0.001, 1000 full-batch epochs, hidden size 100, cross-entropy weighted 0.3/0.7 towards illicit. Their inputs are z-scored with statistics from steps 1-34 and clipped at ±10, because some aggregated features reach 250 standard deviations. Tree models run with 5 seeds and networks with 3 (a GraphSAGE run takes about 8 minutes on a CPU).

The graph code is plain PyTorch with sparse matrices (`fraudlab/graph.py`). Because propagation is linear, A·X is computed once and the second hop is applied after the output layer, where it has 2 columns instead of 100. No edge crosses time steps, so training runs on the steps 1-34 subgraph only.

### Results

Illicit class on steps 35-49, threshold 0.5, mean ± std over seeds. The last column is Table 1 of Weber et al. (2019) where they ran the same configuration.

| features | model | precision | recall | F1 | AUPRC | F1 steps 35-42 | F1 steps 43-49 | Weber et al. F1 |
|---|---|---|---|---|---|---|---|---|
| local (93) | Logistic regression | 0.382 | 0.711 | 0.497 ± 0.000 | 0.275 | 0.650 | 0.021 | 0.457 |
| local (93) | Random forest | 0.839 | 0.707 | 0.767 ± 0.003 | 0.769 | 0.865 | 0.026 | 0.694 |
| local (93) | XGBoost | 0.860 | 0.705 | 0.775 ± 0.004 | 0.790 | 0.875 | 0.029 |  |
| local (93) | MLP | 0.422 | 0.758 | 0.542 ± 0.010 | 0.613 | 0.698 | 0.032 | 0.649 |
| local (93) | GCN | 0.376 | 0.552 | 0.447 ± 0.027 | 0.452 | 0.587 | 0.032 |  |
| local (93) | GraphSAGE | 0.589 | 0.649 | 0.618 ± 0.009 | 0.643 | 0.744 | 0.033 |  |
| all (165) | Logistic regression | 0.294 | 0.654 | 0.405 ± 0.000 | 0.364 | 0.549 | 0.048 | 0.481 |
| all (165) | Random forest | 0.922 | 0.722 | 0.810 ± 0.004 | 0.782 | 0.903 | 0.029 | 0.788 |
| all (165) | XGBoost | 0.931 | 0.727 | 0.816 ± 0.003 | 0.804 | 0.911 | 0.029 |  |
| all (165) | MLP | 0.648 | 0.512 | 0.572 ± 0.023 | 0.508 | 0.659 | 0.015 | 0.653 |
| all (165) | GCN | 0.703 | 0.419 | 0.525 ± 0.024 | 0.547 | 0.614 | 0.003 | 0.628 |
| all (165) | GraphSAGE | 0.708 | 0.517 | 0.597 ± 0.006 | 0.614 | 0.692 | 0.018 |  |
| all + neighbour agg. (352) | Logistic regression | 0.379 | 0.704 | 0.493 ± 0.000 | 0.493 | 0.631 | 0.054 |  |
| all + neighbour agg. (352) | Random forest | 0.941 | 0.718 | 0.815 ± 0.004 | 0.790 | 0.908 | 0.028 |  |
| all + neighbour agg. (352) | XGBoost | 0.948 | 0.724 | 0.821 ± 0.002 | 0.807 | 0.912 | 0.030 |  |
| all + GCN embedding (265) | Random forest | 0.917 | 0.721 | 0.807 ± 0.011 | 0.781 | 0.904 | 0.028 | 0.796 |

The tree results match the paper closely; mine are a little higher, likely from dropping the time step (the paper's local set has 94 columns because it includes it). The networks come out lower than the paper's. My GCN reaches 0.525 against their 0.628, and my MLP uses the GCN's training settings so that the graph is the only difference between the two, while the paper's MLP had 50 hidden units and 200 epochs. I did not tune either beyond that. GraphSAGE gets closer to the paper's Skip-GCN (0.705), which has the same idea of a separate path for the node's own features.

<p align="center">
<img src="figures/elliptic_f1_by_step.png" width="80%"><br>
<em>Illicit F1 per test time step (mean over seeds). Grey bars: number of illicit transactions in each step.</em>
</p>

## Scoring API

`fraudlab/scorer.py` packages what Study 1 recommends: XGBoost on the original class ratio, Platt scaling on the validation days, the Bayes rule for the decision, and per-transaction contributions from XGBoost's built-in TreeSHAP (Lundberg et al., 2020). The trained model is in `models/scorer/` (416 trees; on the test days it scores AUPRC 0.793 and saves 60.7% of fraud losses at 10 EUR per review).

```bash
pip install -e ".[serve]"
uvicorn fraudlab.serve:app --port 8000
curl -s -X POST localhost:8000/score -H 'content-type: application/json' -d @examples/transaction.json
```

```json
{"results": [
  {"fraud_probability": 0.9959, "expected_loss_eur": 126.62, "flag": true,
   "top_features": [{"feature": "V14", "contribution": 6.0128}, {"feature": "V10", "contribution": 1.3997}, ...]},
  {"fraud_probability": 0.00002, "expected_loss_eur": 0.0007, "flag": false, ...}
]}
```

The request can override the review cost (`"admin_cost": 25`) and the decision moves with it; the model does not need retraining. `docker build -t fraudlab . && docker run -p 8000:8000 fraudlab` runs the same thing in a container.

## Limitations

- The card data covers two days. The "future" in the chronological split is the evening of the second day, so it tests a few hours of drift. A model in service for months would face much more.
- 75 test frauds is a small number. That is why the AUPRC comparisons come with bootstrap intervals, and why I read small gaps as ties.
- The PCA features hide what the variables are, so there is no feature engineering on card or merchant history, which is where most of the signal is in production systems.
- The 10 EUR review cost is an assumption. In the sweep (XGBoost, seed 0), expected-loss decisions on calibrated probabilities beat the tuned threshold at every cost from 1 to 100 EUR for plain XGBoost and for XGBoost with SMOTE; for undersampled XGBoost they tie at 2 EUR.
- Elliptic labels come from Elliptic's own heuristics, so some label noise is likely in both classes. The networks were trained with the paper's hyperparameters and not tuned further, so a tuned GNN could close part of the gap to the trees. Nothing here addresses the shutdown problem; it only measures it.

## Running it

```bash
pip install -e ".[dev,serve]"
bash scripts/get_data.sh          # needs a Kaggle API token
bash scripts/run_all.sh           # about 3 h on 2 CPU cores; resumable
pytest -q                         # 25 tests, synthetic data, no download needed
```

Single pieces:

```bash
python -m fraudlab.run_creditcard --split time --models xgb --strategies none smote --seeds 0
python -m fraudlab.analyze_creditcard
python -m fraudlab.run_elliptic --seeds 0 --nn-seeds 0
python -m fraudlab.analyze_elliptic
```

Set `FRAUDLAB_DATA` if the data lives somewhere other than `data/`.

## Repository layout

```
fraudlab/
  data.py               loading, features, chronological and random splits, Elliptic graph
  metrics.py            AUPRC, precision@k, ECE, cost model, Bayes rule, paired bootstrap
  models.py             LR / RF / XGBoost, resampling, undersampling correction, Platt, autoencoder
  graph.py              GCN, GraphSAGE, MLP and neighbour aggregation in plain PyTorch
  run_creditcard.py     trains every config and saves validation/test scores
  run_elliptic.py       same for Elliptic
  analyze_*.py          tables (results/*/tables.md) and figures (figures/)
  scorer.py, serve.py   calibrated XGBoost scorer and FastAPI app
results/                summary tables and per-seed CSVs
figures/                plots used in this README
models/scorer/          trained scorer
scripts/                data download and full reproduction
tests/                  pytest
```

## References

- A. Correa Bahnsen, A. Stojanovic, D. Aouada, B. Ottersten. Improving credit card fraud detection with calibrated probabilities. SIAM SDM, 2014.
- N. V. Chawla, K. W. Bowyer, L. O. Hall, W. P. Kegelmeyer. SMOTE: synthetic minority over-sampling technique. JAIR 16, 2002.
- T. Chen, C. Guestrin. XGBoost: a scalable tree boosting system. KDD, 2016.
- A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi. Calibrating probability with undersampling for unbalanced classification. IEEE SSCI, 2015.
- W. Hamilton, R. Ying, J. Leskovec. Inductive representation learning on large graphs. NeurIPS, 2017.
- T. N. Kipf, M. Welling. Semi-supervised classification with graph convolutional networks. ICLR, 2017.
- F. T. Liu, K. M. Ting, Z.-H. Zhou. Isolation forest. ICDM, 2008.
- S. M. Lundberg et al. From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence 2, 2020.
- T. Saito, M. Rehmsmeier. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLoS ONE, 2015.
- R. van den Goorbergh, M. van Smeden, D. Timmerman, B. Van Calster. The harm of class imbalance corrections for risk prediction models. JAMIA 29(9), 2022.
- M. Weber, G. Domeniconi, J. Chen, D. K. I. Weidele, C. Bellei, T. Robinson, C. E. Leiserson. Anti-money laundering in Bitcoin: experimenting with graph convolutional networks for financial forensics. KDD Workshop on Anomaly Detection in Finance, 2019. [arXiv:1908.02591](https://arxiv.org/abs/1908.02591)

## License

MIT. The datasets have their own terms: the credit card data is released under ODbL by the ULB Machine Learning Group and Worldline, and the Elliptic data under the terms on its Kaggle page.
