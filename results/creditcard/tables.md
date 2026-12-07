## Credit card, chronological split, test set (last 20% of transactions)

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

## Money saved on the test set (admin cost 10 EUR per alert)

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

## Random vs chronological split (no resampling)

| model | AUPRC, random split | AUPRC, chronological split |
|---|---|---|
| Logistic regression | 0.790 ± 0.030 | 0.695 ± 0.000 |
| Random forest | 0.865 ± 0.023 | 0.789 ± 0.004 |
| XGBoost | 0.872 ± 0.035 | 0.795 ± 0.004 |

## Does the imbalance strategy change AUPRC? (paired bootstrap over test transactions, mean of 5 seeds)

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
