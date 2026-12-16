# Everything & Then Some: Predicting Repeat Purchases

Machine Learning 2026/2027, group project, **Group 18**.

The goal is to predict, for each purchase occasion of a wholesale customer, whether the same customer buys again within the next 90 days (`repeat_purchase_90d`, binary classification). The predictions for `test.csv` are submitted to the course's Kaggle competition.

## Team

- Diogo Sousa - 20260603
- Francisco Figueiredo - 20260637
- Matilde Ribeiro - 20260581
- Renata Castanheira - 20260665

## Repository Structure

```
ML_Grupo18/
├── data/                  # raw data, intermediate files and submissions
│   ├── train.csv, test.csv, clientes.csv, sample_submission.csv
│   ├── clientesDataset/   # cleaned customer table
│   ├── trainDataset/      # cleaning steps of the training purchases
│   ├── testDataset/       # cleaning steps of the test purchases
│   ├── preprocessing/     # merged and pre-processed train and test files
│   ├── featureselection/  # final feature set (train and test)
│   └── submissions/       # Kaggle submissions (Version01 to Version06) and the deployment output
├── notebooks/             # the project, in running order (see below)
├── src/                   # helper functions imported by the notebooks
├── logs/                  # selected feature-selection strategy and stored model predictions
├── docs/                  # project brief and data schemas
└── environment.yml        # Python environment
```

## Setup

The project uses Python 3.13 with scikit-learn, pandas, numpy, scipy, matplotlib and seaborn (exact versions in `environment.yml`).

```bash
conda env create -f environment.yml
conda activate ml_project
```

## Running Order

Each notebook reads the files written by the previous ones, so they should be run in this order.

| # | Notebook | What it does | Main output |
|---|---|---|---|
| 1 | `1_EDA/1_clients/1_DataIngestion&InitialInspection` | First inspection of the customer table | — |
| 2 | `1_EDA/1_clients/2_DataCleaning` | Cleans the customer table | `clientesDataset/clientes_clean.csv` |
| 3 | `1_EDA/2_train_and_test/1_DataIngestion&InitialInspection` | First inspection of the train and test purchases | — |
| 4 | `1_EDA/2_train_and_test/2_DataCleaning` | Cleans the train and test purchases | `trainDataset/train_2_5_1.csv`, `testDataset/test_2_5_1.csv` |
| 5 | `2_Pre-processing/1_Merge&Preprocessing` | Merges purchases and customers; imputation, outliers, calendar encoding, scaling | `preprocessing/merge_1_2.csv`, `preprocessing/1_8_2.csv` (and test versions) |
| 6 | `3_Feature_selection/1_Feature_selection` | Compares filter, wrapper, embedded and combined methods, and PCA / TruncatedSVD | `featureselection/feature_selection_l1*.csv`, `logs/feature_selection.json` |
| 7 | `4_Model/4.1_LogisticRegression/0_ValidateTrain&TestFiles` | Checks that train and test are consistent (no shared records, test after train) | — |
| 8 | `4_Model/4.1_LogisticRegression/1_BaselineModel` | Logistic regression | `submissions/ML_Group_18_Version01.csv` |
| 9 | `4_Model/4.2_RandomForest/1_RandomForest` | Random forest | `Version02` |
| 10 | `4_Model/4.3_Boosting/1_Boosting` | Gradient boosting | `Version03` |
| 11 | `4_Model/4.3_Boosting/2_Adaboost` | AdaBoost | `Version04` |
| 12 | `4_Model/4.4_NeuralNetworks/1_NeuralNetwork` | Neural network (MLP) | `Version05` |
| 13 | `4_Model/4.5_Stacking/1_Stacking` | Stacking of the previous models | `Version06`, `logs/stacking_base_predictions.pkl` |
| 14 | `5_Open_ended/1_OpenEnded` | Open-ended analysis (see below) | — |
| 15 | `6_Deployment/1_Deployment` | Full pipeline from the raw files to the final predictions (see below) | `submissions/ML_Group_18_Final.csv` |

All paths in the table are relative to `notebooks/` and `data/`.

## Approach

**Model assessment.** The purchases are ordered by date and split with `TimeSeriesSplit` into 7 temporal splits: each model is trained on the past and validated on a later period, with a 90-day gap between them so that no training label depends on a validation purchase. Pre-processing and feature selection are fitted inside each training split. F1, the competition metric, decides between models and settings, and Average Precision (AP) breaks the ties (differences within two standard errors). Each model's cut-off is the one with the best F1 on its training rows (out-of-bag rows for the random forest, out-of-fold rows for the stacking).

**Feature selection.** The final strategy chains a relevance-redundancy filter, RFE and an L1-penalised logistic regression, and keeps **25 of the 108 encoded columns**, with F1 within noise of using all the candidate columns.

**Models and submissions.**

| Submission | Model | Cut-off |
|---|---|---|
| Version01 | Logistic regression | 0.39 |
| Version02 | Random forest | 0.42 |
| Version03 | Gradient boosting | 0.42 |
| Version04 | AdaBoost | 0.42 |
| Version05 | Neural network (MLP) | 0.39 |
| Version06 | Stacking of the six models, logistic regression (C=0.1) as final learner (**final choice**) | 0.37 |

The stack was chosen among 6 single models and 228 stacks. On the 7 splits it reaches F1 0.757 and AP 0.850; on the splits that took no part in the choice it is above gradient boosting, the best single model, by +0.0068 ± 0.0024 in F1 (better on 5 of 5). It predicts that 80.1% of the 986 test purchases are followed by another within 90 days.

## Open-Ended Section

**Question 1:** when does a customer stop returning within the next 90 days? The analysis uses the data and the probabilities already stored by the models; no new model is trained.

- The share of purchases followed by another within 90 days stays around two thirds up to 90 days since the previous purchase and then falls to about 0.40; the drop appears in all 7 validation periods.
- The customer's habitual gap between purchases separates them even better (0.88 below 30 days, under 0.40 above 90 days); its position at 90 days largely follows from the 90-day window of the target.
- Being late compared with one's own rhythm does not lower the chance of a return: late customers are mostly frequent buyers.
- First purchases return much less often (33%), and the gradient boosting's errors are highest after the 90-day point and on first purchases.

**Question 2:** do the year columns (`customer_since_year`, `purchase_year`) capture loyalty or just the passage of time? A gradient boosting is refitted on four feature sets: the 25 final features, without the year columns, with the customer's cadence (`prior_mean_gap_days`, `prior_std_gap_days`) in place of the years, and with both.

- Removing the year columns does not lower the scores (AP 0.8403 to 0.8431, +0.0028 ± 0.0029, better on 4 of 7 splits).
- Cadence in place of the years gives the highest AP (0.8442); `prior_mean_gap_days` is the 4th most important column by permutation importance, `customer_since_year` the 11th, and `purchase_year` has no effect.
- Both gains are small, within two standard errors.

## Deployment

`6_Deployment/1_Deployment` starts from the raw `train.csv`, `test.csv` and `clientes.csv` and applies every step of the earlier notebooks: the cleaning rules, the merge with the customers, the preparation recipe and the feature selection fitted on the training purchases, and the final model with its cut-off. `predict_new_purchases` scores any table in the format of `test.csv`. Each step is checked against the files saved by the earlier notebooks, and the predictions against `ML_Group_18_Version06.csv`.
