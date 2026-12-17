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
├── notebooks/             # the project, in running order (see below), starting with the abstract in 0_Introduction/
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
| 0 | `0_Introduction/0_Abstract` | Group member contribution,abstract, and business needs | — |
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
| Version06 | Stacking of the logistic regression, random forest and gradient boosting, logistic regression (C=0.01) as final learner (**final choice**) | 0.44 |

Six single models and 228 stacks were scored, and the final choice was made among the single models and the stacks of at most three members. On the 7 splits the stack reaches F1 0.7604 and AP 0.8498; on the splits that took no part in the choice it is above gradient boosting, the reference single model, by +0.0074 ± 0.0027 in F1 (better on 5 of 5). It predicts that 80.5% of the 986 test purchases are followed by another within 90 days.

## Open-Ended Section

**Question 1:** when does a customer stop returning within the next 90 days? The analysis uses the data and the probabilities stored by the stacking notebook; no base model is trained, only the stack's final logistic regression is refitted on them, as in Section 4.5.

- The share of purchases followed by another within 90 days stays around two thirds up to 90 days since the previous purchase and then falls to about 0.40; the drop appears in all 7 validation periods.
- The customer's habitual gap between purchases separates them even better (0.88 below 30 days, under 0.40 above 90 days); its position at 90 days largely follows from the 90-day window of the target.
- Being late compared with one's own rhythm barely lowers the chance of a return: late customers are mostly frequent buyers.
- First purchases return much less often (33%), and the final stack's errors are highest after the 90-day point and on first purchases (0.33 to 0.38 of the predictions wrong, against 0.21 to 0.29 up to 90 days).

**Question 2:** does `customer_since_year` capture loyalty or just the passage of time? The answer comes from the data and the predictions of the final stack rebuilt for Question 1; no model is trained.

- Not the passage of time: the share of purchases followed by another has no trend over the years of purchase (between 0.48 and 0.63).
- Customers who joined up to 2017 come back more often than those who joined later (0.60 to 0.63 against 0.38 to 0.44), mostly because they buy more often: at the same habitual gap most of the difference disappears, except for the customers who joined in 2018-2019. The year captures loyalty in the sense of a buying habit.
- The final stack orders the years and the cadence groups correctly, but misses part of the customer's cadence, which is not among its columns: at the same predicted probability (0.4 to 0.6), 0.59 of the purchases come back when the habitual gap is 30-60 days and 0.36 when it is above 180 days. About half of this difference comes from the stack's probabilities staying close to the average; the other half is information in the habitual gap that the stack does not use. This suggests that the habitual gap could help the model better distinguish between customers with different purchasing rhythms.

*Section 5.3* sums up both answers and the limitations of the analysis (the 90-day point partly follows from the target, small groups, anonymized years, no refitting of the stack).

## Deployment

`6_Deployment/1_Deployment` starts from the raw `train.csv`, `test.csv` and `clientes.csv` and applies every step of the earlier notebooks: the cleaning rules, the merge with the customers, the preparation recipe and the feature selection fitted on the training purchases, and the final model with its cut-off. `predict_new_purchases` scores any table in the format of `test.csv`. Each step is checked against the files saved by the earlier notebooks, and the predictions against `ML_Group_18_Final.csv`: they match on all 986 IDs. Two submissions were selected as final on Kaggle: `ML_Group_18_Final.csv`, the stack, and `ML_Group_18_Version02.csv`, the random forest, which gives the same prediction on 95.0% of the IDs.
