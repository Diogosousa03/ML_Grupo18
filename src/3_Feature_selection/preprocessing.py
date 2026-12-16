import warnings
from collections import namedtuple
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 (needed for IterativeImputer)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler



# -------------------------------------------------------------------------
# Loading the Datasets and merging the Datasets train.csv and clientes.csv
# -------------------------------------------------------------------------

# Built from this file's place in the project (src/3_Feature_selection/), so a notebook can
# call load_data from any folder depth
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
trainFile = DATA_DIR / "trainDataset" / "train_2_5_1.csv"
clientFile = DATA_DIR / "clientesDataset" / "clientes_clean.csv"
testFile = DATA_DIR / "test.csv"

def load_data():
    train = pd.read_csv(trainFile)
    clientes = pd.read_csv(clientFile)
    test = pd.read_csv(testFile)
    merge = train.merge(clientes, on="customer_id", how="left", validate="many_to_one")
    return merge

RANDOM_STATE = 42


# -------------------------------------------------------------------------
# Columns divisions
# -------------------------------------------------------------------------

target = "repeat_purchase_90d"
identifiers = ["ID", "customer_id"]

# Unique per customer (they name a customer instead of describing one) or pure noise
excluded = ["company_name", "address", "street", "postal_code", "random_noise"]


def columns_type(data):
    features = [c for c in data.columns if c not in [target] + identifiers + excluded]
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(data[c])]
    categorical = [c for c in features if c not in numeric]
    return numeric, categorical


# -------------------------------------------------------------------------
# Fill missing function
# -------------------------------------------------------------------------

def fill_missing(train, test, plan):
    """Fill every missing value with imputers fitted on `train` alone.

    `plan` is a list of (columns, imputer) pairs: each imputer is fitted on the
    training rows of its own columns and fills those columns in both halves, so
    the validation rows never help compute a fill.
    """
    train, test = train.copy(), test.copy()
    for columns, imputer in plan:
        blocks = [half[columns].astype(object).fillna(np.nan).infer_objects()
                  for half in (train, test)]
        if isinstance(imputer, (KNNImputer, IterativeImputer)):
            scale = StandardScaler().fit(blocks[0])
            imputer.fit(scale.transform(blocks[0]))
            filled = [scale.inverse_transform(imputer.transform(scale.transform(block)))
                      for block in blocks]
        else:
            imputer.fit(blocks[0])
            filled = [imputer.transform(block) for block in blocks]
        train[columns], test[columns] = filled
    return train, test





# Binary flags: they stay as 0/1 (never scaled), like the one-hot columns
BINARY_FLAGS = ["is_first_purchase", "is_weekend", "since_2015_or_earlier"]


def fold_matrices(train, test, recipe):
    """Return (A_train, A_test, names) for ONE split, every step fitted on `train`.

    Optional recipe keys (defaults reproduce the pre-processing notebook, 1.8):
      "drop":         OneHotEncoder `drop` argument            (default "first")
      "scaler":       scaler class, or None for no scaling      (default StandardScaler)
      "scale_binary": also scale the 0/1 flags in BINARY_FLAGS  (default False)
    """
    numeric, categorical = recipe["numeric"], recipe["categorical"]

    train, test = fill_missing(train, test, recipe["fill"])

    for column in recipe["log1p"]:
        train[column], test[column] = np.log1p(train[column]), np.log1p(test[column])

    for column, minimum in recipe["rare"].items():
        if column in categorical:
            counts = train[column].value_counts()
            frequent = counts[counts >= minimum].index
            train[column] = train[column].where(train[column].isin(frequent), "Other")
            test[column] = test[column].where(test[column].isin(frequent), "Other")

    encoder = OneHotEncoder(handle_unknown="ignore", drop=recipe.get("drop", "first"),
                            sparse_output=False)
    cat_train = encoder.fit_transform(train[categorical].astype("string"))
    cat_test = encoder.transform(test[categorical].astype("string"))

    # The 0/1 flags are left out of the scaling (unless the recipe asks for it)
    keep01 = [] if recipe.get("scale_binary", False) else [c for c in numeric if c in BINARY_FLAGS]
    to_scale = [c for c in numeric if c not in keep01]

    scaler_class = recipe.get("scaler", StandardScaler)
    if scaler_class is None:
        num_train, num_test = train[to_scale].to_numpy(float), test[to_scale].to_numpy(float)
    else:
        scaler = scaler_class().fit(train[to_scale])
        num_train, num_test = scaler.transform(train[to_scale]), scaler.transform(test[to_scale])
    num_train = np.hstack([num_train, train[keep01].to_numpy(float)])
    num_test = np.hstack([num_test, test[keep01].to_numpy(float)])

    names = np.array(list(encoder.get_feature_names_out(categorical)) + to_scale + keep01)
    return (np.hstack([cat_train, num_train]),
            np.hstack([cat_test, num_test]),
            names)




def purchase_dates(data):
    """Purchase date, rebuilt from its parts (train_2_5_1 no longer carries purchase_date)."""
    parts = data[["purchase_year", "purchase_month", "purchase_day"]]
    return pd.to_datetime(parts.set_axis(["year", "month", "day"], axis=1))


def temporal_splits(data, n_splits=10, gap_days=90, min_train=2000):
    """(training rows, validation rows) pairs in time: train on the past, validate after it.

    The rows are ordered by purchase date and cut into `n_splits` consecutive
    blocks. Training purchases from the `gap_days` before a validation block are
    left out, because their labels depend on purchases inside it, and a split is
    kept only when its training side has at least `min_train` rows. The pairs
    hold row positions, for use with `data.iloc`.
    """
    dates = purchase_dates(data)
    order = np.argsort(dates.to_numpy(), kind="stable")
    gap = pd.Timedelta(days=gap_days)

    splits = []
    for train_block, validation_block in TimeSeriesSplit(n_splits=n_splits).split(order):
        train_rows, validation_rows = order[train_block], order[validation_block]
        start = dates.iloc[validation_rows].min()
        train_rows = train_rows[(dates.iloc[train_rows] < start - gap).to_numpy()]
        if len(train_rows) >= min_train:
            splits.append((train_rows, validation_rows))
    return splits


# The cut-offs tried when F1 is computed (the same grid as src/4_Model/model.py)
CUTOFFS = np.round(np.arange(0.05, 0.96, 0.01), 2)


def f1_at_cutoffs(y, probabilities):
    """F1 on these rows at each cut-off of CUTOFFS, as an array, all cut-offs at once
    (the same numbers as sklearn's f1_score at each cut-off)."""
    y = np.asarray(y).astype(bool)
    predicted = np.asarray(probabilities)[None, :] >= CUTOFFS[:, None]
    tp = (predicted & y).sum(axis=1)
    fp = (predicted & ~y).sum(axis=1)
    fn = y.sum() - tp
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def best_cutoff(y, probabilities):
    """The cut-off of CUTOFFS with the highest F1 on these rows."""
    return CUTOFFS[np.argmax(f1_at_cutoffs(y, probabilities))]


def held_out_scores(frame, splits, recipe, select=None):
    """Validation F1 and AP on every split, one row per split.

    `select()` builds a fresh, unfitted selector, fitted on each split's
    training matrix alone. Without it, the model sees every column. F1 is
    computed at the cut-off with the best F1 on the training rows, so no
    validation row takes part in choosing it.
    """
    rows = []
    for train_rows, validation_rows in splits:
        train, validation = frame.iloc[train_rows], frame.iloc[validation_rows]
        A_train, A_validation, names = fold_matrices(train, validation, recipe)
        keep = np.ones(len(names), dtype=bool)
        if select is not None:
            keep = select().fit(A_train, train[target]).get_support()
        model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        model.fit(A_train[:, keep], train[target])
        cutoff = best_cutoff(train[target], model.predict_proba(A_train[:, keep])[:, 1])
        probabilities = model.predict_proba(A_validation[:, keep])[:, 1]
        rows.append({"n": int(keep.sum()), "cut-off": cutoff,
                     "F1": f1_score(validation[target], probabilities >= cutoff),
                     "AP": average_precision_score(validation[target], probabilities),
                     "kept": list(names[keep])})
    return pd.DataFrame(rows)


def paired_delta(scores, reference):
    """Mean split-by-split difference from `reference`, its SEM, wins and verdict."""
    delta = np.asarray(scores) - np.asarray(reference)
    sem = delta.std(ddof=1) / np.sqrt(len(delta))
    verdict = ("identical on every split" if not delta.any()
               else "inside the noise" if abs(delta.mean()) <= 2 * sem
               else "better" if delta.mean() > 0 else "worse")
    return {"delta": delta.mean(), "SEM": sem,
            "wins": f"{int((delta > 0).sum())}/{len(delta)}", "verdict": verdict}

def best_with_ap_tiebreak(f1, ap):
    """The winner of a comparison: F1 decides, AP breaks the ties.

    `f1` and `ap` are tables with one row per split and one column per candidate.
    The candidates whose F1 is within two standard errors of the best mean F1
    (paired, split by split) are tied with it, and among them the one with the
    best mean AP wins.
    """
    best = f1.mean().idxmax()
    tied = [c for c in f1.columns if paired_delta(f1[c], f1[best])["verdict"] != "worse"]
    return ap[tied].mean().idxmax()