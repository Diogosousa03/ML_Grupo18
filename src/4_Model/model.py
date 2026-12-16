import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score


#----------------------
# Validation of the Train and Test Files
#----------------------
def rebuild_purchase_dates(date_parts):
    """Purchase date of each row, rebuilt from its parts.

    date_parts: table with the columns purchase_year, purchase_month and purchase_day.
    """
    return pd.to_datetime(
        date_parts.rename(
            columns={
                "purchase_year": "year",
                "purchase_month": "month",
                "purchase_day": "day",
            }
        )
    )


#----------------------
# Baseline Model
#----------------------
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


def f1_by_cutoff(y, probabilities):
    """F1 on these rows at each cut-off of CUTOFFS, as a list."""
    return list(f1_at_cutoffs(y, probabilities))


def f1_at_training_cutoff(y_train, p_train, y_validation, p_validation):
    """Choose the cut-off with the best F1 on the training rows and read the validation rows at it.

    Returns the training F1 there, the validation F1 there and the cut-off.
    """
    f1_train = f1_at_cutoffs(y_train, p_train)
    best = int(np.argmax(f1_train))
    cutoff = CUTOFFS[best]
    return f1_train[best], f1_score(y_validation, np.asarray(p_validation) >= cutoff), cutoff


def fit_with_cutoff(model, X, y):
    """Fit the model on these rows and choose its cut-off on the same rows.

    Returns the fitted model, its probabilities on these rows and the cut-off.
    """
    model = model.fit(X, y)
    probabilities = model.predict_proba(X)[:, 1]
    return model, probabilities, best_cutoff(y, probabilities)


def baseline_rule(data):
    """The competition's baseline: a repeat purchase is predicted when purchase_count_365d >= 3."""
    return (data["purchase_count_365d"] >= 3).astype(int)


#----------------------
# Tuning
#----------------------
def score_configurations(prepared, configs, make):
    """Fit `make(config)` for every configuration on every prepared split and score it.

    `prepared` holds one (A_train, A_validation, y_train, y_validation) tuple per
    split, already prepared by the recipe and reduced to the selected columns, so
    every configuration is fitted on the same matrices. Each fit chooses its own
    cut-off on its training rows. Returns one row per (configuration, split), with
    the validation F1 at that cut-off and the validation AP.
    """
    rows = []
    for index, config in enumerate(configs):
        for split, (A_train, A_validation, y_train, y_validation) in enumerate(prepared):
            model, _, cutoff = fit_with_cutoff(make(config), A_train, y_train)
            p_validation = model.predict_proba(A_validation)[:, 1]
            rows.append({"configuration": index, "split": split, "cut-off": cutoff,
                         "F1": f1_score(y_validation, p_validation >= cutoff),
                         "AP": average_precision_score(y_validation, p_validation)})
    return pd.DataFrame(rows)


def walk_forward(scores, first=2):
    """The search scored on splits that took no part in the choice: a nested validation in time.

    `scores` is the result of `score_configurations`. For every split from `first`
    on, the configuration chosen on the earlier splits (F1 decides, AP breaks the
    ties: `best_with_ap_tiebreak`) is the choice, and its scores on that split are
    kept. Returns one row per scored split.
    """
    from preprocessing import best_with_ap_tiebreak  # src/3_Feature_selection, on the notebooks' path

    f1 = scores.pivot(index="split", columns="configuration", values="F1")
    ap = scores.pivot(index="split", columns="configuration", values="AP")
    rows = []
    for split in f1.index[first:]:
        chosen = int(best_with_ap_tiebreak(f1.loc[:split - 1], ap.loc[:split - 1]))
        row = scores[(scores["configuration"] == chosen) & (scores["split"] == split)].iloc[0]
        rows.append({"split": split, "chosen": chosen, "F1": row["F1"], "AP": row["AP"],
                     "cut-off": row["cut-off"]})
    return pd.DataFrame(rows)


#----------------------
# Random Forest
#----------------------
def fit_forest_with_cutoff(model, X, y):
    """Fit a random forest and choose its cut-off on the out-of-bag probabilities.

    A forest predicts its own training rows almost perfectly, so a cut-off chosen on
    the training probabilities (as `fit_with_cutoff` does for the logistic regression)
    would be too optimistic. Each row's out-of-bag probability comes only from the
    trees that did not see that row, so it behaves like a prediction on new rows.
    The model must be built with `oob_score=True` and enough trees for every row to
    be left out by some of them.

    Returns the fitted model, the out-of-bag probabilities and the cut-off.
    """
    model = model.fit(X, y)
    probabilities = model.oob_decision_function_[:, 1]
    return model, probabilities, best_cutoff(y, probabilities)
