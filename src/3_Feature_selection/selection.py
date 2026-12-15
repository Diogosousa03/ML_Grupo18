"""Feature selectors used by the project."""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, pointbiserialr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.linear_model import LogisticRegression

from config import RANDOM_STATE

# The L1-penalised logistic regression: the embedded method of the feature-selection
# notebook, and the last stage of the strategy it saves in logs/feature_selection.json
# (the relevance-redundancy filter, then RFE, then L1).
# threshold=0.001: a column is kept only if its |coefficient| is at least 0.001. liblinear can
# stop with tiny leftover coefficients that depend on the operating system: with 1e-8,
# commercial_region RG29 (|coefficient| about 0.00005) was kept on macOS and removed on
# Windows (26 or 25 features). The smallest coefficient kept is about 0.004, so 0.001 gives
# the same selection on every machine (see Section 3.3.1 of the feature-selection notebook).
L1_PARAMS = {"l1_ratio": 1, "solver": "liblinear", "C": 0.1, "max_iter": 1000,
             "threshold": 0.001, "random_state": RANDOM_STATE}


def make_l1_selector(params=None):
    """A fresh, unfitted L1 selector (SelectFromModel + L1 logistic regression).

    `params` overrides the defaults in `L1_PARAMS`; keys that are not settings
    (such as the "method" description saved in the JSON) are ignored. Calling it
    with no arguments also makes it usable as `select=make_l1_selector`.
    """
    settings = {**L1_PARAMS, **(params or {})}
    return SelectFromModel(
        LogisticRegression(l1_ratio=settings["l1_ratio"], solver=settings["solver"],
                           C=settings["C"], max_iter=settings["max_iter"],
                           random_state=settings["random_state"]),
        threshold=settings["threshold"])


# The strategy saved in logs/feature_selection.json, for the model notebooks, which refit it
# inside their own splits. Same logic as the cells of the feature-selection notebook (3.1.6,
# 3.2, 3.3.1 and 3.4).
def cramers_v(column, outcome):
    """Cramer's V between a column and the target: the chi-square statistic rescaled to [0, 1]."""
    table = pd.crosstab(column, outcome)
    if min(table.shape) < 2:
        return 0.0
    statistic = chi2_contingency(table, correction=False)[0]
    return np.sqrt(statistic / (table.to_numpy().sum() * (min(table.shape) - 1)))


def encoded_effect_scores(matrix, outcome, n_numeric):
    """One comparable [0, 1] effect for each encoded column.

    The dummies come first and the `n_numeric` measured columns last, because that is
    the order `fold_matrices` returns: a dummy gets its Cramer's V and a measurement
    its |point-biserial r|.
    """
    matrix = np.asarray(matrix, dtype=float)
    categorical_width = matrix.shape[1] - n_numeric
    if not np.isin(matrix[:, :categorical_width], [0.0, 1.0]).all():
        raise ValueError("Cramer's V requires the 0/1 one-hot dummy block")
    y = np.asarray(outcome, dtype=int)
    scores = []
    for position in range(matrix.shape[1]):
        values = matrix[:, position]
        if position < categorical_width:
            scores.append(cramers_v(pd.Series(values), pd.Series(y)))
        else:
            scores.append(abs(pointbiserialr(y, values).statistic))
    return np.nan_to_num(np.asarray(scores, dtype=float))


class RelevanceRedundancyFilter(BaseEstimator):
    """Rank by relevance with the target, then walk the ranking and skip repeats.

    A candidate is skipped when it is above `redundancy` with a column already kept,
    until `k` columns are kept. `n_numeric` is the number of measured columns at the
    end of the matrix (see `encoded_effect_scores`).
    """

    def __init__(self, k, redundancy, n_numeric):
        self.k = k
        self.redundancy = redundancy
        self.n_numeric = n_numeric

    def fit(self, X, y):
        values = np.asarray(X, dtype=float)
        # A constant column correlates with nothing: its zero spread is read as "no relation"
        with np.errstate(invalid="ignore", divide="ignore"):
            relevance = encoded_effect_scores(values, y, self.n_numeric)
            between = np.nan_to_num(np.abs(np.corrcoef(values, rowvar=False)))
        keep = []
        for candidate in np.argsort(relevance)[::-1]:
            if len(keep) == self.k:
                break
            if any(between[candidate, chosen] > self.redundancy for chosen in keep):
                continue
            keep.append(int(candidate))
        self.support_ = np.zeros(values.shape[1], dtype=bool)
        self.support_[keep] = True
        return self

    def get_support(self):
        return self.support_


class SequenceSelector(BaseEstimator, TransformerMixin):
    """Apply the (name, selector) `stages` one after another, each on the columns the previous one kept."""

    def __init__(self, stages):
        self.stages = stages

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        support = np.ones(X_arr.shape[1], dtype=bool)
        for _, stage in self.stages:
            kept = stage.fit(X_arr[:, support], y).get_support()
            support[np.flatnonzero(support)] = kept
        self.support_ = support
        return self

    def get_support(self):
        return self.support_

    def transform(self, X):
        return np.asarray(X)[:, self.support_]


def make_strategy_selector(settings):
    """A fresh, unfitted selector with the strategy saved in logs/feature_selection.json.

    `settings` is the file's "selector" entry: the settings of the three stages, applied
    in this order: the relevance-redundancy filter, RFE and L1.
    """
    stage, wrapper = settings["filter"], settings["wrapper"]
    return SequenceSelector([
        ("filter", RelevanceRedundancyFilter(stage["k"], stage["redundancy"], stage["n_numeric"])),
        ("wrapper", RFE(LogisticRegression(max_iter=wrapper["max_iter"], random_state=wrapper["random_state"]),
                        n_features_to_select=wrapper["n_features_to_select"])),
        ("embedded", make_l1_selector(settings["embedded"])),
    ])