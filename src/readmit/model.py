"""Split by patient and fit the scorers that get compared.

Four ways to decide who to call, all scored on the same held-out patients:

* ``prior_stays``: the rule a busy care team might use: call whoever was in hospital most in
  the past year (ties broken at random).
* ``lace``: the LACE index, a score many hospitals already use.
* ``logistic``: logistic regression on all inputs. Easy to explain to clinicians.
* ``boosting``: gradient-boosted trees on the same inputs.

Patients, not stays, are split 60/20/20 into train / validation / test, so no patient's later
stay is predicted by a model that saw their earlier one. Validation picks the few settings tried;
test is touched once.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import CATEGORICAL, NUMERIC


@dataclass
class Split:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def split_by_patient(df: pd.DataFrame, seed: int = 0, frac=(0.6, 0.2, 0.2)) -> Split:
    patients = df["patient_id"].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    n1 = int(len(patients) * frac[0])
    n2 = n1 + int(len(patients) * frac[1])
    part = pd.Series(0, index=patients)
    part.iloc[n1:n2] = 1
    part.iloc[n2:] = 2
    which = df["patient_id"].map(part)
    return Split(*(df[which == k].reset_index(drop=True) for k in (0, 1, 2)))


@dataclass
class Scorer:
    name: str
    label: str
    is_probability: bool
    model: object = None
    settings: dict = field(default_factory=dict)

    def score(self, df: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


class PriorStays(Scorer):
    def __init__(self, seed: int = 0):
        super().__init__("prior_stays", "Prior hospital stays (rule of thumb)", False)
        self.seed = seed

    def score(self, df):
        # tiny random jitter breaks ties so "call the top k%" is well defined
        jitter = np.random.default_rng(self.seed).random(len(df)) * 1e-3
        return df["number_inpatient"].to_numpy(float) + jitter


class Lace(Scorer):
    def __init__(self, seed: int = 0):
        super().__init__("lace", "LACE index", False)
        self.seed = seed

    def score(self, df):
        jitter = np.random.default_rng(self.seed).random(len(df)) * 1e-3
        return df["lace"].to_numpy(float) + jitter


def _auroc(y, s) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s)) if 0 < np.mean(y) < 1 else float("nan")


class Logistic(Scorer):
    def __init__(self):
        super().__init__("logistic", "Logistic regression", True)

    def _pipe(self, C):
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        pre = ColumnTransformer([
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL),
        ])
        return Pipeline([("pre", pre), ("lr", LogisticRegression(C=C, max_iter=3000))])

    def fit(self, train, valid):
        best = None
        for C in (0.01, 0.1, 1.0):
            m = self._pipe(C).fit(train[NUMERIC + CATEGORICAL], train["readmit_30"])
            auc = _auroc(valid["readmit_30"], m.predict_proba(valid[NUMERIC + CATEGORICAL])[:, 1])
            if best is None or auc > best[0]:
                best = (auc, C, m)
        self.settings = {"C": best[1], "valid_auroc": round(best[0], 4)}
        self.model = best[2]
        return self

    def score(self, df):
        return self.model.predict_proba(df[NUMERIC + CATEGORICAL])[:, 1]

    def odds_ratios(self, top: int = 12) -> pd.DataFrame:
        """Largest effects, as odds ratios per standard deviation (numeric) or vs. the other levels."""
        pre, lr = self.model.named_steps["pre"], self.model.named_steps["lr"]
        names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
        coef = pd.Series(lr.coef_[0], index=names)
        order = coef.abs().sort_values(ascending=False).index[:top]
        return pd.DataFrame({"input": order, "odds_ratio": np.exp(coef[order]).round(2)}).reset_index(drop=True)


class Boosting(Scorer):
    def __init__(self, seed: int = 0):
        super().__init__("boosting", "Gradient-boosted trees", True)
        self.seed = seed

    def _encode(self, df, fit=False):
        X = df[NUMERIC + CATEGORICAL].copy()
        if fit:
            self.levels = {c: sorted(X[c].astype(str).unique()) for c in CATEGORICAL}
        for c in CATEGORICAL:
            idx = {v: i for i, v in enumerate(self.levels[c])}
            X[c] = X[c].astype(str).map(idx).fillna(-1).astype(float).replace(-1, np.nan)
        return X

    def fit(self, train, valid):
        from sklearn.ensemble import HistGradientBoostingClassifier

        Xt, Xv = self._encode(train, fit=True), self._encode(valid)
        cat_mask = [c in CATEGORICAL for c in Xt.columns]
        best = None
        for lr_, leaves in ((0.05, 15), (0.05, 31)):
            for iters in (150, 300, 600):
                m = HistGradientBoostingClassifier(
                    learning_rate=lr_, max_leaf_nodes=leaves, max_iter=iters, l2_regularization=1.0,
                    min_samples_leaf=40, categorical_features=cat_mask, early_stopping=False,
                    random_state=self.seed,
                ).fit(Xt, train["readmit_30"])
                auc = _auroc(valid["readmit_30"], m.predict_proba(Xv)[:, 1])
                if best is None or auc > best[0]:
                    best = (auc, {"learning_rate": lr_, "max_leaf_nodes": leaves, "max_iter": iters}, m)
        self.settings = {**best[1], "valid_auroc": round(best[0], 4)}
        self.model = best[2]
        return self

    def score(self, df):
        return self.model.predict_proba(self._encode(df))[:, 1]

    def importance(self, df: pd.DataFrame, top: int = 12, repeats: int = 3) -> pd.DataFrame:
        """How much test AUROC drops when each input is shuffled."""
        from sklearn.inspection import permutation_importance

        r = permutation_importance(self.model, self._encode(df), df["readmit_30"], scoring="roc_auc",
                                   n_repeats=repeats, random_state=self.seed)
        imp = pd.DataFrame({"input": NUMERIC + CATEGORICAL, "auroc_drop": r.importances_mean})
        return imp.sort_values("auroc_drop", ascending=False).head(top).reset_index(drop=True)


def fit_all(split: Split, seed: int = 0) -> list[Scorer]:
    return [PriorStays(seed), Lace(seed), Logistic().fit(split.train, split.valid),
            Boosting(seed).fit(split.train, split.valid)]
