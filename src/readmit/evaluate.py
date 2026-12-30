"""How well each scorer picks who to call, on held-out patients.

The question a care team faces is not "what's the AUROC" but "we can call k% of discharged
patients; how many of the people who'd come back within 30 days do we reach?" So the headline is
**recall at a fixed call budget**, with AUROC, calibration and a fairness audit alongside.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BUDGETS = (0.05, 0.10, 0.20, 0.30)  # share of discharged patients the team can call


def called(score: np.ndarray, budget: float) -> np.ndarray:
    """Mask of the top ``budget`` share by score (exactly round(budget * n) people)."""
    k = int(round(budget * len(score)))
    mask = np.zeros(len(score), dtype=bool)
    if k:
        mask[np.argsort(-score, kind="stable")[:k]] = True
    return mask


def capacity_table(y: np.ndarray, scores: dict[str, np.ndarray], budgets=BUDGETS) -> pd.DataFrame:
    rows = []
    base = y.mean()
    for name, s in scores.items():
        for b in budgets:
            m = called(s, b)
            caught = y[m].sum()
            rows.append({"scorer": name, "budget": b, "calls": int(m.sum()),
                         "readmissions_reached": int(caught),
                         "recall": caught / y.sum() if y.sum() else np.nan,
                         "precision": y[m].mean() if m.any() else np.nan,
                         "lift": (y[m].mean() / base) if m.any() and base else np.nan})
    return pd.DataFrame(rows)


def auroc(y, s) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s)) if 0 < np.mean(y) < 1 else float("nan")


def average_precision(y, s) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, s)) if 0 < np.mean(y) < 1 else float("nan")


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    """Decile table, overall predicted vs observed rate, and calibration slope (1 = right spread)."""
    from sklearn.linear_model import LogisticRegression

    p = np.clip(p, 1e-6, 1 - 1e-6)
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    table = pd.DataFrame({"bin": q, "p": p, "y": y}).groupby("bin").agg(
        predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index(drop=True)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    slope = float(LogisticRegression(C=1e6, max_iter=1000).fit(logit, y).coef_[0][0]) if 0 < y.mean() < 1 else np.nan
    return {"table": table, "mean_predicted": float(p.mean()), "observed": float(y.mean()),
            "slope": slope, "brier": float(np.mean((p - y) ** 2))}


def paired_bootstrap(y, s_a, s_b, groups, budget=0.20, n_boot=1000, seed=0) -> dict:
    """b minus a for recall at ``budget`` and AUROC, resampling patients (not stays)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    def recall(yy, ss):
        m = called(ss, budget)
        return yy[m].sum() / yy.sum() if yy.sum() else np.nan
    point = {"recall": recall(y, s_b) - recall(y, s_a), "auroc": auroc(y, s_b) - auroc(y, s_a)}
    draws = {"recall": [], "auroc": []}
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        yy = y[idx]
        draws["recall"].append(recall(yy, s_b[idx]) - recall(yy, s_a[idx]))
        draws["auroc"].append(auroc(yy, s_b[idx]) - auroc(yy, s_a[idx]))
    return {k: (float(point[k]), float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
            for k, v in draws.items()}


AGE_GROUPS = {"under 50": range(0, 50), "50-64": range(50, 65), "65-79": range(65, 80), "80+": range(80, 200)}
PAYER_GROUPS = {"MC": "Medicare", "MD": "Medicaid", "unknown": "Not recorded"}


def audit_groups(test: pd.DataFrame) -> dict[str, pd.Series]:
    age = test["age_years"].map(lambda a: next(k for k, r in AGE_GROUPS.items() if int(a) in r))
    race = test["race"].where(test["race"].isin(["Caucasian", "AfricanAmerican", "Hispanic"]), "Other or unknown")
    payer = test["payer"].map(lambda p: PAYER_GROUPS.get(p, "Other insurance"))
    return {"age": age, "race": race, "sex": test["sex"], "insurance": payer}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion k/n."""
    if not n:
        return (np.nan, np.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (float(centre - half), float(centre + half))


def fairness_table(test: pd.DataFrame, p: np.ndarray, budget: float = 0.20, min_n: int = 100) -> pd.DataFrame:
    """Per group: who gets called and whether those who come back are reached, at one shared cut-off."""
    y = test["readmit_30"].to_numpy()
    m = called(p, budget)
    rows = []
    for dim, groups in audit_groups(test).items():
        for g in sorted(groups.unique()):
            idx = (groups == g).to_numpy()
            n, yy = int(idx.sum()), y[idx]
            rows.append({
                "attribute": dim, "group": g, "stays": n, "readmit_rate": yy.mean(),
                "share_called": m[idx].mean(),
                "recall": (yy & m[idx]).sum() / yy.sum() if yy.sum() else np.nan,
                "recall_ci": wilson((yy & m[idx]).sum(), yy.sum()),
                "readmissions": int(yy.sum()),
                "auroc": auroc(yy, p[idx]) if n >= min_n else np.nan,
                "predicted_rate": p[idx].mean(),
                "small_group": n < min_n,
            })
    return pd.DataFrame(rows)


def discharge_table(stays: pd.DataFrame) -> pd.DataFrame:
    labels = {"home": "Home", "home_health": "Home with home health care", "nursing_facility": "Nursing facility (SNF)",
              "other_facility": "Other facility (rehab, long-term care, other hospital)",
              "left_against_advice": "Left against medical advice", "unknown": "Not recorded"}
    t = stays.groupby("discharge_group").agg(stays=("readmit_30", "size"), readmit_rate=("readmit_30", "mean"))
    t = t.sort_values("stays", ascending=False).reset_index()
    t["discharged_to"] = t["discharge_group"].map(labels)
    return t[["discharged_to", "stays", "readmit_rate"]]


# ----------------------------------------------------------------------------- charts


def plot_capacity(y, scores: dict[str, np.ndarray], labels: dict[str, str], path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    grid = np.linspace(0.01, 0.6, 60)
    styles = {"prior_stays": ("#9aa0a6", "--"), "lace": ("#e8710a", "-"), "logistic": ("#1a73e8", "-"), "boosting": ("#0b8043", "-")}
    for name, s in scores.items():
        rec = [y[called(s, b)].sum() / y.sum() for b in grid]
        c, ls = styles.get(name, (None, "-"))
        ax.plot(grid * 100, np.array(rec) * 100, color=c, linestyle=ls, linewidth=2, label=labels[name])
    ax.plot(grid * 100, grid * 100, color="#cccccc", linewidth=1, label="Calling at random")
    ax.axvline(20, color="#888888", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Patients called (% of discharges)")
    ax.set_ylabel("30-day readmissions reached (%)")
    ax.set_title("Who to call after discharge: held-out patients")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_calibration(cals: dict[str, dict], labels: dict[str, str], path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=150)
    colors = {"logistic": "#1a73e8", "boosting": "#0b8043"}
    top = 0
    for name, cal in cals.items():
        t = cal["table"]
        ax.plot(t["predicted"] * 100, t["observed"] * 100, marker="o", color=colors.get(name), label=labels[name])
        top = max(top, t["predicted"].max(), t["observed"].max())
    top = min(100, top * 100 * 1.1)
    ax.plot([0, top], [0, top], color="#cccccc", linewidth=1, label="Perfect calibration")
    ax.set_xlabel("Predicted readmission risk (%)")
    ax.set_ylabel("Observed readmission rate (%)")
    ax.set_title("Calibration, by tenth of predicted risk")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
