"""Run the readmission study end to end and write results/readmission_report.md plus two charts."""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from .data import load_stays
from .evaluate import (BUDGETS, auroc, average_precision, calibration, capacity_table, discharge_table,
                       fairness_table, paired_bootstrap, plot_calibration, plot_capacity)
from .model import fit_all, split_by_patient


def _pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{d}f}%"


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def run(data_dir: str, out_dir: str = "results", seed: int = 0, budget: float = 0.20) -> dict:
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    stays = load_stays(data_dir)
    split = split_by_patient(stays, seed)
    print(f"{len(stays):,} eligible stays from {stays['patient_id'].nunique():,} patients "
          f"({stays.attrs['n_dropped_death_hospice']:,} ending in death or hospice dropped). "
          f"30-day readmission rate {stays['readmit_30'].mean():.1%}.")
    print(f"Train / validation / test: {len(split.train):,} / {len(split.valid):,} / {len(split.test):,} stays")

    scorers = fit_all(split, seed)
    test = split.test
    y = test["readmit_30"].to_numpy()
    scores = {s.name: s.score(test) for s in scorers}
    labels = {s.name: s.label for s in scorers}
    by = {s.name: s for s in scorers}

    cap = capacity_table(y, scores)
    summary = []
    for s in scorers:
        row = {"Scorer": s.label, "AUROC": f"{auroc(y, scores[s.name]):.3f}",
               "Avg. precision": f"{average_precision(y, scores[s.name]):.3f}"}
        for b in BUDGETS:
            r = cap[(cap.scorer == s.name) & (cap.budget == b)].iloc[0]
            row[f"Reached, calling {int(b * 100)}%"] = _pct(r.recall)
        summary.append(row)
    summary = pd.DataFrame(summary)

    best = "boosting" if auroc(y, scores["boosting"]) >= auroc(y, scores["logistic"]) else "logistic"
    groups = test["patient_id"].to_numpy()
    vs_lace = paired_bootstrap(y, scores["lace"], scores[best], groups, budget, seed=seed)
    vs_rule = paired_bootstrap(y, scores["prior_stays"], scores[best], groups, budget, seed=seed)
    vs_lr = paired_bootstrap(y, scores["logistic"], scores["boosting"], groups, budget, seed=seed)
    cals = {n: calibration(y, scores[n]) for n in ("logistic", "boosting")}
    fair = fairness_table(test, scores[best], budget)
    dis = discharge_table(stays)

    plot_capacity(y, scores, labels, os.path.join(out_dir, "capacity_curve.png"))
    plot_calibration(cals, labels, os.path.join(out_dir, "calibration.png"))

    at = cap[cap.budget == budget].set_index("scorer")
    n_calls = int(at.loc[best, "calls"])
    lines = [
        "# Who to call after discharge: results\n",
        f"{len(stays):,} eligible hospital stays ({stays['patient_id'].nunique():,} patients); "
        f"30-day readmission rate {_pct(stays['readmit_30'].mean())}. Test set: {len(test):,} stays from "
        f"{test['patient_id'].nunique():,} patients no model saw. Seed {seed}.\n",
        "## Calling a fixed share of discharged patients\n",
        "\"Reached\" = share of all 30-day readmissions in the test set that are among the patients called.\n",
        _md(summary), "",
        f"At a {int(budget * 100)}% budget ({n_calls:,} calls in the test set):\n",
    ]
    for name in ("prior_stays", "lace", "logistic", "boosting"):
        r = at.loc[name]
        lines.append(f"- {labels[name]}: reaches {int(r.readmissions_reached):,} of {int(y.sum()):,} readmissions "
                     f"({_pct(r.recall)}); {_pct(r.precision)} of those called come back (base rate {_pct(y.mean())}).")
    lines += [
        "\n## Is the gain real?\n",
        f"Paired bootstrap over patients, 95% interval. Recall at a {int(budget * 100)}% call budget.\n",
        "| Comparison | Recall difference | AUROC difference |", "|---|---|---|",
    ]
    for title, d in ((f"{labels[best]} vs LACE", vs_lace), (f"{labels[best]} vs prior stays", vs_rule),
                     ("Gradient-boosted trees vs logistic regression", vs_lr)):
        lines.append(f"| {title} | {100 * d['recall'][0]:+.1f} pts [{100 * d['recall'][1]:+.1f}, {100 * d['recall'][2]:+.1f}] "
                     f"| {d['auroc'][0]:+.3f} [{d['auroc'][1]:+.3f}, {d['auroc'][2]:+.3f}] |")

    lines += ["\n## Calibration\n", "Does a predicted 20% risk mean 1 in 5 come back?\n",
              "| Model | Mean predicted | Observed | Calibration slope | Brier score |", "|---|---|---|---|---|"]
    for n, c in cals.items():
        lines.append(f"| {labels[n]} | {_pct(c['mean_predicted'])} | {_pct(c['observed'])} | {c['slope']:.2f} | {c['brier']:.4f} |")
    lines.append("\nA slope below 1 means the predictions are spread too wide (too sure); above 1, too narrow.")

    f = fair.copy()
    f["readmit_rate"] = f["readmit_rate"].map(_pct)
    f["share_called"] = f["share_called"].map(_pct)
    f["recall"] = [f"{_pct(r)} ({_pct(lo, 0)} to {_pct(hi, 0)})" for r, (lo, hi) in zip(f["recall"], f["recall_ci"])]
    f["readmissions"] = f["readmissions"].map(lambda v: f"{v:,}")
    f["predicted_rate"] = f["predicted_rate"].map(_pct)
    f["auroc"] = f["auroc"].map(lambda v: "n/a" if np.isnan(v) else f"{v:.3f}")
    f["stays"] = f["stays"].map(lambda v: f"{v:,}")
    f = f.drop(columns=["small_group", "recall_ci"]).rename(columns={"readmissions": "Readmissions",
        "attribute": "Attribute", "group": "Group", "stays": "Test stays", "readmit_rate": "Readmit rate",
        "share_called": "Called", "recall": "Readmissions reached (95% interval)", "auroc": "AUROC", "predicted_rate": "Mean predicted"})
    lines += [f"\n## Fairness audit ({labels[best]}, one shared {int(budget * 100)}% cut-off)\n",
              "Race and sex are not model inputs; they are used only here. AUROC is left out for groups under 100 stays. "
              "The interval is for the share of that group's readmissions reached.\n",
              _md(f)]

    d = dis.copy()
    d["readmit_rate"] = d["readmit_rate"].map(_pct)
    d["stays"] = d["stays"].map(lambda v: f"{v:,}")
    lines += ["\n## Where patients went after discharge (all eligible stays)\n",
              _md(d.rename(columns={"discharged_to": "Discharged to", "stays": "Stays", "readmit_rate": "30-day readmission rate"}))]

    lr_or = by["logistic"].odds_ratios()
    imp = by["boosting"].importance(test)
    imp["auroc_drop"] = imp["auroc_drop"].map(lambda v: f"{v:.4f}")
    lines += ["\n## What drives the predictions\n", "Logistic regression, largest odds ratios (numeric inputs per standard deviation):\n",
              _md(lr_or), "\nGradient-boosted trees, AUROC drop when the input is shuffled (test set):\n", _md(imp)]
    lines += ["\n## Settings chosen on validation\n",
              f"- Logistic regression: {by['logistic'].settings}", f"- Gradient-boosted trees: {by['boosting'].settings}",
              f"\nRun time {time.time() - t0:.0f} s."]
    report = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "readmission_report.md"), "w", encoding="utf-8") as fh:
        fh.write(report)
    test_out = test[["encounter_id", "patient_id", "readmit_30", "lace", "discharge_group"]].copy()
    for n, s in scores.items():
        test_out[f"score_{n}"] = s
    test_out.to_csv(os.path.join(out_dir, "test_predictions.csv"), index=False)

    print(f"\nTest AUROC: " + ", ".join(f"{labels[n]} {auroc(y, scores[n]):.3f}" for n in scores))
    print(f"Readmissions reached calling {int(budget * 100)}%: " + ", ".join(f"{labels[n]} {_pct(at.loc[n, 'recall'])}" for n in scores))
    print(f"{labels[best]} vs LACE: {100 * vs_lace['recall'][0]:+.1f} pts [{100 * vs_lace['recall'][1]:+.1f}, {100 * vs_lace['recall'][2]:+.1f}]")
    print(f"Report: {os.path.join(out_dir, 'readmission_report.md')}  ({time.time() - t0:.0f}s)")
    return {"summary": summary, "capacity": cap, "vs_lace": vs_lace, "vs_rule": vs_rule, "vs_lr": vs_lr,
            "calibration": cals, "fairness": fair, "discharge": dis, "best": best, "report": report}


def stability(data_dir: str, out_dir: str = "results", seeds=(0, 1, 2, 3, 4), budget: float = 0.20) -> dict:
    """Repeat the split-train-test cycle with several random patient splits. A single split's
    fairness table can show gaps that are only noise; this shows which results hold across splits."""
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    stays = load_stays(data_dir)
    head, fair_rows = [], []
    labels = {}
    for seed in seeds:
        split = split_by_patient(stays, seed)
        scorers = fit_all(split, seed)
        test, y = split.test, split.test["readmit_30"].to_numpy()
        scores = {s.name: s.score(test) for s in scorers}
        labels.update({s.name: s.label for s in scorers})
        cap = capacity_table(y, scores, budgets=(budget,)).set_index("scorer")
        for n, s in scores.items():
            head.append({"seed": seed, "scorer": n, "auroc": auroc(y, s), "recall": cap.loc[n, "recall"]})
        overall = cap.loc["boosting", "recall"]
        f = fairness_table(test, scores["boosting"], budget)
        f["seed"], f["gap_vs_overall"] = seed, f["recall"] - overall
        fair_rows.append(f)
        print(f"  split {seed}: boosting reaches {overall:.1%}, LACE {cap.loc['lace', 'recall']:.1%}")
    head = pd.DataFrame(head)
    fair = pd.concat(fair_rows)

    h = head.groupby("scorer").agg(auroc_mean=("auroc", "mean"), auroc_min=("auroc", "min"), auroc_max=("auroc", "max"),
                                   recall_mean=("recall", "mean"), recall_min=("recall", "min"), recall_max=("recall", "max"))
    h = h.loc[["prior_stays", "lace", "logistic", "boosting"]]
    gain = (head[head.scorer == "boosting"].set_index("seed")["recall"] - head[head.scorer == "lace"].set_index("seed")["recall"])
    g = fair.groupby(["attribute", "group"]).agg(
        stays=("stays", "mean"), readmissions=("readmissions", "mean"), recall_mean=("recall", "mean"),
        recall_min=("recall", "min"), recall_max=("recall", "max"),
        gap_mean=("gap_vs_overall", "mean"), gap_min=("gap_vs_overall", "min"), gap_max=("gap_vs_overall", "max")).reset_index()
    g["consistent"] = np.where(g["gap_max"] < 0, "always below", np.where(g["gap_min"] > 0, "always above", "mixed"))

    lines = [f"# Stability across {len(seeds)} random patient splits\n",
             f"Each split: train / validation / test by patient, models refit, {int(budget * 100)}% call budget.\n",
             "| Scorer | AUROC (mean, range) | Readmissions reached (mean, range) |", "|---|---|---|"]
    for n, r in h.iterrows():
        lines.append(f"| {labels[n]} | {r.auroc_mean:.3f} ({r.auroc_min:.3f} to {r.auroc_max:.3f}) "
                     f"| {_pct(r.recall_mean)} ({_pct(r.recall_min)} to {_pct(r.recall_max)}) |")
    lines.append(f"\nGradient-boosted trees minus LACE, readmissions reached: {100 * gain.mean():+.1f} pts on average "
                 f"({100 * gain.min():+.1f} to {100 * gain.max():+.1f}).\n")
    lines += ["## Fairness across splits (gradient-boosted trees)\n",
              "Gap = the group's share of readmissions reached minus the share reached overall, in the same split. "
              "\"Mixed\" means the gap changed sign between splits, so a single split can't tell you the group is under- "
              "or over-served.\n",
              "| Attribute | Group | Readmissions per split | Reached (mean, range) | Gap vs overall (mean, range) | Direction |",
              "|---|---|---|---|---|---|"]
    for r in g.itertuples():
        lines.append(f"| {r.attribute} | {r.group} | {r.readmissions:,.0f} | {_pct(r.recall_mean)} ({_pct(r.recall_min, 0)} to "
                     f"{_pct(r.recall_max, 0)}) | {100 * r.gap_mean:+.1f} pts ({100 * r.gap_min:+.1f} to {100 * r.gap_max:+.1f}) | {r.consistent} |")
    lines.append(f"\nRun time {time.time() - t0:.0f} s.")
    report = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "stability_report.md"), "w", encoding="utf-8") as fh:
        fh.write(report)
    print(f"Report: {os.path.join(out_dir, 'stability_report.md')}  ({time.time() - t0:.0f}s)")
    return {"head": head, "fairness": fair, "summary": h, "groups": g, "gain": gain, "report": report}
