"""Where discharged patients do well: a nursing-facility scorecard from CMS public data.

Two CMS Care Compare files (Provider Data Catalog, "Nursing homes including rehab services"):

* ``NH_ProviderInfo_*.csv``: one row per facility: location, beds, star ratings, nurse staffing.
* ``NH_QualityMsr_Claims_*.csv``: Medicare-claims outcomes, one row per facility and measure.
  The ones used: short-stay residents re-hospitalized, short-stay residents with an outpatient ER
  visit, and long-stay hospitalizations and ER visits per 1,000 resident-days. CMS risk-adjusts
  them ("Adjusted Score") and leaves them blank when a facility has too few residents.

Lower is better for every outcome here. Each facility gets a national percentile (share of US
facilities with a worse score), which is easier to read than a raw rank of close numbers.
"""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

CCN = "CMS Certification Number (CCN)"
INDY_COUNTIES = ["Marion", "Hamilton", "Hendricks", "Johnson", "Boone", "Hancock", "Morgan", "Shelby", "Madison"]

# (column, words that must all appear in CMS's measure description, words that must not, label)
OUTCOMES = [
    ("rehospitalized_pct", ("short-stay", "hospitalized"), ("emergency", "long-stay"), "Short-stay residents re-hospitalized (%)"),
    ("er_visit_pct", ("short-stay", "emergency"), ("long-stay",), "Short-stay residents with an ER visit (%)"),
    ("longstay_hosp_per_1000", ("long-stay", "hospitalizations"), ("emergency",), "Long-stay hospitalizations per 1,000 days"),
    ("longstay_er_per_1000", ("long-stay", "emergency"), (), "Long-stay ER visits per 1,000 days"),
]
PROVIDER_COLS = {
    CCN: "ccn", "Provider Name": "name", "City/Town": "city", "State": "state", "County/Parish": "county",
    "Number of Certified Beds": "beds", "Average Number of Residents per Day": "residents_per_day",
    "Ownership Type": "ownership", "Overall Rating": "overall_stars", "Health Inspection Rating": "inspection_stars",
    "QM Rating": "quality_stars", "Staffing Rating": "staffing_stars",
    "Adjusted Total Nurse Staffing Hours per Resident per Day": "nurse_hours",
    "Adjusted RN Staffing Hours per Resident per Day": "rn_hours",
}


def _find(data_dir: str, pattern: str) -> str:
    hits = sorted(glob.glob(os.path.join(data_dir, pattern)))
    if not hits:
        raise FileNotFoundError(f"No {pattern} in {data_dir}. Download it from data.cms.gov/provider-data (nursing homes).")
    return hits[-1]


# SNF Quality Reporting Program file: measures with CMS's own volumes and 95% intervals.
QRP_CODES = {
    "S_004_01_PPR_PD_RSRR": "ppr_rate", "S_004_01_PPR_PD_RSRR_2_5": "ppr_lo", "S_004_01_PPR_PD_RSRR_97_5": "ppr_hi",
    "S_004_01_PPR_PD_VOLUME": "ppr_stays", "S_004_01_PPR_PD_COMP_PERF": "ppr_vs_us",
    "S_005_02_DTC_RS_RATE": "home_rate", "S_005_02_DTC_RS_RATE_2_5": "home_lo", "S_005_02_DTC_RS_RATE_97_5": "home_hi",
    "S_005_02_DTC_VOLUME": "home_stays", "S_005_02_DTC_COMP_PERF": "home_vs_us",
}


def load_qrp(data_dir: str) -> pd.DataFrame | None:
    """Preventable readmissions within 30 days of leaving the facility (S_004) and successful discharge
    home or to the community (S_005), each with stays counted and CMS's comparison to the national rate.
    Returns None if the QRP file isn't in ``data_dir``."""
    hits = sorted(glob.glob(os.path.join(data_dir, "*Skilled_Nursing_Facility_Quality_Reporting_Program_Provider*.csv"))
                  + glob.glob(os.path.join(data_dir, "SNF_QRP_Provider*.csv")))
    if not hits:
        return None
    parts = []
    for chunk in pd.read_csv(hits[-1], dtype=str, usecols=[CCN, "Measure Code", "Score"], chunksize=500_000):
        parts.append(chunk[chunk["Measure Code"].isin(QRP_CODES)])
    long = pd.concat(parts)
    wide = long.pivot_table(index=CCN, columns="Measure Code", values="Score", aggfunc="first").rename(columns=QRP_CODES)
    wide = wide.reset_index().rename(columns={CCN: "ccn"})
    wide["ccn"] = wide["ccn"].str.zfill(6)
    for c in wide.columns:
        if c != "ccn" and not c.endswith("_vs_us"):
            wide[c] = pd.to_numeric(wide[c], errors="coerce")
    for c in ("ppr_vs_us", "home_vs_us"):
        wide[c] = wide[c].map(_category)
    return wide


def _category(v) -> str:
    v = str(v).lower()
    if "better" in v:
        return "better"
    if "worse" in v:
        return "worse"
    if "no different" in v:
        return "no different"
    return "too few stays"


def load_facilities(data_dir: str) -> pd.DataFrame:
    """One row per US facility: provider info joined with the four claims outcomes."""
    prov = pd.read_csv(_find(data_dir, "NH_ProviderInfo*.csv"), dtype={CCN: str}, low_memory=False)
    claims = pd.read_csv(_find(data_dir, "NH_QualityMsr_Claims*.csv"), dtype={CCN: str}, low_memory=False)
    missing = [c for c in PROVIDER_COLS if c not in prov.columns]
    if missing:
        raise ValueError(f"Provider file is missing columns: {missing}")
    fac = prov[list(PROVIDER_COLS)].rename(columns=PROVIDER_COLS)
    fac["ccn"] = fac["ccn"].str.zfill(6)
    fac["county"] = fac["county"].astype(str).str.strip().str.title()

    desc = (claims["Measure Description"].astype(str).str.lower()
            .str.replace("short stay", "short-stay").str.replace("long stay", "long-stay"))
    claims = claims.assign(ccn=claims[CCN].str.zfill(6), desc=desc)
    for col, words, banned, _ in OUTCOMES:
        hit = claims["desc"].apply(lambda d: all(w in d for w in words) and not any(b in d for b in banned))
        sub = claims[hit]
        if sub.empty:
            raise ValueError(f"No claims measure matched {words}; CMS may have renamed it.")
        if sub["desc"].nunique() > 1:
            raise ValueError(f"Several claims measures matched {words}: {sorted(sub['desc'].unique())}")
        vals = pd.to_numeric(sub["Adjusted Score"], errors="coerce")
        fac = fac.merge(pd.DataFrame({"ccn": sub["ccn"], col: vals}).drop_duplicates("ccn"), on="ccn", how="left")
    for col, *_ in OUTCOMES:
        fac[f"{col}_us_pctile"] = 1 - fac[col].rank(pct=True, method="average")  # share of US facilities doing worse
    for c in ["beds", "residents_per_day", "overall_stars", "inspection_stars", "quality_stars", "staffing_stars",
              "nurse_hours", "rn_hours"]:
        fac[c] = pd.to_numeric(fac[c], errors="coerce")
    qrp = load_qrp(data_dir)
    if qrp is not None:
        fac = fac.merge(qrp, on="ccn", how="left")
        for c in ("ppr_vs_us", "home_vs_us"):
            fac[c] = fac[c].fillna("too few stays")
    return fac


OUTCOME_LABELS = {
    "rehospitalized_pct": "Short-stay residents re-hospitalized (claims, %)",
    "ppr_rate": "Preventable readmission within 30 days of leaving (%)",
    "home_rate": "Discharged home or to the community (%)",
}
SIGNALS = [("overall_stars", "Overall stars"), ("quality_stars", "Quality-measure stars"),
           ("inspection_stars", "Inspection stars"), ("staffing_stars", "Staffing stars"),
           ("nurse_hours", "Nurse hours per resident-day"), ("rn_hours", "RN hours per resident-day")]


def signals_vs_outcomes(fac: pd.DataFrame) -> pd.DataFrame:
    """Nationally, Spearman correlation between what families see (stars, staffing) and each outcome."""
    rows = []
    outcomes = [o for o in OUTCOME_LABELS if o in fac.columns]
    for x, xl in SIGNALS:
        row = {"signal": xl}
        for o in outcomes:
            d = fac[[x, o]].dropna()
            row[o] = d[x].corr(d[o], method="spearman") if len(d) > 10 else np.nan
            row[f"{o}_n"] = len(d)
        rows.append(row)
    return pd.DataFrame(rows)


def distinguishable(fac: pd.DataFrame) -> pd.DataFrame:
    """How many facilities CMS's 95% intervals separate from the national rate, per measure."""
    rows = []
    for col, label in (("ppr_vs_us", OUTCOME_LABELS["ppr_rate"]), ("home_vs_us", OUTCOME_LABELS["home_rate"])):
        if col in fac.columns:
            vc = fac[col].value_counts()
            rated = int(vc.drop("too few stays", errors="ignore").sum())
            rows.append({"measure": label, "rated": rated, "better": int(vc.get("better", 0)),
                         "worse": int(vc.get("worse", 0)), "no_different": int(vc.get("no different", 0)),
                         "too_few": int(vc.get("too few stays", 0))})
    return pd.DataFrame(rows)


def by_stars(fac: pd.DataFrame, outcome: str) -> pd.DataFrame:
    return (fac.dropna(subset=["overall_stars", outcome]).groupby("overall_stars")[outcome]
            .agg(facilities="size", median="median", p25=lambda v: v.quantile(.25), p75=lambda v: v.quantile(.75))
            .reset_index())


_ORDER = {"better": 0, "no different": 1, "worse": 2, "too few stays": 3}


def area_scorecard(fac: pd.DataFrame, state: str = "IN", counties: list[str] | None = INDY_COUNTIES) -> pd.DataFrame:
    """Facilities in the area, ordered by what CMS can tell apart: first by the discharge-home comparison
    (better / no different / worse / too few stays), then by the discharge-home rate, then by re-hospitalization."""
    sel = fac["state"] == state
    if counties:
        sel &= fac["county"].isin([c.title() for c in counties])
    area = fac[sel].copy()
    if "home_vs_us" in area.columns:
        area["_order"] = area["home_vs_us"].map(_ORDER).fillna(3)
        area = area.sort_values(["_order", "home_rate", "rehospitalized_pct"], ascending=[True, False, True],
                                na_position="last").drop(columns="_order")
    else:
        area = area.sort_values(["rehospitalized_pct", "er_visit_pct"], na_position="last")
    return area.reset_index(drop=True)


def plot_stars(fac: pd.DataFrame, path: str) -> None:
    """Two panels: preventable readmissions and discharge home, by overall star rating."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [o for o in ("ppr_rate", "home_rate") if o in fac.columns] or ["rehospitalized_pct"]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.8), dpi=150, squeeze=False)
    for ax, o in zip(axes[0], panels):
        b = by_stars(fac, o)
        x = b["overall_stars"].astype(int)
        ax.vlines(x, b["p25"], b["p75"], color="#1a73e8", linewidth=7, alpha=0.3, label="Middle half of facilities")
        ax.plot(x, b["median"], "o", color="#1a73e8", label="Median facility")
        ax.axhline(fac[o].median(), color="#888888", linewidth=0.8, linestyle=":", label="US median")
        ax.set_xticks(x)
        ax.set_xlabel("CMS overall star rating")
        ax.set_title(OUTCOME_LABELS[o].replace(" (%)", "").replace(" (claims, %)", ""), fontsize=9)
        ax.set_ylabel("% of stays (risk-adjusted)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle("What do star ratings tell you about outcomes? (all US facilities)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fmt(v, d=1, pct=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    return f"{100 * v:.0f}%" if pct else f"{v:.{d}f}"


def _md(df: pd.DataFrame) -> str:
    out = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def run(data_dir: str, out_dir: str = "results", state: str = "IN", counties: list[str] | None = INDY_COUNTIES,
        area_name: str = "Indianapolis area") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    fac = load_facilities(data_dir)
    has_qrp = "home_vs_us" in fac.columns
    sig = signals_vs_outcomes(fac)
    dist = distinguishable(fac) if has_qrp else pd.DataFrame()
    area = area_scorecard(fac, state, counties)
    plot_stars(fac, os.path.join(out_dir, "stars_vs_outcomes.png"))

    cols = ["ccn", "name", "city", "county", "beds", "overall_stars", "staffing_stars", "nurse_hours",
            "rehospitalized_pct", "rehospitalized_pct_us_pctile", "er_visit_pct", "longstay_hosp_per_1000"]
    if has_qrp:
        cols += ["ppr_rate", "ppr_lo", "ppr_hi", "ppr_stays", "ppr_vs_us", "home_rate", "home_lo", "home_hi",
                 "home_stays", "home_vs_us"]
    area[cols].to_csv(os.path.join(out_dir, "facility_scorecard.csv"), index=False)

    where = ", ".join(counties) + f" counties ({state})" if counties else state
    us_med = fac["rehospitalized_pct"].median()
    lines = [f"# Nursing-facility scorecard: {area_name}\n",
             f"CMS Care Compare data: {len(fac):,} US facilities; {len(area)} in {where}.\n"]

    if has_qrp:
        da = distinguishable(area)
        lines += ["## Which differences are real?\n",
                  "CMS publishes two outcomes with stay counts and 95% intervals, and says whether each facility is "
                  "better, worse, or no different from the national rate.\n",
                  "| Measure | Where | Rated | Better than US | No different | Worse than US | Too few stays to rate |",
                  "|---|---|---|---|---|---|---|"]
        for where_, d in (("US", dist), (area_name, da)):
            for r in d.itertuples():
                lines.append(f"| {r.measure} | {where_} | {r.rated:,} | {r.better:,} | {r.no_different:,} | {r.worse:,} | {r.too_few:,} |")
        half_ppr = ((fac["ppr_hi"] - fac["ppr_lo"]) / 2).median()
        half_home = ((fac["home_hi"] - fac["home_lo"]) / 2).median()
        d2 = fac.dropna(subset=["rehospitalized_pct", "ppr_rate"])
        rho = d2["rehospitalized_pct"].corr(d2["ppr_rate"], method="spearman")
        lines += ["",
                  f"The typical facility's preventable-readmission rate comes with a 95% interval of about +/-{half_ppr:.1f} "
                  f"points around a US median of {fac['ppr_rate'].median():.1f}%, so almost no facility can be told apart "
                  f"from the national rate. The discharge-home rate (interval about +/-{half_home:.0f} points around "
                  f"{fac['home_rate'].median():.0f}%) separates far more of them.\n",
                  f"The claims-based re-hospitalization rate, which has no published interval, ranks facilities very "
                  f"differently from the preventable-readmission measure (Spearman {rho:.2f} across {len(d2):,} facilities). "
                  "The two measure slightly different things (going back to hospital during the stay vs. a preventable "
                  "readmission after leaving), but a ranking on either one alone shouldn't be trusted.\n"]

    lines += ["## What families see vs. outcomes (all US facilities)\n",
              "Spearman correlation. For re-hospitalization and preventable readmission, negative = better-rated "
              "facilities do better; for discharge home, positive = better-rated facilities do better.\n"]
    outs = [o for o in OUTCOME_LABELS if o in sig.columns]
    lines += ["| Signal | " + " | ".join(OUTCOME_LABELS[o] for o in outs) + " |", "|---|" + "---|" * len(outs)]
    for r in sig.itertuples():
        lines.append(f"| {r.signal} | " + " | ".join(f"{getattr(r, o):+.2f}" for o in outs) + " |")
    lines += ["\nQuality-measure stars are partly computed from the claims re-hospitalization rate (CMS marks that "
              "measure as used in the rating), so that correlation is partly built in.\n"]

    lines += [f"## {area_name}: facilities\n"]
    if has_qrp:
        better = area[area["home_vs_us"] == "better"]
        low_star_better = better[better["overall_stars"] <= 2]
        lines += [f"Ordered by CMS's discharge-home comparison, then by rate. {len(better)} facilities are significantly better "
                  f"than the US rate at getting patients home; {len(low_star_better)} of them have 1 or 2 overall stars, so "
                  "a star cut-off would drop them.\n",
                  "| Facility | City | Stars | Discharged home (95% interval) | vs US | Preventable readmission | vs US "
                  "| Re-hospitalized (claims) | Stays |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in area.itertuples():
            home = f"{_fmt(r.home_rate)}% ({_fmt(r.home_lo, 0)} to {_fmt(r.home_hi, 0)})" if not pd.isna(r.home_rate) else "-"
            ppr = f"{_fmt(r.ppr_rate)}%" if not pd.isna(r.ppr_rate) else "-"
            reh = f"{_fmt(r.rehospitalized_pct)}%" if not pd.isna(r.rehospitalized_pct) else "-"
            lines.append(f"| {r.name} | {str(r.city).title()} | {_fmt(r.overall_stars, 0)} | {home} | {r.home_vs_us} | {ppr} "
                         f"| {r.ppr_vs_us} | {reh} | {_fmt(r.home_stays, 0)} |")
    else:
        lines += ["| Facility | City | Stars | Re-hospitalized | US percentile |", "|---|---|---|---|---|"]
        for r in area.itertuples():
            lines.append(f"| {r.name} | {str(r.city).title()} | {_fmt(r.overall_stars, 0)} | {_fmt(r.rehospitalized_pct)}% "
                         f"| {_fmt(r.rehospitalized_pct_us_pctile, pct=True)} |")
    lines += [f"\nMedian claims re-hospitalization rate: US {us_med:.1f}%, {state} "
              f"{fac.loc[fac['state'] == state, 'rehospitalized_pct'].median():.1f}%, {area_name} "
              f"{area['rehospitalized_pct'].median():.1f}%. All rates are CMS's risk-adjusted values; "
              "\"Stays\" is the number of stays behind the discharge-home rate."]
    report = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "facility_report.md"), "w", encoding="utf-8") as fh:
        fh.write(report)
    print(f"{len(fac):,} US facilities; {area_name}: {len(area)}.")
    if has_qrp:
        print(dist.to_string(index=False))
    print(sig.round(2).to_string(index=False))
    print(f"Report: {os.path.join(out_dir, 'facility_report.md')}")
    return {"facilities": fac, "area": area, "signals": sig, "distinguishable": dist, "report": report}
