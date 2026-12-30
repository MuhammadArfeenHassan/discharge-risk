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
    return fac


def stars_vs_outcomes(fac: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nationally: does a facility's star rating or staffing track how often its patients go back to
    hospital? Spearman correlations, and the median re-hospitalization rate by overall stars."""
    pairs = []
    for x, xl in [("overall_stars", "Overall stars"), ("quality_stars", "Quality-measure stars"),
                  ("inspection_stars", "Inspection stars"), ("staffing_stars", "Staffing stars"),
                  ("nurse_hours", "Nurse hours per resident-day"), ("rn_hours", "RN hours per resident-day")]:
        d = fac[[x, "rehospitalized_pct"]].dropna()
        rho = d[x].corr(d["rehospitalized_pct"], method="spearman") if len(d) > 10 else np.nan
        pairs.append({"measure": xl, "facilities": len(d), "spearman_rho": rho})
    by_star = (fac.dropna(subset=["overall_stars", "rehospitalized_pct"])
               .groupby("overall_stars")["rehospitalized_pct"]
               .agg(facilities="size", median="median", p25=lambda s: s.quantile(.25), p75=lambda s: s.quantile(.75))
               .reset_index())
    return pd.DataFrame(pairs), by_star


def area_scorecard(fac: pd.DataFrame, state: str = "IN", counties: list[str] | None = INDY_COUNTIES) -> pd.DataFrame:
    sel = fac["state"] == state
    if counties:
        sel &= fac["county"].isin([c.title() for c in counties])
    area = fac[sel].copy()
    return area.sort_values(["rehospitalized_pct", "er_visit_pct"], na_position="last").reset_index(drop=True)


def plot_stars(by_star: pd.DataFrame, us_median: float, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.6, 3.8), dpi=150)
    x = by_star["overall_stars"].astype(int)
    ax.vlines(x, by_star["p25"], by_star["p75"], color="#1a73e8", linewidth=6, alpha=0.35, label="Middle half of facilities")
    ax.plot(x, by_star["median"], "o", color="#1a73e8", label="Median facility")
    ax.axhline(us_median, color="#888888", linewidth=0.8, linestyle=":", label="US median")
    ax.set_xticks(x)
    ax.set_xlabel("CMS overall star rating")
    ax.set_ylabel("Short-stay residents\nre-hospitalized (%, risk-adjusted)")
    ax.set_title("Do more stars mean fewer trips back to hospital?")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fmt(v, d=1, pct=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    return f"{100 * v:.0f}%" if pct else f"{v:.{d}f}"


def run(data_dir: str, out_dir: str = "results", state: str = "IN", counties: list[str] | None = INDY_COUNTIES,
        area_name: str = "Indianapolis area") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    fac = load_facilities(data_dir)
    corr, by_star = stars_vs_outcomes(fac)
    area = area_scorecard(fac, state, counties)
    us_med = fac["rehospitalized_pct"].median()
    st_med = fac.loc[fac["state"] == state, "rehospitalized_pct"].median()
    scored = area.dropna(subset=["rehospitalized_pct"])
    plot_stars(by_star, us_med, os.path.join(out_dir, "stars_vs_rehospitalization.png"))

    cols = ["name", "city", "county", "beds", "overall_stars", "staffing_stars", "nurse_hours",
            "rehospitalized_pct", "rehospitalized_pct_us_pctile", "er_visit_pct", "er_visit_pct_us_pctile",
            "longstay_hosp_per_1000"]
    area[["ccn"] + cols].to_csv(os.path.join(out_dir, "facility_scorecard.csv"), index=False)

    lines = [f"# Nursing-facility scorecard: {area_name}\n",
             f"CMS Care Compare data, {len(fac):,} US facilities. {area_name}: {len(area)} facilities in "
             f"{', '.join(counties) if counties else state} ({state}); {len(scored)} have a short-stay "
             "re-hospitalization score (CMS leaves it blank when a facility has too few short-stay residents).\n",
             f"Median share of short-stay residents re-hospitalized (risk-adjusted): US {us_med:.1f}%, "
             f"{state} {st_med:.1f}%, {area_name} {scored['rehospitalized_pct'].median():.1f}%.\n"]
    if len(scored):
        best, worst = scored.iloc[0], scored.iloc[-1]
        lines.append(f"Range in the area: {best['rehospitalized_pct']:.1f}% ({best['name']}) to "
                     f"{worst['rehospitalized_pct']:.1f}% ({worst['name']}).\n")
    lines += ["## Do star ratings track re-hospitalization? (all US facilities)\n",
              "Spearman correlation with the short-stay re-hospitalization rate. Negative = better-rated facilities "
              "send fewer patients back; 0 = no relationship.\n",
              "| Measure | Facilities | Spearman rho |", "|---|---|---|"]
    lines += [f"| {r.measure} | {r.facilities:,} | {r.spearman_rho:+.2f} |" for r in corr.itertuples()]
    lines += ["\nMedian re-hospitalization by overall stars:\n", "| Stars | Facilities | Median | Middle half |", "|---|---|---|---|"]
    lines += [f"| {int(r.overall_stars)} | {r.facilities:,} | {r.median:.1f}% | {r.p25:.1f}% to {r.p75:.1f}% |" for r in by_star.itertuples()]
    lines += [f"\n## {area_name} facilities, fewest re-hospitalizations first\n",
              "\"US percentile\" = share of US facilities with a worse (higher) score. Lower rates are better.\n",
              "| Facility | City | Beds | Stars | Staffing stars | Nurse hrs/resident-day | Re-hospitalized | US pctile | ER visit | US pctile |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in area.itertuples():
        lines.append(f"| {r.name} | {str(r.city).title()} | {_fmt(r.beds, 0)} | {_fmt(r.overall_stars, 0)} | {_fmt(r.staffing_stars, 0)} "
                     f"| {_fmt(r.nurse_hours, 2)} | {_fmt(r.rehospitalized_pct)}% | {_fmt(r.rehospitalized_pct_us_pctile, pct=True)} "
                     f"| {_fmt(r.er_visit_pct)}% | {_fmt(r.er_visit_pct_us_pctile, pct=True)} |")
    lines += ["\nNotes: scores are CMS's risk-adjusted values; CMS doesn't publish how many residents each is based on, "
              "so small differences between facilities shouldn't be read as real. Use the percentiles and look at "
              "facilities far apart."]
    report = "\n".join(lines).replace("% |", "% |").replace("-% |", "- |") + "\n"
    with open(os.path.join(out_dir, "facility_report.md"), "w", encoding="utf-8") as fh:
        fh.write(report)
    print(f"{len(fac):,} US facilities; {area_name}: {len(area)} ({len(scored)} scored). "
          f"Median re-hospitalized: US {us_med:.1f}%, {state} {st_med:.1f}%, area {scored['rehospitalized_pct'].median():.1f}%")
    print(corr.to_string(index=False))
    print(f"Report: {os.path.join(out_dir, 'facility_report.md')}")
    return {"facilities": fac, "area": area, "corr": corr, "by_star": by_star, "report": report}
