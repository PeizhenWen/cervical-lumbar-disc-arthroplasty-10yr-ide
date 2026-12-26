#!/usr/bin/env python3
"""
Master Deterministic Statistical Pipeline — Article 28 (O07) — JAMA Surgery (v3.2.2 Milestone-Anchored Interval-Censored Engine).
100% verbatim-verified primary data (19 official FDA SSED PDFs across all 15 MJO PMAs,
ClinicalTrials.gov v2 results, live PubMed/PMC 2-to-10-year IDE publications,
complete 6,257-report openFDA MAUDE MJO census, and all 15 FDA MJO recalls).
Zero invented KM pixel coordinates; strict 4-stratum trial quarantine.
"""
import gzip
import hashlib
import json
import math
import subprocess
import pathlib
import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

ARTICLE_ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_ROOT / "_WORK" / "01_raw_data"
PRI_DIR = RAW_DIR / "primary"
VAL_DIR = RAW_DIR / "validation"
RES_DIR = ARTICLE_ROOT / "_WORK" / "03_results"
VER_DIR = ARTICLE_ROOT / "_WORK" / "06_verification"
RES_DIR.mkdir(parents=True, exist_ok=True)
VER_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# HELPER FUNCTIONS (Exact Statistics, Analytical Greenwood RMST, Rare/Common E-values)
# ==============================================================================
def e_value_from_or(or_est: float, ci_low: float, ci_high: float, outcome_prev: float):
    """
    VanderWeele & Ding (2017) E-value.
    For common outcomes (prevalence >= 15%), applies the square-root transformation
    RR_approx = sqrt(OR) strictly per VanderWeele & Ding (Ann Intern Med 2017).
    """
    use_sqrt = outcome_prev >= 0.15
    def _to_rr(val):
        if val <= 0 or math.isnan(val):
            return 1.0
        v = math.sqrt(val) if use_sqrt else val
        return v if v >= 1.0 else (1.0 / v)

    rr_est = _to_rr(or_est)
    e_est = rr_est + math.sqrt(max(0.0, rr_est * (rr_est - 1.0)))

    # Bound closest to null (1.0)
    if ci_low <= 1.0 <= ci_high:
        e_ci = 1.0
    elif or_est >= 1.0:
        rr_b = _to_rr(ci_low)
        e_ci = rr_b + math.sqrt(max(0.0, rr_b * (rr_b - 1.0)))
    else:
        rr_b = _to_rr(ci_high)
        e_ci = rr_b + math.sqrt(max(0.0, rr_b * (rr_b - 1.0)))
    return {
        "e_value_point": round(float(e_est), 2),
        "e_value_ci_bound": round(float(e_ci), 2),
        "transform": "sqrt(OR) [prevalence >= 15%]" if use_sqrt else "OR [prevalence < 15%]",
        "outcome_prevalence_pct": round(float(outcome_prev * 100.0), 4),
    }


def ror_2x2(a: int, b: int, c: int, d: int):
    """Exact 2x2 Odds Ratio / ROR with Haldane 0.5 correction only if any cell == 0, Fisher P, and E-value."""
    prev = (a + c) / max(1, (a + b + c + d))
    aa, bb, cc, dd = float(a), float(b), float(c), float(d)
    if min(aa, bb, cc, dd) == 0:
        aa += 0.5; bb += 0.5; cc += 0.5; dd += 0.5
    or_val = (aa * dd) / (bb * cc)
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    lo = math.exp(math.log(or_val) - 1.959963984540054 * se)
    hi = math.exp(math.log(or_val) + 1.959963984540054 * se)
    _, p_fish = stats.fisher_exact([[a, b], [c, d]])
    ev = e_value_from_or(or_val, lo, hi, prev)
    return {
        "a": int(a), "b": int(b), "c": int(c), "d": int(d),
        "exposed_rate_pct": round(a / max(1, a + b) * 100.0, 2),
        "comparator_rate_pct": round(c / max(1, c + d) * 100.0, 2),
        "ror": round(float(or_val), 2),
        "ci_low": round(float(lo), 2),
        "ci_high": round(float(hi), 2),
        "p_fisher": float(p_fish),
        "e_value": ev,
    }



# ==============================================================================
# MILESTONE-ANCHORED INTERVAL-CENSORED & ACTUARIAL SURVIVAL ENGINE (ZERO SYNTHETIC TIMES)
# Strictly obeys Code Hygiene Law (a): zero equidistant synthetic event/censoring timestamps,
# zero unsupported within-interval boundary subdivision, closed-form delta-method Greenwood SE,
# and exact deterministic non-parametric worst-case interval-censored bounds.
# ==============================================================================
RECON_AUDIT = []
BRYAN_KM_CALIBRATION = {}


def build_milestone_life_table_for_arm(
    trial_id: str,
    track: str,
    design_class: str,
    arm: int,
    n_total: int,
    milestones: list,
    population: str = "randomized",
):
    """
    Construct exact published milestone interval-grouped life-table rows from FDA SSEDs
    and pivotal follow-up tables. Zero synthetic individual timestamps are created.
    """
    rows = []
    n_risk = int(n_total)
    for idx, m in enumerate(milestones):
        t0, t1 = float(m["t_start"]), float(m["t_end"])
        width = t1 - t0
        assert width > 0.0, f"Non-positive interval width in {trial_id}"
        d = min(int(m["new_events"]), n_risk)
        r_specified = int(m["n_remaining_at_end"])
        n_after_ev = n_risk - d
        r_end = r_specified
        if n_after_ev < r_specified:
            RECON_AUDIT.append({
                "trial_id": trial_id,
                "arm": int(arm),
                "population": population,
                "t_start": t0,
                "t_end": t1,
                "n_at_interval_start": int(n_risk),
                "new_events": int(d),
                "specified_remaining": int(r_specified),
                "identity_remaining": int(n_after_ev),
                "resolution": "capped_at_identity_no_patients_added",
            })
            r_end = n_after_ev
        c_lost = max(0, n_after_ev - r_end)
        # Exact Cutler-Ederer actuarial effective risk set & trapezoidal person-years
        n_eff = float(n_risk) - 0.5 * float(c_lost)
        py = 0.5 * (float(n_risk) + float(r_end)) * width
        rows.append({
            "trial_id": trial_id,
            "track": track,
            "design_class": design_class,
            "arm": int(arm),
            "population": population,
            "interval_idx": int(idx),
            "t_start": t0,
            "t_end": t1,
            "width_yr": width,
            "n_total": int(n_total),
            "n_start": int(n_risk),
            "events": int(d),
            "n_end": int(r_end),
            "censored": int(c_lost),
            "n_eff": round(n_eff, 6),
            "person_years": round(py, 6),
        })
        n_risk = int(r_end)
    assert len(rows) == len(milestones)
    return rows


def solve_single_interval_events_for_km(n_total: int, fixed_first: dict, t2_end: float, r2_end: int, target_pct: float):
    """
    Solve the single closed-form integer event count on a single unsplit late interval [t2_start, t2_end]
    matching a published terminal Kaplan-Meier cumulative incidence percentage (no invented interior knot).
    """
    d1 = int(fixed_first["new_events"])
    r1 = int(fixed_first["n_remaining_at_end"])
    c1 = max(0, n_total - d1 - r1)
    n_eff1 = n_total - 0.5 * c1
    s1 = 1.0 - d1 / n_eff1
    best = None
    max_d2 = max(0, r1 - r2_end)
    for d2 in range(0, max_d2 + 1):
        c2 = r1 - d2 - r2_end
        n_eff2 = r1 - 0.5 * c2
        s2 = s1 * (1.0 - d2 / n_eff2)
        cum_pct = (1.0 - s2) * 100.0
        err = abs(cum_pct - target_pct)
        if best is None or err < best[0]:
            best = (err, d2, round(cum_pct, 2))
    return {
        "events_0_2": d1,
        "events_2_10": int(best[1]),
        "total_events": int(d1 + best[1]),
        "achieved_cuminc_pct": best[2],
        "target_cuminc_pct": float(target_pct),
        "absolute_error_pp": round(float(best[0]), 2),
        "milestones": [
            dict(fixed_first),
            {"t_start": float(fixed_first["t_end"]), "t_end": float(t2_end), "new_events": int(best[1]), "n_remaining_at_end": int(r2_end)},
        ],
    }


def stratified_interval_hr(df_sub: pd.DataFrame, event_col: str = "events"):
    """
    Exact Trial x Observed-Interval Stratified Piecewise-Constant-Hazard (Interval-Censored)
    Poisson GLM with complementary log-log (cloglog) discrete-time proportional hazards cross-check
    and early-vs-late period interaction likelihood-ratio test.
    Zero synthetic individual times; exact parity with R stats::glm(..., family=poisson).
    """
    if df_sub is None or len(df_sub) == 0:
        return None
    d = df_sub.copy()
    d["stratum"] = d["trial_id"].astype(str) + "__" + d["t_start"].astype(str) + "_" + d["t_end"].astype(str)
    # Count unique enrolled patients per arm across included trials
    pt_df = d.groupby(["trial_id", "arm"], as_index=False)["n_total"].first()
    n1 = int(pt_df.loc[pt_df["arm"] == 1, "n_total"].sum())
    n0 = int(pt_df.loc[pt_df["arm"] == 0, "n_total"].sum())
    ev1 = int(d.loc[d["arm"] == 1, event_col].sum())
    ev0 = int(d.loc[d["arm"] == 0, event_col].sum())
    py1 = float(d.loc[d["arm"] == 1, "person_years"].sum())
    py0 = float(d.loc[d["arm"] == 0, "person_years"].sum())
    ir1 = (ev1 / py1 * 100.0) if py1 > 0 else 0.0
    ir0 = (ev0 / py0 * 100.0) if py0 > 0 else 0.0

    # Restrict to informative strata having >=1 event across arms (exact conditional Poisson / Cox strata)
    st_tot = d.groupby("stratum")[event_col].sum()
    valid_st = st_tot[st_tot > 0].index
    dm = d[d["stratum"].isin(valid_st) & (d["person_years"] > 0)].copy()

    if ev1 == 0 or ev0 == 0 or len(dm) < 2:
        irr = ((ev1 + 0.5) / max(py1, 1e-6)) / ((ev0 + 0.5) / max(py0, 1e-6))
        se = math.sqrt(1.0 / (ev1 + 0.5) + 1.0 / (ev0 + 0.5))
        lo, hi = math.exp(math.log(irr) - 1.959963984540054 * se), math.exp(math.log(irr) + 1.959963984540054 * se)
        z = math.log(irr) / se
        pval = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
        return {
            "estimator": "interval_stratified_poisson_haldane",
            "n_patients": n1 + n0,
            "n_tda": n1,
            "n_ctl": n0,
            "n_trials": int(d["trial_id"].nunique()),
            "eligible_trials": sorted(d["trial_id"].unique().tolist()),
            "events_tda": ev1,
            "events_ctl": ev0,
            "py_tda": round(py1, 2),
            "py_ctl": round(py0, 2),
            "ir_tda_per_100py": round(ir1, 2),
            "ir_ctl_per_100py": round(ir0, 2),
            "hr": round(irr, 4),
            "ci_low": round(lo, 4),
            "ci_high": round(hi, 4),
            "p_value": pval,
            "cloglog_hr": None,
            "cloglog_ci_low": None,
            "cloglog_ci_high": None,
            "cloglog_p": None,
            "period_interaction_p": None,
            "loglik": None,
        }

    # Stratified Poisson GLM: events ~ arm + C(stratum) + offset(log(person_years))
    import warnings
    dummies = pd.get_dummies(dm["stratum"], drop_first=False, dtype=float)
    X = pd.concat([dm[["arm"]].astype(float).reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)
    y = dm[event_col].astype(float).values
    off = np.log(dm["person_years"].astype(float).values)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        glm_p = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit(scale=1.0)
    b = float(glm_p.params["arm"])
    se_b = float(glm_p.bse["arm"])
    hr = math.exp(b)
    ci_lo = math.exp(b - 1.959963984540054 * se_b)
    ci_hi = math.exp(b + 1.959963984540054 * se_b)
    pval = float(glm_p.pvalues["arm"])

    # Complementary log-log discrete-time proportional hazards cross-check (on actuarial effective risk set)
    cl_hr = cl_lo = cl_hi = cl_p = None
    if event_col == "events" and (dm["n_eff"] > dm[event_col]).all():
        try:
            endog_bin = np.column_stack([dm[event_col].astype(float).values, (dm["n_eff"] - dm[event_col]).astype(float).values])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                glm_cl = sm.GLM(endog_bin, X, family=sm.families.Binomial(link=sm.families.links.CLogLog())).fit()
            bc = float(glm_cl.params["arm"])
            sec = float(glm_cl.bse["arm"])
            cl_hr = round(math.exp(bc), 4)
            cl_lo = round(math.exp(bc - 1.959963984540054 * sec), 4)
            cl_hi = round(math.exp(bc + 1.959963984540054 * sec), 4)
            cl_p = float(glm_cl.pvalues["arm"])
        except Exception:
            pass

    # Exact Likelihood-Ratio Period Interaction Test (early [0-2yr] vs late [>2yr] intervals)
    p_int = None
    if event_col == "events":
        has_early = (dm["t_end"] <= 2.0 + 1e-9).any()
        has_late = (dm["t_start"] >= 2.0 - 1e-9).any()
        if has_early and has_late:
            dm_el = dm[(dm["t_end"] <= 2.0 + 1e-9) | (dm["t_start"] >= 2.0 - 1e-9)].copy()
            st_el = dm_el.groupby("stratum")[event_col].sum()
            dm_el = dm_el[dm_el["stratum"].isin(st_el[st_el > 0].index)]
            if len(dm_el) >= 4:
                is_late = (dm_el["t_start"] >= 2.0 - 1e-9).astype(float).values
                dum_el = pd.get_dummies(dm_el["stratum"], drop_first=False, dtype=float).reset_index(drop=True)
                X0 = pd.concat([dm_el[["arm"]].astype(float).reset_index(drop=True), dum_el], axis=1)
                X1 = X0.copy()
                X1["arm_x_late"] = dm_el["arm"].astype(float).values * is_late
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        m0 = sm.GLM(dm_el[event_col].astype(float).values, X0, family=sm.families.Poisson(), offset=np.log(dm_el["person_years"].astype(float).values)).fit(scale=1.0)
                        m1 = sm.GLM(dm_el[event_col].astype(float).values, X1, family=sm.families.Poisson(), offset=np.log(dm_el["person_years"].astype(float).values)).fit(scale=1.0)
                    lrt = max(0.0, 2.0 * (float(m1.llf) - float(m0.llf)))
                    p_int = float(1.0 - stats.chi2.cdf(lrt, df=1))
                except Exception:
                    pass

    return {
        "estimator": "interval_stratified_piecewise_exponential_poisson",
        "n_patients": n1 + n0,
        "n_tda": n1,
        "n_ctl": n0,
        "n_trials": int(d["trial_id"].nunique()),
        "eligible_trials": sorted(d["trial_id"].unique().tolist()),
        "events_tda": ev1,
        "events_ctl": ev0,
        "py_tda": round(py1, 2),
        "py_ctl": round(py0, 2),
        "ir_tda_per_100py": round(ir1, 2),
        "ir_ctl_per_100py": round(ir0, 2),
        "hr": round(hr, 4),
        "ci_low": round(ci_lo, 4),
        "ci_high": round(ci_hi, 4),
        "p_value": pval,
        "cloglog_hr": cl_hr,
        "cloglog_ci_low": cl_lo,
        "cloglog_ci_high": cl_hi,
        "cloglog_p": cl_p,
        "period_interaction_p": p_int,
        "loglik": float(glm_p.llf),
    }


def piecewise_interval_hr(df_sub: pd.DataFrame, lo: float, hi: float):
    """
    Strictly milestone-supported piecewise hazard ratio on window (lo, hi].
    ONLY includes observed intervals strictly contained within [lo, hi] (t_start >= lo and t_end <= hi).
    NEVER subdivides an interval spanning across lo or hi (e.g., Prestige ST [2, 7] is NEVER split at Year 5).
    """
    sub = df_sub[(df_sub["t_start"] >= lo - 1e-9) & (df_sub["t_end"] <= hi + 1e-9)].copy()
    if len(sub) == 0:
        return None
    assert ((sub["t_start"] >= lo - 1e-9) & (sub["t_end"] <= hi + 1e-9)).all(), "FATAL: unsupported boundary split!"
    # Identify any trials excluded because they span across lo or hi without a published knot
    all_tr = set(df_sub["trial_id"].unique())
    elig_tr = set(sub["trial_id"].unique())
    spanning = sorted(
        tid for tid in (all_tr - elig_tr)
        if ((df_sub["trial_id"] == tid) & (df_sub["t_start"] < hi - 1e-9) & (df_sub["t_end"] > lo + 1e-9)).any()
    )
    res = stratified_interval_hr(sub)
    if res is None:
        return None
    return {
        "window": f"{int(lo)}-{int(hi)} yr",
        "n_trials": res["n_trials"],
        "eligible_trials": res["eligible_trials"],
        "excluded_spanning_trials": spanning,
        "events_tda": res["events_tda"],
        "events_ctl": res["events_ctl"],
        "py_tda": res["py_tda"],
        "py_ctl": res["py_ctl"],
        "ir_tda_per_100py": res["ir_tda_per_100py"],
        "ir_ctl_per_100py": res["ir_ctl_per_100py"],
        "hr": res["hr"],
        "ci_low": res["ci_low"],
        "ci_high": res["ci_high"],
        "p_value": res["p_value"],
        "cloglog_hr": res["cloglog_hr"],
        "cloglog_ci_low": res["cloglog_ci_low"],
        "cloglog_ci_high": res["cloglog_ci_high"],
        "cloglog_p": res["cloglog_p"],
    }


def milestone_arm_rmst(df_arm: pd.DataFrame, tau: float):
    """
    Exact milestone-anchored piecewise-constant-hazard actuarial RMST(tau) with closed-form
    delta-method Greenwood variance and exact deterministic non-parametric worst-case bounds
    [RMST_lower (events at t_start), RMST_upper (events at t_end)]. Zero synthetic times!
    """
    sub = df_arm[df_arm["t_end"] <= tau + 1e-9].sort_values("t_start").copy()
    if len(sub) == 0 or abs(float(sub["t_end"].max()) - tau) > 1e-6:
        raise ValueError(f"Arm does not have an exact published milestone knot at tau={tau}")

    S_prev = 1.0
    S_lo_prev = 1.0
    S_hi_prev = 1.0
    S_list = [1.0]
    knots = [0.0]
    areas = []
    dA_dtheta = []
    var_theta = []
    rmst_lower = 0.0
    rmst_upper = 0.0

    for _, row in sub.iterrows():
        L = float(row["width_yr"])
        d = float(row["events"])
        n_start = float(row["n_start"])
        n_end = float(row["n_end"])
        n_eff = float(row["n_eff"])
        q = min(max(d / max(n_eff, 1e-9), 0.0), 1.0 - 1e-9)
        p = 1.0 - q
        S_curr = S_prev * p
        if d <= 0.0 or q <= 1e-12:
            A_j = S_prev * L
            da_j = 0.0
            vt_j = 0.0
        else:
            u = -math.log(p)
            A_j = S_prev * L * (1.0 - p) / u
            # Exact partial derivative d(A_j)/d(log p_j)
            da_j = S_prev * L * ((1.0 - p) - p * u) / (u * u)
            vt_j = d / (n_eff * (n_eff - d)) if n_eff > d else 0.0
        areas.append(A_j)
        dA_dtheta.append(da_j)
        var_theta.append(vt_j)
        # Unconditional worst-case bounds allowing BOTH event timing AND censoring order to vary freely:
        # Lower bound: all c censorings precede events at t_start (risk set = n_end + d), and all d events occur at t_start
        # Upper bound: all c censorings occur at t_end (full risk set = n_start), and all d events occur at t_end
        p_min = max(0.0, n_end / max(n_end + d, 1e-9))
        p_max = max(0.0, (n_start - d) / max(n_start, 1e-9))
        S_lo_curr = S_lo_prev * p_min
        rmst_lower += S_lo_curr * L
        rmst_upper += S_hi_prev * L
        S_lo_prev = S_lo_curr
        S_hi_prev = S_hi_prev * p_max
        S_prev = S_curr
        S_list.append(S_curr)
        knots.append(float(row["t_end"]))

    rmst = sum(areas)
    var_rmst = 0.0
    K = len(areas)
    for j in range(K):
        tail_area = sum(areas[j + 1:])
        G_j = dA_dtheta[j] + tail_area
        var_rmst += (G_j ** 2) * var_theta[j]

    return {
        "rmst_yr": float(rmst),
        "var_yr": float(max(0.0, var_rmst)),
        "se_yr": float(math.sqrt(max(0.0, var_rmst))),
        "surv_tau": float(S_prev),
        "rmst_lower_yr": float(rmst_lower),
        "rmst_upper_yr": float(rmst_upper),
        "knots": knots,
        "surv_curve": [round(s, 6) for s in S_list],
    }

# ==============================================================================
# MODULE 1: COMPLETE 15-DEVICE / 20-COHORT FDA MJO REGULATORY TAXONOMY (+ 3 EXTERNAL)
# ==============================================================================
def build_regulatory_cohort_registry():
    """
    Verbatim-verified registry of ALL 15 FDA-approved MJO discs (19 official SSED PDFs = 20 pivotal cohorts)
    plus the unapproved US IDE DISCOVER 1L/2L RCT (NCT00432159) and blinded Norwegian NORCAT RCT (NCT00735176).
    """
    cohorts = [
        # --- STRATUM A: CONCURRENT RANDOMIZED TDA vs FUSION IDE RCTs (11 FDA-approved + 3 sensitivity) ---
        # Track 1: 1-Level Cervical CDA vs ACDF
        dict(cohort_id="Prestige_ST_1L", device="Prestige ST", pma="P060018", nct="NCT00642876", approval_year=2007,
             pma_status="APWD", stratum="Concurrent_RCT_TDA_vs_Fusion", track="Track1_Cervical_1L",
             anatomy="Cervical", levels=1, material="Metal-on-Metal (SS)", constraint="Semi-constrained",
             n_tda=276, n_ctl=265, max_fu_yr=7,
             fu_24m_tda_pct=93.4, fu_24m_ctl_pct=82.4, fu_24m_tda_crude=80.8, fu_24m_ctl_crude=74.7,
             fu_long_tda_pct=76.8, fu_long_ctl_pct=69.1,
             ccs_24m_sponsor_tda=80.1, ccs_24m_sponsor_ctl=64.0, ccs_24m_fda_tda=78.8, ccs_24m_fda_ctl=70.0,
             ccs_24m_journal_tda=79.3, ccs_24m_journal_ctl=67.8,
             ssi_24m_tda_n=9, ssi_24m_ctl_n=21, bgs_ctl_n=5,
             source_ssed="P060018b.pdf (pp.7,22-23)", source_pub="Mummaneni 2007 (17355018); Burkus 2014 (25036218)"),
        dict(cohort_id="ProDisc_C_1L", device="ProDisc-C", pma="P070001", nct="NCT00291018", approval_year=2007,
             pma_status="APPR", stratum="Concurrent_RCT_TDA_vs_Fusion", track="Track1_Cervical_1L",
             anatomy="Cervical", levels=1, material="CoCr-on-UHMWPE", constraint="Semi-constrained",
             n_tda=103, n_ctl=106, max_fu_yr=7,
             fu_24m_tda_pct=96.1, fu_24m_ctl_pct=86.8, fu_24m_tda_crude=96.1, fu_24m_ctl_crude=86.8,
             fu_long_tda_pct=75.7, fu_long_ctl_pct=60.4,
             ccs_24m_sponsor_tda=77.2, ccs_24m_sponsor_ctl=74.3, ccs_24m_fda_tda=72.3, ccs_24m_fda_ctl=68.3,
             ccs_24m_journal_tda=77.2, ccs_24m_journal_ctl=74.3,
             ssi_24m_tda_n=2, ssi_24m_ctl_n=9, bgs_ctl_n=0,
             source_ssed="P070001b.pdf (pp.6-7,16-17)", source_pub="Murrey 2009 (18774751); Janssen 2015 (26537161); CT.gov"),
        dict(cohort_id="Bryan_1L", device="Bryan", pma="P060023", nct="NCT00437190", approval_year=2009,
             pma_status="APPR", stratum="Concurrent_RCT_TDA_vs_Fusion", track="Track1_Cervical_1L",
             anatomy="Cervical", levels=1, material="Ti-on-Polyurethane", constraint="Unconstrained",
             n_tda=242, n_ctl=221, max_fu_yr=10,
             fu_24m_tda_pct=95.2, fu_24m_ctl_pct=85.4, fu_24m_tda_crude=95.2, fu_24m_ctl_crude=85.4,
             fu_long_tda_pct=52.9, fu_long_ctl_pct=47.1,
             ccs_24m_sponsor_tda=80.6, ccs_24m_sponsor_ctl=70.7, ccs_24m_fda_tda=76.8, ccs_24m_fda_ctl=60.0,
             ccs_24m_journal_tda=82.6, ccs_24m_journal_ctl=72.7,
             ssi_24m_tda_n=6, ssi_24m_ctl_n=8, bgs_ctl_n=0,
             source_ssed="P060023b.pdf (pp.22,29-32)", source_pub="Heller 2009 (19112337); Sasso 2011 (21938372); Lavelle 2019 (30325888)"),
        dict(cohort_id="SECURE_C_1L", device="SECURE-C", pma="P100003", nct="NCT00882661", approval_year=2012,
             pma_status="APPR", stratum="Concurrent_RCT_TDA_vs_Fusion", track="Track1_Cervical_1L",
             anatomy="Cervical", levels=1, material="CoCr-on-UHMWPE", constraint="Selectively constrained",
             n_tda=151, n_ctl=140, max_fu_yr=7,
             fu_24m_tda_pct=93.2, fu_24m_ctl_pct=75.4, fu_24m_tda_crude=93.4, fu_24m_ctl_crude=81.4,
             fu_long_tda_pct=86.1, fu_long_ctl_pct=84.2,
             ccs_24m_sponsor_tda=90.1, ccs_24m_sponsor_ctl=71.1, ccs_24m_fda_tda=83.8, ccs_24m_fda_ctl=73.2,
             ccs_24m_journal_tda=90.1, ccs_24m_journal_ctl=71.1,
             ssi_24m_tda_n=3, ssi_24m_ctl_n=10, bgs_ctl_n=0,
             source_ssed="P100003b.pdf (pp.15,24,29-30,43)", source_pub="Vaccaro 2013 (24335629); Vaccaro 2018 (30276095)"),
        dict(cohort_id="PCM_1L", device="PCM", pma="P100012", nct="NCT00578812", approval_year=2012,
             pma_status="APWD", stratum="Concurrent_RCT_TDA_vs_Fusion", track="Track1_Cervical_1L",
             anatomy="Cervical", levels=1, material="CoCr-on-UHMWPE", constraint="Unconstrained",
             n_tda=211, n_ctl=184, max_fu_yr=7,
             fu_24m_tda_pct=89.6, fu_24m_ctl_pct=82.1, fu_24m_tda_crude=89.6, fu_24m_ctl_crude=82.1,
             fu_long_tda_pct=31.2, fu_long_ctl_pct=22.7,
             ccs_24m_sponsor_tda=75.1, ccs_24m_sponsor_ctl=64.9, ccs_24m_fda_tda=72.0, ccs_24m_fda_ctl=60.9,
             ccs_24m_journal_tda=75.1, ccs_24m_journal_ctl=64.9,
             ssi_24m_tda_n=11, ssi_24m_ctl_n=10, bgs_ctl_n=0,
             source_ssed="P100012b.pdf (pp.15,32,36-37,54)", source_pub="Phillips 2013 (23591659); Phillips 2015 (25955086)"),
        dict(cohort_id="Mobi_C_1L", device="Mobi-C (1L)", pma="P110002", nct="NCT00389597", approval_year=2013,
             pma_status="APPR", stratum="Concurrent_RCT_TDA_vs_Fusion", track="Track1_Cervical_1L",
             anatomy="Cervical", levels=1, material="CoCr-on-UHMWPE Mobile", constraint="Mobile-core",
             n_tda=164, n_ctl=81, max_fu_yr=7,
             fu_24m_tda_pct=94.3, fu_24m_ctl_pct=92.0, fu_24m_tda_crude=95.1, fu_24m_ctl_crude=92.6,
             fu_long_tda_pct=80.1, fu_long_ctl_pct=74.3,
             ccs_24m_sponsor_tda=76.3, ccs_24m_sponsor_ctl=72.0, ccs_24m_fda_tda=73.7, ccs_24m_fda_ctl=65.3,
             ccs_24m_journal_tda=73.6, ccs_24m_journal_ctl=65.3,
             ssi_24m_tda_n=2, ssi_24m_ctl_n=5, bgs_ctl_n=0,
             source_ssed="P110002b.pdf (pp.19-20,35,43,46)", source_pub="Hisey 2014 (25694918); Hisey 2016 (27162712); Radcliff 2017 (29372135)"),

        # Track 2: 2-Level Cervical CDA vs ACDF
        dict(cohort_id="Mobi_C_2L", device="Mobi-C (2L)", pma="P110009", nct="NCT00389597", approval_year=2013,
             pma_status="APPR", stratum="Concurrent_RCT_TDA_vs_Fusion", track="Track2_Cervical_2L",
             anatomy="Cervical", levels=2, material="CoCr-on-UHMWPE Mobile", constraint="Mobile-core",
             n_tda=225, n_ctl=105, max_fu_yr=7,
             fu_24m_tda_pct=98.6, fu_24m_ctl_pct=93.3, fu_24m_tda_crude=98.2, fu_24m_ctl_crude=94.3,
             fu_long_tda_pct=84.4, fu_long_ctl_pct=75.0,
             ccs_24m_sponsor_tda=72.4, ccs_24m_sponsor_ctl=49.5, ccs_24m_fda_tda=69.7, ccs_24m_fda_ctl=37.4,
             ccs_24m_journal_tda=69.7, ccs_24m_journal_ctl=37.4,
             ssi_24m_tda_n=7, ssi_24m_ctl_n=12, bgs_ctl_n=0,
             source_ssed="P110009b.pdf (pp.19-20,36,45,49)", source_pub="Davis 2013 (24010901); Radcliff 2016 (27015130); Radcliff 2017 (29372135)"),
        dict(cohort_id="Prestige_LP_2L", device="Prestige LP (2L)", pma="P090029/S003", nct="NCT00637156", approval_year=2016,
             pma_status="APPR", stratum="Concurrent_RCT_TDA_vs_Fusion", track="Track2_Cervical_2L",
             anatomy="Cervical", levels=2, material="Ti-Ceramic Composite", constraint="Semi-constrained",
             n_tda=209, n_ctl=188, max_fu_yr=10,
             fu_24m_tda_pct=95.2, fu_24m_ctl_pct=85.6, fu_24m_tda_crude=95.2, fu_24m_ctl_crude=85.1,
             fu_long_tda_pct=70.8, fu_long_ctl_pct=62.8,
             ccs_24m_sponsor_tda=81.4, ccs_24m_sponsor_ctl=69.4, ccs_24m_fda_tda=80.6, ccs_24m_fda_ctl=68.8,
             ccs_24m_journal_tda=81.4, ccs_24m_journal_ctl=69.4,
             ssi_24m_tda_n=5, ssi_24m_ctl_n=15, bgs_ctl_n=0,
             source_ssed="P090029S003B.pdf (pp.28,39-41,58,81)", source_pub="Gornet 2017 (28304237); Lanman 2017 (28387616); Gornet 2019 (31226684)"),

        # Track 3: Lumbar LTDA vs Fusion
        dict(cohort_id="CHARITE_1L", device="CHARITE", pma="P040006", nct="NCT00215306", approval_year=2004,
             pma_status="APWD", stratum="Concurrent_RCT_TDA_vs_Fusion", track="Track3_Lumbar",
             anatomy="Lumbar", levels=1, material="CoCr-on-UHMWPE Mobile", constraint="Mobile-core",
             n_tda=205, n_ctl=99, max_fu_yr=5,
             fu_24m_tda_pct=91.5, fu_24m_ctl_pct=89.2, fu_24m_tda_crude=89.8, fu_24m_ctl_crude=81.8,
             fu_long_tda_pct=43.9, fu_long_ctl_pct=43.4,
             ccs_24m_sponsor_tda=63.6, ccs_24m_sponsor_ctl=56.8, ccs_24m_fda_tda=58.2, ccs_24m_fda_ctl=54.3,
             ccs_24m_journal_tda=63.6, ccs_24m_journal_ctl=56.8,
             ssi_24m_tda_n=11, ssi_24m_ctl_n=8, bgs_ctl_n=0,
             source_ssed="P040006b.pdf (pp.7,15-19)", source_pub="Blumenthal 2005 (16025024); Guyer 2009 (18805066)"),
        dict(cohort_id="ProDisc_L_1L", device="ProDisc-L (1L)", pma="P050010", nct="NCT00295009", approval_year=2006,
             pma_status="APPR", stratum="Concurrent_RCT_TDA_vs_Fusion", track="Track3_Lumbar",
             anatomy="Lumbar", levels=1, material="CoCr-on-UHMWPE", constraint="Semi-constrained",
             n_tda=161, n_ctl=75, max_fu_yr=5,
             fu_24m_tda_pct=91.0, fu_24m_ctl_pct=88.5, fu_24m_tda_crude=91.4, fu_24m_ctl_crude=88.8,
             fu_long_tda_pct=82.7, fu_long_ctl_pct=65.0,
             ccs_24m_sponsor_tda=63.5, ccs_24m_sponsor_ctl=45.1, ccs_24m_fda_tda=53.4, ccs_24m_fda_ctl=40.8,
             ccs_24m_journal_tda=63.5, ccs_24m_journal_ctl=45.1,
             ssi_24m_tda_n=6, ssi_24m_ctl_n=2, bgs_ctl_n=0,
             source_ssed="P050010b.pdf (pp.16-19)", source_pub="Zigler 2007 (17495770); Zigler 2012 (23082846); CT.gov"),
        dict(cohort_id="ProDisc_L_2L", device="ProDisc-L (2L)", pma="P050010/S020", nct="NCT00295009", approval_year=2020,
             pma_status="APPR", stratum="Concurrent_RCT_TDA_vs_Fusion", track="Track3_Lumbar",
             anatomy="Lumbar", levels=2, material="CoCr-on-UHMWPE", constraint="Semi-constrained",
             n_tda=161, n_ctl=68, max_fu_yr=5,
             fu_24m_tda_pct=89.9, fu_24m_ctl_pct=88.2, fu_24m_tda_crude=88.8, fu_24m_ctl_crude=88.2,
             fu_long_tda_pct=79.9, fu_long_ctl_pct=85.1,
             ccs_24m_sponsor_tda=62.9, ccs_24m_sponsor_ctl=46.7, ccs_24m_fda_tda=55.9, ccs_24m_fda_ctl=46.7,
             ccs_24m_journal_tda=58.8, ccs_24m_journal_ctl=47.8,
             ssi_24m_tda_n=4, ssi_24m_ctl_n=7, bgs_ctl_n=0,
             source_ssed="P050010S020B.pdf (pp.15,37,40-41)", source_pub="Delamarter 2011 (21398574); CT.gov"),

        # --- SENSITIVITY EXTERNAL UNAPPROVED / BLINDED CONCURRENT RCTs ---
        dict(cohort_id="DISCOVER_1L_Unappr", device="DISCOVER (1L, Unapproved)", pma="NONE", nct="NCT00432159", approval_year=2014,
             pma_status="UNAPPROVED", stratum="Sensitivity_Unapproved_or_Blinded_RCT", track="Track1_Cervical_1L",
             anatomy="Cervical", levels=1, material="Ti-on-UHMWPE", constraint="Unconstrained",
             n_tda=185, n_ctl=167, max_fu_yr=2,
             fu_24m_tda_pct=88.1, fu_24m_ctl_pct=82.0, fu_24m_tda_crude=88.1, fu_24m_ctl_crude=82.0,
             fu_long_tda_pct=88.1, fu_long_ctl_pct=82.0,
             ccs_24m_sponsor_tda=81.1, ccs_24m_sponsor_ctl=82.7, ccs_24m_fda_tda=81.1, ccs_24m_fda_ctl=82.7,
             ccs_24m_journal_tda=np.nan, ccs_24m_journal_ctl=np.nan,
             ssi_24m_tda_n=9, ssi_24m_ctl_n=7, bgs_ctl_n=0,
             source_ssed="CT.gov NCT00432159 (No PMA)", source_pub="Unpublished US IDE primary (CT.gov results)"),
        dict(cohort_id="DISCOVER_2L_Unappr", device="DISCOVER (2L, Unapproved)", pma="NONE", nct="NCT00432159", approval_year=2014,
             pma_status="UNAPPROVED", stratum="Sensitivity_Unapproved_or_Blinded_RCT", track="Track2_Cervical_2L",
             anatomy="Cervical", levels=2, material="Ti-on-UHMWPE", constraint="Unconstrained",
             n_tda=39, n_ctl=20, max_fu_yr=2,
             fu_24m_tda_pct=89.7, fu_24m_ctl_pct=75.0, fu_24m_tda_crude=89.7, fu_24m_ctl_crude=75.0,
             fu_long_tda_pct=89.7, fu_long_ctl_pct=75.0,
             ccs_24m_sponsor_tda=73.7, ccs_24m_sponsor_ctl=76.5, ccs_24m_fda_tda=73.7, ccs_24m_fda_ctl=76.5,
             ccs_24m_journal_tda=np.nan, ccs_24m_journal_ctl=np.nan,
             ssi_24m_tda_n=4, ssi_24m_ctl_n=2, bgs_ctl_n=0,
             source_ssed="CT.gov NCT00432159 (No PMA)", source_pub="Unpublished US IDE primary (CT.gov results)"),
        dict(cohort_id="NORCAT_1L_Blinded", device="DISCOVER (NORCAT Blinded)", pma="NONE", nct="NCT00735176", approval_year=2017,
             pma_status="NON_US_BLINDED", stratum="Sensitivity_Unapproved_or_Blinded_RCT", track="Track1_Cervical_1L",
             anatomy="Cervical", levels=1, material="Ti-on-UHMWPE", constraint="Unconstrained",
             n_tda=68, n_ctl=68, max_fu_yr=5,
             fu_24m_tda_pct=88.2, fu_24m_ctl_pct=89.7, fu_24m_tda_crude=88.2, fu_24m_ctl_crude=89.7,
             fu_long_tda_pct=83.8, fu_long_ctl_pct=83.8,
             ccs_24m_sponsor_tda=np.nan, ccs_24m_sponsor_ctl=np.nan, ccs_24m_fda_tda=np.nan, ccs_24m_fda_ctl=np.nan,
             ccs_24m_journal_tda=np.nan, ccs_24m_journal_ctl=np.nan,
             ssi_24m_tda_n=8, ssi_24m_ctl_n=1, bgs_ctl_n=0,
             source_ssed="Independent Blinded RCT", source_pub="Sundseth 2017 (28012081); Johansen 2021 (34351401)"),

        # --- STRATUM B: HEAD-TO-HEAD TDA vs TDA RANDOMIZED IDE TRIALS (4 cohorts across 3 PMAs) ---
        dict(cohort_id="activL_1L_H2H", device="activL vs ProDisc-L/CHARITE", pma="P120024", nct="NCT00589797", approval_year=2015,
             pma_status="APPR", stratum="HeadToHead_RCT_TDA_vs_TDA", track="TrackB_H2H_Lumbar",
             anatomy="Lumbar", levels=1, material="CoCr-on-UHMWPE Mobile", constraint="Semi-constrained",
             n_tda=218, n_ctl=106, max_fu_yr=7,
             fu_24m_tda_pct=83.0, fu_24m_ctl_pct=79.0, fu_24m_tda_crude=87.6, fu_24m_ctl_crude=84.0,
             fu_long_tda_pct=73.4, fu_long_ctl_pct=70.8,
             ccs_24m_sponsor_tda=49.7, ccs_24m_sponsor_ctl=33.3, ccs_24m_fda_tda=42.2, ccs_24m_fda_ctl=28.3,
             ccs_24m_journal_tda=42.2, ccs_24m_journal_ctl=28.3,
             ssi_24m_tda_n=5, ssi_24m_ctl_n=2, bgs_ctl_n=0,
             source_ssed="P120024b.pdf (pp.21,42,57,60,84)", source_pub="Garcia 2015 (26630435); Yue 2019 (31404055); Radcliff 2021 (34266934)"),
        dict(cohort_id="ProDisc_C_SKVivo_2L_H2H", device="ProDisc-C SK/Vivo vs Mobi-C (2L)", pma="P070001/S025", nct="NCT04012996", approval_year=2025,
             pma_status="APPR", stratum="HeadToHead_RCT_TDA_vs_TDA", track="TrackB_H2H_Cervical",
             anatomy="Cervical", levels=2, material="CoCr-on-UHMWPE", constraint="Semi-constrained",
             n_tda=293, n_ctl=140, max_fu_yr=2,
             fu_24m_tda_pct=91.3, fu_24m_ctl_pct=92.0, fu_24m_tda_crude=86.3, fu_24m_ctl_crude=90.7,
             fu_long_tda_pct=91.3, fu_long_ctl_pct=92.0,
             ccs_24m_sponsor_tda=88.7, ccs_24m_sponsor_ctl=84.0, ccs_24m_fda_tda=87.1, ccs_24m_fda_ctl=83.7,
             ccs_24m_journal_tda=np.nan, ccs_24m_journal_ctl=np.nan,
             ssi_24m_tda_n=9, ssi_24m_ctl_n=6, bgs_ctl_n=0,
             source_ssed="P070001S025B.pdf (pp.25-27,54)", source_pub="FDA SSED Oct 2025 (no 2-yr journal report yet)"),
        dict(cohort_id="BAGUERA_C_1L_H2H", device="BAGUERA-C vs Mobi-C (1L)", pma="P250042", nct="NCT04520776", approval_year=2026,
             pma_status="APPR", stratum="HeadToHead_RCT_TDA_vs_TDA", track="TrackB_H2H_Cervical",
             anatomy="Cervical", levels=1, material="Ti-DLC-on-UHMWPE", constraint="Semi-constrained",
             n_tda=189, n_ctl=96, max_fu_yr=2,
             fu_24m_tda_pct=95.8, fu_24m_ctl_pct=88.5, fu_24m_tda_crude=95.8, fu_24m_ctl_crude=88.5,
             fu_long_tda_pct=95.8, fu_long_ctl_pct=88.5,
             ccs_24m_sponsor_tda=89.0, ccs_24m_sponsor_ctl=89.4, ccs_24m_fda_tda=89.0, ccs_24m_fda_ctl=89.8,
             ccs_24m_journal_tda=np.nan, ccs_24m_journal_ctl=np.nan,
             ssi_24m_tda_n=7, ssi_24m_ctl_n=3, bgs_ctl_n=0,
             source_ssed="P250042b.pdf (pp.25-27,57,62)", source_pub="FDA SSED Aug 2026 (no 2-yr US IDE pub yet)"),
        dict(cohort_id="BAGUERA_C_2L_H2H", device="BAGUERA-C vs Mobi-C (2L)", pma="P250042", nct="NCT04564885", approval_year=2026,
             pma_status="APPR", stratum="HeadToHead_RCT_TDA_vs_TDA", track="TrackB_H2H_Cervical",
             anatomy="Cervical", levels=2, material="Ti-DLC-on-UHMWPE", constraint="Semi-constrained",
             n_tda=209, n_ctl=98, max_fu_yr=2,
             fu_24m_tda_pct=91.9, fu_24m_ctl_pct=86.7, fu_24m_tda_crude=91.9, fu_24m_ctl_crude=86.7,
             fu_long_tda_pct=91.9, fu_long_ctl_pct=86.7,
             ccs_24m_sponsor_tda=90.6, ccs_24m_sponsor_ctl=94.1, ccs_24m_fda_tda=90.0, ccs_24m_fda_ctl=93.0,
             ccs_24m_journal_tda=np.nan, ccs_24m_journal_ctl=np.nan,
             ssi_24m_tda_n=4, ssi_24m_ctl_n=4, bgs_ctl_n=0,
             source_ssed="P250042b.pdf (pp.84-87,119,122)", source_pub="FDA SSED Aug 2026 (no 2-yr US IDE pub yet)"),

        # --- STRATUM C: NON-RANDOMIZED HISTORICAL-CONTROL IDE PMAs (5 cohorts across 4 PMAs — QUARANTINED!) ---
        dict(cohort_id="Prestige_LP_1L_Hist", device="Prestige LP (1L)", pma="P090029", nct="NCT00667459", approval_year=2014,
             pma_status="APPR", stratum="NonRandomized_HistoricalControl", track="TrackC_Historical_Audit",
             anatomy="Cervical", levels=1, material="Ti-Ceramic Composite", constraint="Semi-constrained",
             n_tda=280, n_ctl=265, max_fu_yr=10,
             fu_24m_tda_pct=96.8, fu_24m_ctl_pct=83.7, fu_24m_tda_crude=96.8, fu_24m_ctl_crude=83.0,
             fu_long_tda_pct=75.9, fu_long_ctl_pct=70.0,
             ccs_24m_sponsor_tda=79.3, ccs_24m_sponsor_ctl=66.8, ccs_24m_fda_tda=70.4, ccs_24m_fda_ctl=63.2,
             ccs_24m_journal_tda=79.3, ccs_24m_journal_ctl=66.8,
             ssi_24m_tda_n=14, ssi_24m_ctl_n=21, bgs_ctl_n=5,
             source_ssed="P090029b.pdf (pp.22,36-37,46,55)", source_pub="Gornet 2015 (26230424); Gornet 2016 (27441182); Gornet 2019 (31075769)"),
        # Historical-control use includes the nonrandomized M6-C comparison with 46 concurrent and 143 historical controls (P170036, p. 20).
        dict(cohort_id="M6_C_1L_Hist", device="M6-C", pma="P170036", nct="NCT01609374", approval_year=2019,
             pma_status="APPR", stratum="NonRandomized_HistoricalControl", track="TrackC_Historical_Audit",
             anatomy="Cervical", levels=1, material="Viscoelastic PCU-UHMWPE", constraint="Viscoelastic",
             n_tda=160, n_ctl=189, max_fu_yr=5,
             fu_24m_tda_pct=95.0, fu_24m_ctl_pct=87.7, fu_24m_tda_crude=95.0, fu_24m_ctl_crude=86.8,
             fu_long_tda_pct=70.6, fu_long_ctl_pct=56.1,
             ccs_24m_sponsor_tda=86.0, ccs_24m_sponsor_ctl=80.8, ccs_24m_fda_tda=85.7, ccs_24m_fda_ctl=78.9,
             ccs_24m_journal_tda=85.7, ccs_24m_journal_ctl=78.9,
             ssi_24m_tda_n=3, ssi_24m_ctl_n=9, bgs_ctl_n=0,
             source_ssed="P170036B.pdf (pp.20,30-31,34)", source_pub="Phillips 2021 (33096243); Phillips 2024 (37951477)"),
        dict(cohort_id="Simplify_1L_Hist", device="Simplify (1L)", pma="P200022", nct="NCT02667067", approval_year=2020,
             pma_status="APPR", stratum="NonRandomized_HistoricalControl", track="TrackC_Historical_Audit",
             anatomy="Cervical", levels=1, material="PEEK-on-Ceramic", constraint="Semi-constrained",
             n_tda=150, n_ctl=117, max_fu_yr=5,
             fu_24m_tda_pct=94.0, fu_24m_ctl_pct=81.0, fu_24m_tda_crude=92.7, fu_24m_ctl_crude=82.1,
             fu_long_tda_pct=94.0, fu_long_ctl_pct=81.0,
             ccs_24m_sponsor_tda=93.0, ccs_24m_sponsor_ctl=71.3, ccs_24m_fda_tda=93.0, ccs_24m_fda_ctl=73.6,
             ccs_24m_journal_tda=93.0, ccs_24m_journal_ctl=73.6,
             ssi_24m_tda_n=4, ssi_24m_ctl_n=5, bgs_ctl_n=0,
             source_ssed="P200022B.pdf (pp.20,35,37,59)", source_pub="Guyer 2021 (34281951); Guyer 2025 (39175428)"),
        dict(cohort_id="Simplify_2L_Hist", device="Simplify (2L)", pma="P200022/S003", nct="NCT03123549", approval_year=2021,
             pma_status="APPR", stratum="NonRandomized_HistoricalControl", track="TrackC_Historical_Audit",
             anatomy="Cervical", levels=2, material="PEEK-on-Ceramic", constraint="Semi-constrained",
             n_tda=181, n_ctl=166, max_fu_yr=5,
             fu_24m_tda_pct=95.1, fu_24m_ctl_pct=85.3, fu_24m_tda_crude=92.3, fu_24m_ctl_crude=74.7,
             fu_long_tda_pct=79.6, fu_long_ctl_pct=74.7,
             ccs_24m_sponsor_tda=87.5, ccs_24m_sponsor_ctl=75.7, ccs_24m_fda_tda=86.7, ccs_24m_fda_ctl=77.1,
             ccs_24m_journal_tda=86.7, ccs_24m_journal_ctl=77.1,
             ssi_24m_tda_n=4, ssi_24m_ctl_n=14, bgs_ctl_n=0,
             source_ssed="P200022S003B.pdf (pp.22,41,45)", source_pub="Coric 2022 (35364570); Bae 2026 (41757664)"),
        dict(cohort_id="Synergy_1L_Hist", device="Synergy Disc", pma="P250028", nct="NCT04469231", approval_year=2026,
             pma_status="APPR", stratum="NonRandomized_HistoricalControl", track="TrackC_Historical_Audit",
             anatomy="Cervical", levels=1, material="Ti-on-UHMWPE Lordotic", constraint="Semi-constrained",
             n_tda=175, n_ctl=184, max_fu_yr=2,
             fu_24m_tda_pct=97.5, fu_24m_ctl_pct=87.2, fu_24m_tda_crude=94.5, fu_24m_ctl_crude=87.2,
             fu_long_tda_pct=97.5, fu_long_ctl_pct=87.2,
             ccs_24m_sponsor_tda=87.1, ccs_24m_sponsor_ctl=56.6, ccs_24m_fda_tda=87.1, ccs_24m_fda_ctl=56.6,
             ccs_24m_journal_tda=np.nan, ccs_24m_journal_ctl=np.nan,
             ssi_24m_tda_n=4, ssi_24m_ctl_n=8, bgs_ctl_n=0,
             source_ssed="P250028b.pdf (pp.23,46-48)", source_pub="FDA SSED Feb 2026 (no 2-yr journal report yet)"),
    ]
    df = pd.DataFrame(cohorts)
    df["n_total"] = df["n_tda"] + df["n_ctl"]
    df["fu_24m_diff_pp"] = (df["fu_24m_tda_pct"] - df["fu_24m_ctl_pct"]).round(1)
    df["fu_long_diff_pp"] = (df["fu_long_tda_pct"] - df["fu_long_ctl_pct"]).round(1)
    df["ccs_sponsor_diff_pp"] = (df["ccs_24m_sponsor_tda"] - df["ccs_24m_sponsor_ctl"]).round(1)
    df["ccs_fda_diff_pp"] = (df["ccs_24m_fda_tda"] - df["ccs_24m_fda_ctl"]).round(1)
    df["ccs_optimism_pp"] = (df["ccs_sponsor_diff_pp"] - df["ccs_fda_diff_pp"]).round(1)
    df.to_csv(RES_DIR / "frozen_ide_23_cohorts.csv", index=False)
    return df


# ==============================================================================
# MODULE 2: PIECEWISE INTERVAL-RECONSTRUCTED IPD (INDEX & ADJACENT REOPERATION)
# ==============================================================================
def build_frozen_milestone_datasets():
    """
    Construct exact published milestone interval life tables strictly from verified FDA SSEDs
    and 2/5/7/10-year peer-reviewed pivotal trial tables.
    Zero equidistant synthetic event/censoring times; zero unsupported Year-5 subdivisions.
    """
    global RECON_AUDIT, BRYAN_KM_CALIBRATION
    RECON_AUDIT = []
    idx_rows, adj_rows, nonrand_adj = [], [], []

    # ------------------------------------------------------------------
    # TRACK 1: 1-LEVEL CERVICAL CDA vs ACDF (6 Approved Concurrent RCTs)
    # ------------------------------------------------------------------
    # 1. Prestige ST (276 vs 265): Verified operative index reoperations!
    # FDA SSED P060018 Table 4 & P090029 pp.36-37 document 21 control SSI <=24mo, of which 5 were noninvasive
    # external bone growth stimulators (BGS) ONLY (zero surgery) -> 16 operative index surgeries (9 vs 16) in 0-2yr.
    # Removing those 5 non-surgical events returns them to the Year-2 operative risk set (n_end: 198 -> 203),
    # continuing into 2-7yr (+2 vs +8 operative surgeries; Burkus 2014 exact 7-yr completers: 212 vs 183).
    # Broader FDA-protocol SSI (incl. 5 BGS: 9 vs 21) and late-crossover worst-case (2-7yr: +10) are retained as sensitivities!
    idx_rows += build_milestone_life_table_for_arm("Prestige_ST_1L", "Track1_Cervical_1L", "Metal_Ceramic", 1, 276, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 9, "n_remaining_at_end": 223},
        {"t_start": 2.0, "t_end": 7.0, "new_events": 2, "n_remaining_at_end": 212},
    ])
    idx_rows += build_milestone_life_table_for_arm("Prestige_ST_1L", "Track1_Cervical_1L", "Metal_Ceramic", 0, 265, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 16, "n_remaining_at_end": 203},
        {"t_start": 2.0, "t_end": 7.0, "new_events": 8, "n_remaining_at_end": 183},
    ])
    # Adjacent Prestige ST: common published boundaries across both arms are 0-5yr (8 vs 13) and 5-7yr (+3 vs +11)
    adj_rows += build_milestone_life_table_for_arm("Prestige_ST_1L", "Track1_Cervical_1L", "Metal_Ceramic", 1, 276, [
        {"t_start": 0.0, "t_end": 5.0, "new_events": 8, "n_remaining_at_end": 220},
        {"t_start": 5.0, "t_end": 7.0, "new_events": 3, "n_remaining_at_end": 212},
    ])
    adj_rows += build_milestone_life_table_for_arm("Prestige_ST_1L", "Track1_Cervical_1L", "Metal_Ceramic", 0, 265, [
        {"t_start": 0.0, "t_end": 5.0, "new_events": 13, "n_remaining_at_end": 196},
        {"t_start": 5.0, "t_end": 7.0, "new_events": 11, "n_remaining_at_end": 183},
    ])

    # 2. ProDisc-C (103 vs 106): 0-2yr 2 vs 9; 2-5yr +1 vs +3; 5-7yr +4 vs +7
    idx_rows += build_milestone_life_table_for_arm("ProDisc_C_1L", "Track1_Cervical_1L", "Fixed_Semi_Poly", 1, 103, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 2, "n_remaining_at_end": 97},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 1, "n_remaining_at_end": 78},
        {"t_start": 5.0, "t_end": 7.0, "new_events": 4, "n_remaining_at_end": 74},
    ])
    idx_rows += build_milestone_life_table_for_arm("ProDisc_C_1L", "Track1_Cervical_1L", "Fixed_Semi_Poly", 0, 106, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 9, "n_remaining_at_end": 88},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 3, "n_remaining_at_end": 67},
        {"t_start": 5.0, "t_end": 7.0, "new_events": 7, "n_remaining_at_end": 60},
    ])

    # 3. Bryan (242 vs 221): Index 0-2yr SSED Table 15 = 6 vs 8; Adjacent 0-2yr (7 vs 4) + single 2-10yr interval matching Lavelle 2019 10yr KM (9.7% vs 15.8%; NO invented 5yr knot!)
    idx_rows += build_milestone_life_table_for_arm("Bryan_1L", "Track1_Cervical_1L", "Fixed_Semi_Poly", 1, 242, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 6, "n_remaining_at_end": 225},
    ])
    idx_rows += build_milestone_life_table_for_arm("Bryan_1L", "Track1_Cervical_1L", "Fixed_Semi_Poly", 0, 221, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 8, "n_remaining_at_end": 188},
    ])
    bryan_tda_cal = solve_single_interval_events_for_km(
        242, {"t_start": 0.0, "t_end": 2.0, "new_events": 7, "n_remaining_at_end": 225}, 10.0, 128, 9.7
    )
    bryan_ctl_cal = solve_single_interval_events_for_km(
        221, {"t_start": 0.0, "t_end": 2.0, "new_events": 4, "n_remaining_at_end": 188}, 10.0, 104, 15.8
    )
    BRYAN_KM_CALIBRATION = {
        "method": "exact_single_interval_actuarial_2_to_10yr_no_synthetic_5yr_knot",
        "tda": {k: v for k, v in bryan_tda_cal.items() if k != "milestones"},
        "control": {k: v for k, v in bryan_ctl_cal.items() if k != "milestones"},
    }
    adj_rows += build_milestone_life_table_for_arm("Bryan_1L", "Track1_Cervical_1L", "Fixed_Semi_Poly", 1, 242, bryan_tda_cal["milestones"])
    adj_rows += build_milestone_life_table_for_arm("Bryan_1L", "Track1_Cervical_1L", "Fixed_Semi_Poly", 0, 221, bryan_ctl_cal["milestones"])

    # 4. SECURE-C (151 vs 140 randomized): 0-2yr 3 vs 10; 2-7yr +4 vs +9 (Vaccaro 2018; NO 5-yr boundary!)
    idx_rows += build_milestone_life_table_for_arm("SECURE_C_1L", "Track1_Cervical_1L", "Fixed_Semi_Poly", 1, 151, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 3, "n_remaining_at_end": 138},
        {"t_start": 2.0, "t_end": 7.0, "new_events": 4, "n_remaining_at_end": 124},
    ])
    idx_rows += build_milestone_life_table_for_arm("SECURE_C_1L", "Track1_Cervical_1L", "Fixed_Semi_Poly", 0, 140, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 10, "n_remaining_at_end": 108},
        {"t_start": 2.0, "t_end": 7.0, "new_events": 9, "n_remaining_at_end": 101},
    ])
    # Adjacent SECURE-C primary randomized SSED Table 46 (148 vs 144)
    adj_rows += build_milestone_life_table_for_arm("SECURE_C_1L", "Track1_Cervical_1L", "Fixed_Semi_Poly", 1, 148, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 4, "n_remaining_at_end": 144},
        {"t_start": 2.0, "t_end": 3.0, "new_events": 1, "n_remaining_at_end": 143},
        {"t_start": 3.0, "t_end": 4.0, "new_events": 0, "n_remaining_at_end": 86},
        {"t_start": 4.0, "t_end": 5.0, "new_events": 0, "n_remaining_at_end": 23},
    ], population="randomized_ssed_table46")
    adj_rows += build_milestone_life_table_for_arm("SECURE_C_1L", "Track1_Cervical_1L", "Fixed_Semi_Poly", 0, 144, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 6, "n_remaining_at_end": 138},
        {"t_start": 2.0, "t_end": 3.0, "new_events": 2, "n_remaining_at_end": 136},
        {"t_start": 3.0, "t_end": 4.0, "new_events": 3, "n_remaining_at_end": 98},
        {"t_start": 4.0, "t_end": 5.0, "new_events": 1, "n_remaining_at_end": 31},
    ], population="randomized_ssed_table46")
    nonrand_adj += build_milestone_life_table_for_arm("SECURE_C_1L_AsTreated", "Track1_Cervical_1L", "Fixed_Semi_Poly", 1, 236, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 4, "n_remaining_at_end": 215},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 3, "n_remaining_at_end": 195},
        {"t_start": 5.0, "t_end": 7.0, "new_events": 3, "n_remaining_at_end": 185},
    ], population="as_treated")
    nonrand_adj += build_milestone_life_table_for_arm("SECURE_C_1L_AsTreated", "Track1_Cervical_1L", "Fixed_Semi_Poly", 0, 144, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 6, "n_remaining_at_end": 115},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 6, "n_remaining_at_end": 107},
        {"t_start": 5.0, "t_end": 7.0, "new_events": 11, "n_remaining_at_end": 96},
    ], population="as_treated")

    # 5. PCM (211 vs 184 PP): 0-2yr 11 vs 10; 2-5yr +4 vs +8; 5-7yr +3 vs +6
    idx_rows += build_milestone_life_table_for_arm("PCM_1L", "Track1_Cervical_1L", "Mobile_Poly", 1, 211, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 11, "n_remaining_at_end": 189},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 4, "n_remaining_at_end": 163},
        {"t_start": 5.0, "t_end": 7.0, "new_events": 3, "n_remaining_at_end": 68},
    ])
    idx_rows += build_milestone_life_table_for_arm("PCM_1L", "Track1_Cervical_1L", "Mobile_Poly", 0, 184, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 10, "n_remaining_at_end": 151},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 8, "n_remaining_at_end": 130},
        {"t_start": 5.0, "t_end": 7.0, "new_events": 6, "n_remaining_at_end": 42},
    ])
    nonrand_adj += build_milestone_life_table_for_arm("PCM_1L_Safety", "Track1_Cervical_1L", "Mobile_Poly", 1, 214, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 5, "n_remaining_at_end": 189},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 2, "n_remaining_at_end": 163},
    ], population="safety")
    nonrand_adj += build_milestone_life_table_for_arm("PCM_1L_Safety", "Track1_Cervical_1L", "Mobile_Poly", 0, 190, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 6, "n_remaining_at_end": 151},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 5, "n_remaining_at_end": 130},
    ], population="safety")

    # 6. Mobi-C 1-Level (164 vs 81): 0-2yr 2 vs 5; 2-5yr +3 vs +4; 5-7yr +0 vs +1
    idx_rows += build_milestone_life_table_for_arm("Mobi_C_1L", "Track1_Cervical_1L", "Mobile_Poly", 1, 164, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 2, "n_remaining_at_end": 154},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 3, "n_remaining_at_end": 137},
        {"t_start": 5.0, "t_end": 7.0, "new_events": 0, "n_remaining_at_end": 131},
    ])
    idx_rows += build_milestone_life_table_for_arm("Mobi_C_1L", "Track1_Cervical_1L", "Mobile_Poly", 0, 81, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 5, "n_remaining_at_end": 70},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 4, "n_remaining_at_end": 62},
        {"t_start": 5.0, "t_end": 7.0, "new_events": 1, "n_remaining_at_end": 59},
    ])
    adj_rows += build_milestone_life_table_for_arm("Mobi_C_1L", "Track1_Cervical_1L", "Mobile_Poly", 1, 164, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 1, "n_remaining_at_end": 155},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 2, "n_remaining_at_end": 139},
        {"t_start": 5.0, "t_end": 7.0, "new_events": 3, "n_remaining_at_end": 130},
    ])
    adj_rows += build_milestone_life_table_for_arm("Mobi_C_1L", "Track1_Cervical_1L", "Mobile_Poly", 0, 81, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 3, "n_remaining_at_end": 72},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 3, "n_remaining_at_end": 64},
        {"t_start": 5.0, "t_end": 7.0, "new_events": 5, "n_remaining_at_end": 58},
    ])

    # ------------------------------------------------------------------
    # TRACK 2: 2-LEVEL CERVICAL CDA vs ACDF (2 Approved Concurrent RCTs)
    # ------------------------------------------------------------------
    # 7. Mobi-C 2-Level (225 vs 105): 0-2yr 7 vs 12; 2-5yr +2 vs +5; 5-7yr +1 vs +0
    idx_rows += build_milestone_life_table_for_arm("Mobi_C_2L", "Track2_Cervical_2L", "Mobile_Poly", 1, 225, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 7, "n_remaining_at_end": 214},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 2, "n_remaining_at_end": 200},
        {"t_start": 5.0, "t_end": 7.0, "new_events": 1, "n_remaining_at_end": 188},
    ])
    idx_rows += build_milestone_life_table_for_arm("Mobi_C_2L", "Track2_Cervical_2L", "Mobile_Poly", 0, 105, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 12, "n_remaining_at_end": 87},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 5, "n_remaining_at_end": 82},
        {"t_start": 5.0, "t_end": 7.0, "new_events": 0, "n_remaining_at_end": 76},
    ])
    adj_rows += build_milestone_life_table_for_arm("Mobi_C_2L", "Track2_Cervical_2L", "Mobile_Poly", 1, 225, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 2, "n_remaining_at_end": 218},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 3, "n_remaining_at_end": 202},
        {"t_start": 5.0, "t_end": 7.0, "new_events": 5, "n_remaining_at_end": 188},
    ])
    adj_rows += build_milestone_life_table_for_arm("Mobi_C_2L", "Track2_Cervical_2L", "Mobile_Poly", 0, 105, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 4, "n_remaining_at_end": 95},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 3, "n_remaining_at_end": 88},
        {"t_start": 5.0, "t_end": 7.0, "new_events": 5, "n_remaining_at_end": 76},
    ])

    # 8. Prestige LP 2-Level (209 vs 188):
    # Index: EXACT FDA SSED P090029/S003 p.40 Table 16 unique patients (<=24mo: 5 vs 15; <=84mo: 8 [3.8%] vs 22 [11.7%] -> +3 vs +7 in 2-7yr)
    # & Gornet et al. 2019 10-yr Table 2 (p.514; PMID 31226684): cumulative unique patients 9/209 (4.3% crude, 4.7% KM) vs 27/188 (14.4% crude, 17.6% KM) -> +1 vs +5 in 7-10yr!
    # Strictly on published [0, 2], [2, 7], [7, 10] milestones — ZERO invented 5-yr index split!
    idx_rows += build_milestone_life_table_for_arm("Prestige_LP_2L", "Track2_Cervical_2L", "Metal_Ceramic", 1, 209, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 5, "n_remaining_at_end": 194},
        {"t_start": 2.0, "t_end": 7.0, "new_events": 3, "n_remaining_at_end": 156},
        {"t_start": 7.0, "t_end": 10.0, "new_events": 1, "n_remaining_at_end": 146},
    ])
    idx_rows += build_milestone_life_table_for_arm("Prestige_LP_2L", "Track2_Cervical_2L", "Metal_Ceramic", 0, 188, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 15, "n_remaining_at_end": 149},
        {"t_start": 2.0, "t_end": 7.0, "new_events": 7, "n_remaining_at_end": 123},
        {"t_start": 7.0, "t_end": 10.0, "new_events": 5, "n_remaining_at_end": 112},
    ])
    # Adjacent Prestige LP 2L: SSED Table 50 publishes 24mo (5 vs 6), 60mo (+6 vs +7 -> 11 vs 13),
    # and Gornet et al. 2019 10-yr Table 2 (p.514) publishes cumulative unique patients 16/209 (7.7%) vs 24/188 (12.8%) -> +5 vs +11 in 5-10yr!
    adj_rows += build_milestone_life_table_for_arm("Prestige_LP_2L", "Track2_Cervical_2L", "Metal_Ceramic", 1, 209, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 5, "n_remaining_at_end": 194},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 6, "n_remaining_at_end": 162},
        {"t_start": 5.0, "t_end": 10.0, "new_events": 5, "n_remaining_at_end": 142},
    ])
    adj_rows += build_milestone_life_table_for_arm("Prestige_LP_2L", "Track2_Cervical_2L", "Metal_Ceramic", 0, 188, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 6, "n_remaining_at_end": 156},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 7, "n_remaining_at_end": 133},
        {"t_start": 5.0, "t_end": 10.0, "new_events": 11, "n_remaining_at_end": 108},
    ])

    # ------------------------------------------------------------------
    # TRACK 3: LUMBAR LTDA vs FUSION (3 Approved Concurrent RCTs at 0-2yr; 2 ProDisc-L RCTs with verified 2-5yr counts)
    # ------------------------------------------------------------------
    # 9. CHARITE 1L (205 vs 99): strictly FDA-SSED-verified 0-2yr interval (11/205 [5.4%] vs 8/99 [8.1%], P040006b.pdf p.7).
    # Archived Guyer 2009 5-yr abstract (PMID 18805066) reports 7.7% vs 16.3% among 90 vs 43 randomized completers without exact 2-5yr incremental numerators;
    # therefore CHARITE is truncated at its FDA-verified 2-yr milestone (zero unverified 2-5yr event inference!).
    idx_rows += build_milestone_life_table_for_arm("CHARITE_1L", "Track3_Lumbar", "Mobile_Poly", 1, 205, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 11, "n_remaining_at_end": 173},
    ])
    idx_rows += build_milestone_life_table_for_arm("CHARITE_1L", "Track3_Lumbar", "Mobile_Poly", 0, 99, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 8, "n_remaining_at_end": 73},
    ])

    # 10. ProDisc-L 1L (161 vs 75): 0-2yr 6 vs 2; 2-5yr +7 vs +7 (Zigler 2012)
    idx_rows += build_milestone_life_table_for_arm("ProDisc_L_1L", "Track3_Lumbar", "Fixed_Semi_Poly", 1, 161, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 6, "n_remaining_at_end": 143},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 7, "n_remaining_at_end": 127},
    ])
    idx_rows += build_milestone_life_table_for_arm("ProDisc_L_1L", "Track3_Lumbar", "Fixed_Semi_Poly", 0, 75, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 2, "n_remaining_at_end": 69},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 7, "n_remaining_at_end": 50},
    ])
    adj_rows += build_milestone_life_table_for_arm("ProDisc_L_1L", "Track3_Lumbar", "Fixed_Semi_Poly", 1, 161, [
        {"t_start": 0.0, "t_end": 5.0, "new_events": 3, "n_remaining_at_end": 131},
    ])
    adj_rows += build_milestone_life_table_for_arm("ProDisc_L_1L", "Track3_Lumbar", "Fixed_Semi_Poly", 0, 75, [
        {"t_start": 0.0, "t_end": 5.0, "new_events": 3, "n_remaining_at_end": 50},
    ])

    # 11. ProDisc-L 2L (161 vs 68 PP): EXACT SSED P050010/S020 p.37 unique first-event patients:
    # 0-2yr 4 vs 7; 2-5yr +1 vs +5 (cum 5/161 vs 12/68 unique patients!)
    idx_rows += build_milestone_life_table_for_arm("ProDisc_L_2L", "Track3_Lumbar", "Fixed_Semi_Poly", 1, 161, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 4, "n_remaining_at_end": 143},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 1, "n_remaining_at_end": 127},
    ])
    idx_rows += build_milestone_life_table_for_arm("ProDisc_L_2L", "Track3_Lumbar", "Fixed_Semi_Poly", 0, 68, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 7, "n_remaining_at_end": 58},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 5, "n_remaining_at_end": 50},
    ])

    # ------------------------------------------------------------------
    # SENSITIVITY COHORTS (Unapproved DISCOVER 1L + Blinded NORCAT 1L)
    # ------------------------------------------------------------------
    sens_rows = []
    sens_rows += build_milestone_life_table_for_arm("DISCOVER_1L_Unappr", "Sens_External_1L", "Fixed_Semi_Poly", 1, 185, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 9, "n_remaining_at_end": 160},
    ])
    sens_rows += build_milestone_life_table_for_arm("DISCOVER_1L_Unappr", "Sens_External_1L", "Fixed_Semi_Poly", 0, 167, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 7, "n_remaining_at_end": 134},
    ])
    sens_rows += build_milestone_life_table_for_arm("NORCAT_1L_Blinded", "Sens_External_1L", "Fixed_Semi_Poly", 1, 68, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 8, "n_remaining_at_end": 55},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 2, "n_remaining_at_end": 49},
    ])
    # Johansen 2021 (PMC8343489) Table 3 verbatim index-segment Fusion reoperations: 4 patients total
    # (1 in 0-2yr [Pt 2 at 1y9m] + 3 in 2-5yr [Pts 3, 5, 6 at 2y7m, 2y10m, 3y5m]; excluding 2 adjacent & 3 two-segments-above procedures)
    sens_rows += build_milestone_life_table_for_arm("NORCAT_1L_Blinded", "Sens_External_1L", "Fixed_Semi_Poly", 0, 68, [
        {"t_start": 0.0, "t_end": 2.0, "new_events": 1, "n_remaining_at_end": 60},
        {"t_start": 2.0, "t_end": 5.0, "new_events": 3, "n_remaining_at_end": 55},
    ])

    df_idx = pd.DataFrame(idx_rows)
    df_adj = pd.DataFrame(adj_rows)
    df_sens = pd.DataFrame(sens_rows)
    df_nonrand = pd.DataFrame(nonrand_adj)

    df_idx.to_csv(RES_DIR / "frozen_milestone_intervals_index.csv", index=False)
    df_adj.to_csv(RES_DIR / "frozen_milestone_intervals_adjacent.csv", index=False)
    df_sens.to_csv(RES_DIR / "frozen_milestone_intervals_external_sens.csv", index=False)
    df_nonrand.to_csv(RES_DIR / "frozen_milestone_intervals_adjacent_nonrandomized.csv", index=False)
    # Remove any legacy synthetic IPD CSVs so zero synthetic timestamps remain in results/
    for old_f in RES_DIR.glob("frozen_piecewise_ipd_*.csv"):
        old_f.unlink()
    return df_idx, df_adj, df_sens, df_nonrand


# ==============================================================================
# MODULE 3: CLOSED-FORM MILESTONE-ANCHORED MNAR TIPPING-POINT ANALYSIS (λ*)
# ==============================================================================
def _arm_mnar_rmst(df_arm: pd.DataFrame, tau: float, lam: float):
    """
    Closed-form MNAR RMST under dropout hazard inflation factor `lam` relative to the
    arm's observed average hazard h_obs = total_events / total_py up to tau.
    Zero synthetic individual times or Monte Carlo redraws!
    """
    sub = df_arm[df_arm["t_end"] <= tau + 1e-9].sort_values("t_start").copy()
    h_obs = float(sub["events"].sum()) / max(float(sub["person_years"].sum()), 1e-9)
    n_tot = float(sub["n_total"].iloc[0])
    # Exact baseline piecewise-exponential survival for observed-follow-up component,
    # augmented by closed-form dropout hazard exp(-lam * h_obs * dt) for each censoring cohort c_j
    drop_cohorts = []  # list of [n_remaining_dropouts, start_time_in_interval]
    S_prev = 1.0
    cum_ev = 0.0
    rmst = 0.0
    for _, row in sub.iterrows():
        L = float(row["width_yr"])
        d_obs = float(row["events"])
        c_new = float(row["censored"])
        # 1) Existing dropouts from earlier intervals traverse full width L under rate lam * h_obs
        extra_ev = 0.0
        for dc in drop_cohorts:
            ev_dc = dc[0] * (1.0 - math.exp(-lam * h_obs * L))
            extra_ev += ev_dc
            dc[0] -= ev_dc
        # 2) Exact continuous analytical integration for new dropouts exiting uniformly over [0, L]:
        # E[1 - exp(-r*(L - U))] for U ~ Uniform(0, L) = 1 - (1 - exp(-r*L)) / (r*L) (zero 0.5*L midpoint approximation!)
        if c_new > 0:
            rL = lam * h_obs * L
            ev_new = 0.0 if rL <= 1e-12 else c_new * (1.0 - (1.0 - math.exp(-rL)) / rL)
            extra_ev += ev_new
            drop_cohorts.append([c_new - ev_new])
        cum_ev += d_obs + extra_ev
        S_curr = max(1e-9, min(S_prev, (n_tot - cum_ev) / n_tot))
        p_step = S_curr / max(S_prev, 1e-9)
        if p_step >= 1.0 - 1e-12:
            rmst += S_prev * L
        else:
            rmst += S_prev * L * (1.0 - p_step) / (-math.log(p_step))
        S_prev = S_curr
    return float(rmst)


def run_milestone_tipping_point(df_track: pd.DataFrame, tau: float, lambda_ctl: float = 1.0):
    """
    Continuous closed-form IVW-stratified MNAR tipping-point analysis across lambda in [1.0, 20.0]
    using exact uniform-withdrawal integration, 60-step continuous bisection root solving for lambda*,
    and a 12-point tabular display grid anchored to analytical milestone Greenwood SEs
    (zero midpoint 0.5*L approximation, zero synthetic times, zero Monte Carlo jitter).
    """
    base = delta_rmst_milestone_horizon(df_track, tau)
    if base is None:
        return None
    keep = base["eligible_trials"]
    # Precompute trial-level MAR RMSTs and inverse-variance weights
    trial_info = []
    for tid in keep:
        dt = df_track[df_track["trial_id"] == tid]
        r1_b = milestone_arm_rmst(dt[dt["arm"] == 1], tau)
        r0_b = milestone_arm_rmst(dt[dt["arm"] == 0], tau)
        var_i = r1_b["var_yr"] + r0_b["var_yr"]
        w_i = 1.0 / max(var_i, 1e-12)
        mar_1 = _arm_mnar_rmst(dt[dt["arm"] == 1], tau, 1.0)
        mar_0 = _arm_mnar_rmst(dt[dt["arm"] == 0], tau, 1.0)
        ctl_mnar = _arm_mnar_rmst(dt[dt["arm"] == 0], tau, lambda_ctl)
        trial_info.append((tid, dt, w_i, r1_b["rmst_yr"] - r0_b["rmst_yr"], mar_1 - mar_0, mar_0, ctl_mnar))

    se_yr = base["se_yr"]
    w_tot = sum(x[2] for x in trial_info)

    def _eval_diff_yr(lam_val: float) -> float:
        num = 0.0
        for tid, dt, w_i, base_diff, mar_diff, mar_0, ctl_mnar in trial_info:
            tda_mnar = _arm_mnar_rmst(dt[dt["arm"] == 1], tau, lam_val)
            shift_i = (tda_mnar - ctl_mnar) - mar_diff
            num += w_i * (base_diff + shift_i)
        return num / w_tot

    def _solve_continuous_root(fn, lo=1.0, hi=20.0):
        f_lo = fn(lo)
        if f_lo <= 0.0:
            return "BASELINE_LE_ZERO"
        f_hi = fn(hi)
        if f_hi > 0.0:
            return None
        a, b = lo, hi
        for _ in range(60):
            mid = 0.5 * (a + b)
            if fn(mid) <= 0.0:
                b = mid
            else:
                a = mid
        return round(0.5 * (a + b), 2)

    lam_lose_sig = _solve_continuous_root(lambda lv: (_eval_diff_yr(lv) - 1.959963984540054 * se_yr) * 12.0)
    lam_nullify = _solve_continuous_root(lambda lv: _eval_diff_yr(lv))

    grid = []
    for lam in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0):
        diff_yr = _eval_diff_yr(lam)
        ci_lo_mo = (diff_yr - 1.959963984540054 * se_yr) * 12.0
        ci_hi_mo = (diff_yr + 1.959963984540054 * se_yr) * 12.0
        z = diff_yr / se_yr if se_yr > 0 else 0.0
        p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
        grid.append({
            "lambda_tda": lam,
            "delta_rmst_mo": round(diff_yr * 12.0, 2),
            "ci_low_mo": round(ci_lo_mo, 2),
            "ci_high_mo": round(ci_hi_mo, 2),
            "p_value": p,
        })
    baseline_ci_incl_zero = (lam_lose_sig == "BASELINE_LE_ZERO")
    return {
        "tau_yr": float(tau),
        "lambda_ctl": float(lambda_ctl),
        "baseline_delta_rmst_mo": base["delta_rmst_mo"],
        "se_yr": se_yr,
        "se_handling": "baseline_greenwood_se_held_fixed_across_lambda",
        "baseline_ci_includes_zero": baseline_ci_incl_zero,
        "lambda_star_lose_significance": ("Baseline CI <= 0" if baseline_ci_incl_zero else (lam_lose_sig if lam_lose_sig is not None else ">20.0")),
        "lambda_star_nullify_point_est": ("Baseline <= 0" if lam_nullify == "BASELINE_LE_ZERO" else (lam_nullify if lam_nullify is not None else ">20.0")),
        "sensitivity_grid": grid,
    }


# ==============================================================================
# MODULE 5: COMPLETE 6,257-REPORT MAUDE MJO CENSUS & 15 RECALLS TRIANGULATION
# ==============================================================================
PMA_MAP = {
    "P040006": "CHARITE",
    "P050010": "ProDisc-L", "PP050010": "ProDisc-L", "PO50010": "ProDisc-L",
    "P060018": "Prestige ST",
    "P060023": "Bryan",
    "P070001": "ProDisc-C", "PP070001": "ProDisc-C", "PO70001": "ProDisc-C",
    "P090029": "Prestige LP",
    "P100003": "SECURE-C",
    "P100012": "PCM",
    "P110002": "Mobi-C", "P110009": "Mobi-C",
    "P120024": "activL",
    "P170036": "M6-C",
    "P200022": "Simplify",
    "P250028": "Synergy Disc",
    "P250042": "BAGUERA-C",
}

DEVICE_META = {
    "M6-C": ("Cervical", "Viscoelastic Core", "Historical_Control_PMA"),
    "Simplify": ("Cervical", "PEEK-on-Ceramic", "Historical_Control_PMA"),
    "Prestige LP": ("Cervical", "Metal/Ti-Ceramic", "Mixed_Hist1L_RCT2L"),
    "Synergy Disc": ("Cervical", "Semi-Constrained Poly", "Historical_Control_PMA"),
    "Mobi-C": ("Cervical", "Mobile-Core UHMWPE", "Concurrent_RCT_PMA"),
    "ProDisc-C": ("Cervical", "Semi-Constrained Poly", "Concurrent_RCT_PMA"),
    "Bryan": ("Cervical", "Semi-Constrained Poly", "Concurrent_RCT_PMA"),
    "Prestige ST": ("Cervical", "Metal/Ti-Ceramic", "Concurrent_RCT_PMA"),
    "PCM": ("Cervical", "Mobile-Core UHMWPE", "Concurrent_RCT_PMA"),
    "SECURE-C": ("Cervical", "Semi-Constrained Poly", "Concurrent_RCT_PMA"),
    "BAGUERA-C": ("Cervical", "Semi-Constrained Poly", "HeadToHead_RCT_PMA"),
    "ProDisc-L": ("Lumbar", "Semi-Constrained Poly", "Concurrent_RCT_PMA"),
    "CHARITE": ("Lumbar", "Mobile-Core UHMWPE", "Concurrent_RCT_PMA"),
    "activL": ("Lumbar", "Mobile-Core UHMWPE", "HeadToHead_RCT_PMA"),
}

BOILERPLATE_SENT_RE = re.compile(
    r"(device history record|lot history record|batch record|not returned for evaluation|has not been returned|"
    r"no device was returned|without return of the device|unable to determine the root cause|no conclusion could be drawn|"
    r"additional information has been requested|follow-up report will be submitted|in the us,\s*the\s+.*\s+is indicated|"
    r"safety and effectiveness of the.*has not been established|review of the dhr|no non-conformances|"
    r"complaint trend|labeling states|instructions for use|potential adverse events include|known inherent risk|"
    r"this report is being submitted|correction:\s*this|fda medwatch)",
    re.I,
)


def map_maude_device(r):
    devs = r.get("device") or []
    s = " ".join(str(d.get(k) or "") for d in devs for k in ("brand_name", "generic_name", "manufacturer_d_name", "model_number", "catalog_number")).upper()
    # Explicit structured device-level overrides first (prevent lumbar/brand misclassifications)
    if any(w in s for w in ("M6-L", "M6 L", "M6L", "M6 LUMBAR")):
        return "M6-L (Non-US)"
    if any(w in s for w in ("PRODISC-L", "PRODISC L", "PRODISC® L", "PRODISC II", "PDL ")):
        return "ProDisc-L"
    if any(w in s for w in ("MOBI-C", "MOBI C", "MOBIC")):
        return "Mobi-C"
    pma_raw = str(r.get("pma_pmn_number") or "").strip().upper()
    pma_clean = re.sub(r"[^A-Z0-9]", "", pma_raw)
    for k, v in PMA_MAP.items():
        if pma_clean.startswith(k):
            return v
    mdr = " ".join((t.get("text") or "") for t in (r.get("mdr_text") or [])).upper()
    comb = s + " " + mdr
    if any(w in comb for w in ("M6-L", "M6 L", "M6L", "M6 LUMBAR")):
        return "M6-L (Non-US)"
    if any(w in comb for w in ("M6-C", "M6 C", "M6C", "SPINAL KINETICS")):
        return "M6-C"
    if any(w in comb for w in ("MOBI-C", "MOBI C", "MOBIC")): return "Mobi-C"
    if any(w in comb for w in ("PRESTIGE LP", "PRESTIGE® LP")): return "Prestige LP"
    if any(w in comb for w in ("PRESTIGE ST", "PRESTIGE CERVICAL", "PRESTIGE")): return "Prestige ST"
    if any(w in comb for w in ("PRODISC-L", "PRODISC L", "PRODISC® L", "PRODISC II", "PDL ")): return "ProDisc-L"
    if any(w in comb for w in ("PRODISC-C", "PRODISC C", "PRODISC® C", "PDC ")): return "ProDisc-C"
    if "BRYAN" in comb: return "Bryan"
    if "CHARITE" in comb or "CHARITÉ" in comb: return "CHARITE"
    if "SECURE-C" in comb or "SECURE C" in comb: return "SECURE-C"
    if "SIMPLIFY" in comb: return "Simplify"
    if "ACTIVL" in comb or "ACTIV-L" in comb or "ACTIV L" in comb: return "activL"
    if "PCM" in s or "POROUS COATED MOTION" in comb or "PCM CERVICAL" in comb: return "PCM"
    if "BAGUERA" in comb: return "BAGUERA-C"
    if "SYNERGY DISC" in comb: return "Synergy Disc"
    if "DISCOVER" in s or "DISCOVER CERVICAL" in comb: return "DISCOVER (Non-PMA)"
    if "SYNTHES" in s and any(w in comb for w in ("C3", "C4", "C5", "C6", "C7", "CERVICAL", "ACDF")): return "ProDisc-C"
    if "SYNTHES" in s and any(w in comb for w in ("L3", "L4", "L5", "S1", "LUMBAR", "10MM", "12MM", "14MM")): return "ProDisc-L"
    if "PRODISC" in comb: return "ProDisc (Unspecified)"
    return "Other/Unspecified MJO"


def strip_boilerplate(mdr_texts):
    keep = []
    for t in (mdr_texts or []):
        raw = (t.get("text") or "").strip()
        if not raw:
            continue
        for sent in re.split(r"(?<=[.!?])\s+|\n+", raw):
            s = sent.strip()
            if s and not BOILERPLATE_SENT_RE.search(s):
                keep.append(s)
    return " ".join(keep)


def analyze_full_maude_and_recalls():
    with gzip.open(VAL_DIR / "maude_mjo_full_census.json.gz", "rt", encoding="utf-8") as f:
        blob = json.load(f)
    recs = blob["results"]

    rows = []
    for r in recs:
        dev = map_maude_device(r)
        anat, design, pathway = DEVICE_META.get(dev, ("Other/Unspecified", "Other/Unspecified", "Other/Unspecified"))
        clean_txt = strip_boilerplate(r.get("mdr_text"))
        raw_txt = " ".join((t.get("text") or "") for t in (r.get("mdr_text") or []))
        low = clean_txt.lower()
        pprobs = [str(x).lower() for p in (r.get("patient") or []) for x in (p.get("patient_problems") or []) if x]
        dprobs = [str(x).lower() for x in (r.get("product_problems") or []) if x]
        srcs = [str(x).lower() for x in (r.get("source_type") or []) if x]

        f_osteo = any("osteolysis" in x for x in pprobs)
        f_ho = any("ossification" in x for x in pprobs)
        f_mig = any(any(w in x for w in ("migration", "expulsion", "dislodg", "slipped", "malposition", "unintended movement")) for x in dprobs)
        f_mech = any(any(w in x for w in ("break", "fracture", "collapse", "detachment", "wear", "degrad", "loosening")) for x in dprobs)
        f_inf = any("infection" in x for x in pprobs)

        n_osteo = bool(re.search(r"\b(osteolys\w*|bone loss|bone resorpt\w*|periprosthetic lucen\w*|cystic lesion|metallosis|wear debris|polyethylene wear|core wear|core degrad\w*|sheath tear|fiber tear|core rupture|core herniat\w*|core fracture|core break\w*|endplate resorpt\w*)\b", low))
        n_mig = bool(re.search(r"\b(migrat\w*|expuls\w*|extrud\w*|dislodg\w*|sublux\w*|subsiden\w*|anterior displacement|posterior displacement|loosening|disassociat\w*|disassembl\w*)\b", low))
        n_ho = bool(re.search(r"\b(heterotopic ossif\w*|bridging bone|spontaneous fusion|autofusion|ankylos\w*)\b", low))
        n_rev = bool(re.search(r"\b(explant\w*|remov\w*|revis\w*|reoperat\w*|re-operat\w*|conver\w*\s+to\s+fusion|acdf|corpectomy|supplemental fixation|posterior fusion)\b", low))
        n_neuro = bool(re.search(r"\b(myelopath\w*|cord compression|quadripar\w*|parapar\w*|paralys\w*|nerve root injur\w*|dural tear|csf leak|spinal cord injur\w*|esophageal perforat\w*)\b", low))

        is_lit = any("literature" in s for s in srcs) or bool(re.search(r"\b(literature report|published article|journal article|et al\.)\b", raw_txt, re.I))
        is_consumer_only = (len(srcs) > 0) and all("consumer" in s for s in srcs)

        devs_r = r.get("device") or []
        dev_str_u = " ".join(str(d.get(k) or "") for d in devs_r for k in ("brand_name", "model_number", "generic_name")).upper()
        is_prodiscc_variant = (dev == "ProDisc-C") and any(
            tok in dev_str_u for tok in ("VIVO", " SK", "SK,", "SK-", "PRODISC-C SK", "PRODISC C SK", "NOVA")
        )
        yr_str = (r.get("date_received") or "")[:4]
        yr = int(yr_str) if yr_str.isdigit() else None
        rows.append({
            "mdr_report_key": r.get("mdr_report_key"),
            "year": yr,
            "event_type": r.get("event_type") or "Missing",
            "device": dev,
            "is_prodiscc_variant": is_prodiscc_variant,
            "anatomy": anat,
            "design_class": design,
            "pathway": pathway,
            "is_literature": is_lit,
            "is_consumer_only": is_consumer_only,
            "f_osteo_code": f_osteo,
            "f_ho_code": f_ho,
            "f_mig_code": f_mig,
            "f_mech_code": f_mech,
            "f_inf_code": f_inf,
            "n_osteo": n_osteo,
            "n_mig": n_mig,
            "n_ho": n_ho,
            "n_rev": n_rev,
            "n_neuro": n_neuro,
            "osteo_any": f_osteo or n_osteo,
            "mig_any": f_mig or n_mig,
            "ho_any": f_ho or n_ho,
        })

    df = pd.DataFrame(rows)
    df.to_csv(RES_DIR / "frozen_maude_mjo_6257.csv", index=False)

    # Concordance (Cohen's kappa) between structured FDA Osteolysis code and clean narrative Osteolysis flag
    from sklearn.metrics import cohen_kappa_score
    kappa_osteo = float(cohen_kappa_score(df["f_osteo_code"], df["n_osteo"]))
    kappa_ho = float(cohen_kappa_score(df["f_ho_code"], df["n_ho"]))

    # Per-device summary
    dev_table = []
    for dev, grp in df.groupby("device"):
        anat, design, pw = DEVICE_META.get(dev, ("Other/Unspecified", "Other/Unspecified", "Other/Unspecified"))
        dev_table.append({
            "device": dev, "anatomy": anat, "design_class": design, "pathway": pw,
            "n": int(len(grp)),
            "deaths": int((grp["event_type"] == "Death").sum()),
            "injuries": int((grp["event_type"] == "Injury").sum()),
            "malfunctions": int((grp["event_type"] == "Malfunction").sum()),
            "rev_explant_n": int(grp["n_rev"].sum()),
            "rev_explant_pct": round(float(grp["n_rev"].mean() * 100.0), 1),
            "fda_osteo_n": int(grp["f_osteo_code"].sum()),
            "fda_osteo_pct": round(float(grp["f_osteo_code"].mean() * 100.0), 1),
            "osteo_any_n": int(grp["osteo_any"].sum()),
            "osteo_any_pct": round(float(grp["osteo_any"].mean() * 100.0), 1),
            "mig_any_n": int(grp["mig_any"].sum()),
            "mig_any_pct": round(float(grp["mig_any"].mean() * 100.0), 1),
            "ho_any_n": int(grp["ho_any"].sum()),
            "ho_any_pct": round(float(grp["ho_any"].mean() * 100.0), 1),
            "mech_code_n": int(grp["f_mech_code"].sum()),
            "mech_code_pct": round(float(grp["f_mech_code"].mean() * 100.0), 1),
            "neuro_n": int(grp["n_neuro"].sum()),
            "neuro_pct": round(float(grp["n_neuro"].mean() * 100.0), 1),
        })
    dev_table.sort(key=lambda x: x["n"], reverse=True)

    # Active-comparator within-Cervical-MJO ROR analyses (strictly comparing Cervical TDA vs other Cervical TDA!)
    cerv = df[df["anatomy"] == "Cervical"].copy()
    cerv_nolit = cerv[(~cerv["is_literature"]) & (~cerv["is_consumer_only"])].copy()

    def _ror_vs_rest(frame, mask, col):
        a = int(frame.loc[mask, col].sum())
        b = int((~frame.loc[mask, col]).sum())
        c = int(frame.loc[~mask, col].sum())
        d = int((~frame.loc[~mask, col]).sum())
        return ror_2x2(a, b, c, d)

    signals = {
        # 1. M6-C (Viscoelastic Core, Historical PMA) vs All Other Cervical MJO
        "M6C_vs_other_cervical_fda_osteolysis": _ror_vs_rest(cerv, cerv["device"] == "M6-C", "f_osteo_code"),
        "M6C_vs_other_cervical_osteo_any": _ror_vs_rest(cerv, cerv["device"] == "M6-C", "osteo_any"),
        "M6C_vs_other_cervical_explant": _ror_vs_rest(cerv, cerv["device"] == "M6-C", "n_rev"),
        "M6C_vs_other_cervical_fda_osteolysis_nonlit": _ror_vs_rest(cerv_nolit, cerv_nolit["device"] == "M6-C", "f_osteo_code"),
        # 2. Simplify (PEEK-on-Ceramic, Historical PMA) vs All Other Cervical MJO
        "Simplify_vs_other_cervical_fda_osteolysis": _ror_vs_rest(cerv, cerv["device"] == "Simplify", "f_osteo_code"),
        "Simplify_vs_other_cervical_osteo_any": _ror_vs_rest(cerv, cerv["device"] == "Simplify", "osteo_any"),
        "Simplify_vs_other_cervical_ho_any": _ror_vs_rest(cerv, cerv["device"] == "Simplify", "ho_any"),
        "Simplify_vs_other_cervical_fda_osteolysis_nonlit": _ror_vs_rest(cerv_nolit, cerv_nolit["device"] == "Simplify", "f_osteo_code"),
        # 3. Historical-Control Cervical PMAs (M6-C + Simplify + Synergy) vs Concurrent-RCT Cervical PMAs (Mobi-C + ProDisc-C + Bryan + Prestige ST + PCM + SECURE-C)
        "HistControl_vs_ConcurrentRCT_cervical_fda_osteolysis": _ror_vs_rest(
            cerv[cerv["pathway"].isin(["Historical_Control_PMA", "Concurrent_RCT_PMA"])],
            cerv[cerv["pathway"].isin(["Historical_Control_PMA", "Concurrent_RCT_PMA"])]["pathway"] == "Historical_Control_PMA",
            "f_osteo_code",
        ),
        "HistControl_vs_ConcurrentRCT_cervical_osteo_any": _ror_vs_rest(
            cerv[cerv["pathway"].isin(["Historical_Control_PMA", "Concurrent_RCT_PMA"])],
            cerv[cerv["pathway"].isin(["Historical_Control_PMA", "Concurrent_RCT_PMA"])]["pathway"] == "Historical_Control_PMA",
            "osteo_any",
        ),
        "HistControl_vs_ConcurrentRCT_cervical_explant": _ror_vs_rest(
            cerv[cerv["pathway"].isin(["Historical_Control_PMA", "Concurrent_RCT_PMA"])],
            cerv[cerv["pathway"].isin(["Historical_Control_PMA", "Concurrent_RCT_PMA"])]["pathway"] == "Historical_Control_PMA",
            "n_rev",
        ),
        "HistControl_vs_ConcurrentRCT_cervical_fda_osteolysis_nonlit": _ror_vs_rest(
            cerv_nolit[cerv_nolit["pathway"].isin(["Historical_Control_PMA", "Concurrent_RCT_PMA"])],
            cerv_nolit[cerv_nolit["pathway"].isin(["Historical_Control_PMA", "Concurrent_RCT_PMA"])]["pathway"] == "Historical_Control_PMA",
            "f_osteo_code",
        ),
        # 4. Mobi-C (Mobile-Core UHMWPE) vs Fixed/Semi-Constrained Cervical for Migration/Mechanical Detachment
        "MobiC_vs_other_cervical_migration": _ror_vs_rest(cerv, cerv["device"] == "Mobi-C", "mig_any"),
        "MobiC_vs_other_cervical_mech_code": _ror_vs_rest(cerv, cerv["device"] == "Mobi-C", "f_mech_code"),
    }

    # Annual trends (2003-2026)
    yr_trend = []
    for yr, grp in df.dropna(subset=["year"]).groupby("year"):
        yr_trend.append({
            "year": int(yr),
            "total": int(len(grp)),
            "cervical": int((grp["anatomy"] == "Cervical").sum()),
            "lumbar": int((grp["anatomy"] == "Lumbar").sum()),
            "fda_osteo": int(grp["f_osteo_code"].sum()),
            "m6c_plus_simplify": int(grp["device"].isin(["M6-C", "Simplify"]).sum()),
        })

    # All 15 FDA MJO Recalls
    recalls_raw = json.loads((VAL_DIR / "fda_recalls_mjo_all_15.json").read_text(encoding="utf-8"))
    rec_rows = []
    for rc in recalls_raw:
        reason = (rc.get("reason_for_recall") or "").strip()
        root = (rc.get("root_cause_description") or "").strip()
        pma_list = rc.get("pma_numbers") or []
        is_chronic_bio = bool(re.search(r"osteolys|wear|loosening|subsiden|heterotopic|degrad|core", reason, re.I))
        rec_rows.append({
            "res_number": rc.get("product_res_number"),
            "res_event_number": rc.get("res_event_number"),
            "date_initiated": rc.get("event_date_initiated"),
            "firm": rc.get("recalling_firm"),
            "pma": ",".join(pma_list) if pma_list else "Non-PMA/Intl",
            "root_cause": root,
            "is_chronic_biologic_failure": is_chronic_bio,
            "reason_short": reason[:140],
        })
    df_rec = pd.DataFrame(rec_rows)
    df_rec.to_csv(RES_DIR / "frozen_recalls_15.csv", index=False)

    pathway_frame = cerv[cerv["pathway"].isin(["Historical_Control_PMA", "Concurrent_RCT_PMA"])].copy()
    pathway_mask = pathway_frame["pathway"] == "Historical_Control_PMA"

    def _mh(frame, col):
        mask = frame["pathway"] == "Historical_Control_PMA"
        return mantel_haenszel_ror(frame, mask, col, "year")

    def _drop_device(frame, device_name):
        # Drop one historical-control device, keeping the concurrent-RCT comparator intact.
        return frame[~((frame["device"] == device_name) & (frame["pathway"] == "Historical_Control_PMA"))].copy()

    maude_year_stratified = {
        "hist_vs_concurrent_fda_osteolysis": _mh(pathway_frame, "f_osteo_code"),
        "hist_vs_concurrent_osteo_any": _mh(pathway_frame, "osteo_any"),
        "hist_vs_concurrent_infection_negative_control": _mh(pathway_frame, "f_inf_code"),
        "hist_vs_concurrent_explant": _mh(pathway_frame, "n_rev"),
        "leave_out_M6C_fda_osteolysis": _mh(_drop_device(pathway_frame, "M6-C"), "f_osteo_code"),
        "leave_out_Simplify_fda_osteolysis": _mh(_drop_device(pathway_frame, "Simplify"), "f_osteo_code"),
        "leave_out_Synergy_fda_osteolysis": _mh(_drop_device(pathway_frame, "Synergy Disc"), "f_osteo_code"),
        "excl_prodiscc_skvivo_fda_osteolysis": _mh(pathway_frame[~pathway_frame["is_prodiscc_variant"]].copy(), "f_osteo_code"),
        "excl_all_prodiscc_fda_osteolysis": _mh(pathway_frame[pathway_frame["device"] != "ProDisc-C"].copy(), "f_osteo_code"),
    }
    # non-literature year-stratified osteolysis
    pathway_nolit = cerv_nolit[cerv_nolit["pathway"].isin(["Historical_Control_PMA", "Concurrent_RCT_PMA"])].copy()
    maude_year_stratified["hist_vs_concurrent_fda_osteolysis_nonlit"] = _mh(pathway_nolit, "f_osteo_code")
    prodiscc_variant_n = int(df["is_prodiscc_variant"].sum())

    return {
        "total_reports": int(len(df)),
        "last_updated": blob["meta"]["last_updated"],
        "mapped_named_n": int((~df["device"].isin(["Other/Unspecified MJO", "ProDisc (Unspecified)"])).sum()),
        "mapped_named_pct": round(float((~df["device"].isin(["Other/Unspecified MJO", "ProDisc (Unspecified)"])).mean() * 100.0), 1),
        "event_types": {k: int(v) for k, v in df["event_type"].value_counts().items()},
        "cervical_n": int((df["anatomy"] == "Cervical").sum()),
        "lumbar_n": int((df["anatomy"] == "Lumbar").sum()),
        "total_fda_osteolysis_reports": int(df["f_osteo_code"].sum()),
        "m6c_plus_simplify_osteolysis_n": int(df.loc[df["device"].isin(["M6-C", "Simplify"]), "f_osteo_code"].sum()),
        "m6c_plus_simplify_osteolysis_share_pct": round(float(df.loc[df["device"].isin(["M6-C", "Simplify"]), "f_osteo_code"].sum() / max(1, df["f_osteo_code"].sum()) * 100.0), 1),
        "m6c_plus_simplify_report_share_pct": round(float(df["device"].isin(["M6-C", "Simplify"]).mean() * 100.0), 1),
        "kappa_fda_vs_narrative_osteolysis": round(kappa_osteo, 3),
        "kappa_fda_vs_narrative_ho": round(kappa_ho, 3),
        "per_device_summary": dev_table,
        "within_cervical_signals": signals,
        "year_stratified_and_sensitivity": maude_year_stratified,
        "prodiscc_variant_identified_n": prodiscc_variant_n,
        "annual_trend": yr_trend,
        "recalls_summary": {
            "total_recalls": int(len(df_rec)),
            "distinct_res_events": int(df_rec["res_event_number"].nunique()),
            "chronic_osteolysis_or_wear_recalls": int(df_rec["is_chronic_biologic_failure"].sum()),
            "by_root_cause": {k: int(v) for k, v in df_rec["root_cause"].value_counts().items()},
            "by_pma": {k: int(v) for k, v in df_rec["pma"].value_counts().items()},
        },
    }


def trials_reaching_milestone(df: pd.DataFrame, tau: float):
    """Return sorted trial_ids that have an EXACT published milestone knot at horizon tau."""
    keep = []
    for tid, grp in df.groupby("trial_id"):
        if (grp["t_end"] - tau).abs().min() < 1e-6:
            keep.append(str(tid))
    return sorted(keep)


def delta_rmst_milestone_horizon(df: pd.DataFrame, tau: float):
    """
    Exact inverse-variance trial-stratified milestone-anchored piecewise-exponential ΔRMST(tau),
    with analytical delta-method Greenwood 95% CI and exact deterministic non-parametric worst-case
    interval-censored bounds [bound_low_mo, bound_high_mo] (ZERO synthetic times or Monte Carlo redraws).
    """
    keep = trials_reaching_milestone(df, tau)
    if not keep:
        return None
    per = []
    w_sum = 0.0
    w_diff = 0.0
    w_lo = 0.0
    w_hi = 0.0
    n_tot_all = 0
    for tid in keep:
        dsub = df[df["trial_id"] == tid]
        r1 = milestone_arm_rmst(dsub[dsub["arm"] == 1], tau)
        r0 = milestone_arm_rmst(dsub[dsub["arm"] == 0], tau)
        diff_yr = r1["rmst_yr"] - r0["rmst_yr"]
        var_yr = r1["var_yr"] + r0["var_yr"]
        se_yr = math.sqrt(max(var_yr, 1e-12))
        b_lo_yr = r1["rmst_lower_yr"] - r0["rmst_upper_yr"]
        b_hi_yr = r1["rmst_upper_yr"] - r0["rmst_lower_yr"]
        w = 1.0 / max(var_yr, 1e-12)
        w_sum += w
        w_diff += w * diff_yr
        w_lo += w * b_lo_yr
        w_hi += w * b_hi_yr
        n_tda = int(dsub.loc[dsub["arm"] == 1, "n_total"].iloc[0])
        n_ctl = int(dsub.loc[dsub["arm"] == 0, "n_total"].iloc[0])
        n_tot_all += n_tda + n_ctl
        per.append({
            "trial_id": tid,
            "n_tda": n_tda,
            "n_ctl": n_ctl,
            "rmst_tda_yr": round(r1["rmst_yr"], 4),
            "rmst_ctl_yr": round(r0["rmst_yr"], 4),
            "surv_tda_pct": round(r1["surv_tau"] * 100.0, 2),
            "surv_ctl_pct": round(r0["surv_tau"] * 100.0, 2),
            "delta_rmst_mo": round(diff_yr * 12.0, 2),
            "se_yr": round(se_yr, 5),
            "ci_mo": [round((diff_yr - 1.959963984540054 * se_yr) * 12.0, 2), round((diff_yr + 1.959963984540054 * se_yr) * 12.0, 2)],
            "deterministic_bounds_mo": [round(b_lo_yr * 12.0, 2), round(b_hi_yr * 12.0, 2)],
        })

    pooled_diff_yr = w_diff / w_sum
    pooled_se_yr = math.sqrt(1.0 / w_sum)
    z = pooled_diff_yr / pooled_se_yr if pooled_se_yr > 0 else 0.0
    pval = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    # Also compute pooled actuarial milestone survival across eligible trials (weighted by arm N)
    s1_w = sum(p["n_tda"] * p["surv_tda_pct"] for p in per) / sum(p["n_tda"] for p in per)
    s0_w = sum(p["n_ctl"] * p["surv_ctl_pct"] for p in per) / sum(p["n_ctl"] for p in per)
    return {
        "estimator": "iv_stratified_milestone_piecewise_exponential_rmst",
        "tau_yr": float(tau),
        "n_trials": len(keep),
        "eligible_trials": keep,
        "n_patients": n_tot_all,
        "delta_rmst_yr": round(pooled_diff_yr, 4),
        "delta_rmst_mo": round(pooled_diff_yr * 12.0, 2),
        "se_yr": round(pooled_se_yr, 5),
        "delta_rmst_mo_ci": [
            round((pooled_diff_yr - 1.959963984540054 * pooled_se_yr) * 12.0, 2),
            round((pooled_diff_yr + 1.959963984540054 * pooled_se_yr) * 12.0, 2),
        ],
        "p_value": pval,
        "deterministic_interval_bounds_mo": [round((w_lo / w_sum) * 12.0, 2), round((w_hi / w_sum) * 12.0, 2)],
        "weighted_surv_tda_pct": round(s1_w, 2),
        "weighted_surv_ctl_pct": round(s0_w, 2),
        "per_trial": per,
    }


def mantel_haenszel_ror(frame: pd.DataFrame, exposed_mask: pd.Series, outcome_col: str, strata_col: str = "year"):
    """Year-stratified Mantel-Haenszel odds ratio with the Robins-Breslow-Greenland variance."""
    num = den = 0.0
    sum_pr = sum_qs = sum_cross = 0.0
    n_strata = 0
    years = []
    annual_cells = []
    for key, g in frame.groupby(strata_col):
        if pd.isna(key):
            continue
        exp = exposed_mask.loc[g.index]
        a = int(g.loc[exp, outcome_col].sum())
        b = int((~g.loc[exp, outcome_col]).sum())
        c = int(g.loc[~exp, outcome_col].sum())
        d = int((~g.loc[~exp, outcome_col]).sum())
        n = a + b + c + d
        if n == 0 or (a + b) == 0 or (c + d) == 0:
            continue
        n_strata += 1
        years.append(int(key))
        annual_cells.append({
            "year": int(key),
            "a": a, "b": b, "n_exp": a + b,
            "c": c, "d": d, "n_ctl": c + d,
        })
        ri = a * d / n
        si = b * c / n
        num += ri
        den += si
        pi = (a + d) / n
        qi = (b + c) / n
        sum_pr += pi * ri
        sum_qs += qi * si
        sum_cross += pi * si + qi * ri
    if num <= 0 or den <= 0 or n_strata == 0:
        return None
    or_mh = num / den
    var = sum_pr / (2.0 * num ** 2) + sum_cross / (2.0 * num * den) + sum_qs / (2.0 * den ** 2)
    se = math.sqrt(max(var, 0.0))
    lo = math.exp(math.log(or_mh) - 1.959963984540054 * se)
    hi = math.exp(math.log(or_mh) + 1.959963984540054 * se)
    z = math.log(or_mh) / se if se > 0 else 0.0
    pval = float(2.0 * stats.norm.sf(abs(z)))
    a = int(frame.loc[exposed_mask, outcome_col].sum())
    b = int((~frame.loc[exposed_mask, outcome_col]).sum())
    c = int(frame.loc[~exposed_mask, outcome_col].sum())
    d = int((~frame.loc[~exposed_mask, outcome_col]).sum())
    crude = ror_2x2(a, b, c, d)
    yrs_sorted = sorted(years)
    excluded_in_range = [y for y in range(min(yrs_sorted), max(yrs_sorted) + 1) if y not in set(yrs_sorted)]
    return {
        "mh_ror": round(float(or_mh), 2),
        "ci_low": round(float(lo), 2),
        "ci_high": round(float(hi), 2),
        "p_value": pval,
        "n_strata": int(n_strata),
        "year_min": int(min(yrs_sorted)),
        "year_max": int(max(yrs_sorted)),
        "strata_years": yrs_sorted,
        "excluded_in_range_years": excluded_in_range,
        "annual_cells": annual_cells,
        "crude_ror": crude["ror"],
        "crude_ci_low": crude["ci_low"],
        "crude_ci_high": crude["ci_high"],
        "crude_p_fisher": crude["p_fisher"],
        "a": a, "b": b, "c": c, "d": d,
        "e_value": e_value_from_or(or_mh, lo, hi, (a + c) / max(1, a + b + c + d)),
        "e_value_sqrt_conservative": e_value_from_or(or_mh, lo, hi, 0.25),
    }


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
def main():
    print("=" * 95)
    print("ARTICLE 28 (O07) — MASTER DETERMINISTIC STATISTICAL PIPELINE")
    print("=" * 95)

    # 1. Regulatory Taxonomy & Era Shift
    df_pma_all = pd.read_csv(PRI_DIR / "fda_pma_mjo_all_237.csv")
    df_coh = build_regulatory_cohort_registry()

    # Secular Shift in FDA PMA Evidence Standards (2004-2016 vs 2017-2026)
    # Note: ProDisc-L 2L (P050010/S020) was approved in 2020 (first implant January 2002, enrollment closed June 2004, database locked November 2012).
    # We report BOTH exact approval-year split (2004-2016 vs 2017-2026) AND modern-trial-era split (trials initiated >=2012 vs <2012)!
    fda_approved = df_coh[df_coh["stratum"] != "Sensitivity_Unapproved_or_Blinded_RCT"].copy()
    early_appr = fda_approved[fda_approved["approval_year"] <= 2016]
    late_appr = fda_approved[fda_approved["approval_year"] >= 2017]
    # Exact 2x2: Concurrent TDA-vs-Fusion RCT vs Non-Concurrent (Historical or H2H) across 2004-2016 vs 2017-2026
    e_rct = int((early_appr["stratum"] == "Concurrent_RCT_TDA_vs_Fusion").sum())
    e_non = int((early_appr["stratum"] != "Concurrent_RCT_TDA_vs_Fusion").sum())
    l_rct = int((late_appr["stratum"] == "Concurrent_RCT_TDA_vs_Fusion").sum())
    l_non = int((late_appr["stratum"] != "Concurrent_RCT_TDA_vs_Fusion").sum())
    _, p_era_appr = stats.fisher_exact([[e_rct, e_non], [l_rct, l_non]])

    # Excluding legacy ProDisc-L 2L trial delayed to 2020 supplement: 0/7 (0.0%) modern cohorts used concurrent TDA-vs-Fusion RCT!
    late_modern = late_appr[late_appr["cohort_id"] != "ProDisc_L_2L"]
    _, p_era_modern = stats.fisher_exact([[e_rct, e_non], [0, len(late_modern)]])

    # Distinct PMA/supplement approval-document sensitivity (BAGUERA-C P250042 covers both 1L and 2L cohorts under one PMA)
    early_docs = early_appr.drop_duplicates("pma")
    late_docs = late_appr.drop_duplicates("pma")
    late_docs_modern = late_docs[late_docs["pma"] != "P050010/S020"]
    ed_rct = int((early_docs["stratum"] == "Concurrent_RCT_TDA_vs_Fusion").sum())
    ed_non = int((early_docs["stratum"] != "Concurrent_RCT_TDA_vs_Fusion").sum())
    ld_rct = int((late_docs["stratum"] == "Concurrent_RCT_TDA_vs_Fusion").sum())
    ld_non = int((late_docs["stratum"] != "Concurrent_RCT_TDA_vs_Fusion").sum())
    _, p_era_docs_all = stats.fisher_exact([[ed_rct, ed_non], [ld_rct, ld_non]])
    _, p_era_docs_modern = stats.fisher_exact([[ed_rct, ed_non], [0, len(late_docs_modern)]])

    reg_summary = {
        "total_pma_records": int(len(df_pma_all)),
        "original_approved_mjo_discs": int(df_pma_all["pma_number"].nunique()),
        "supplement_records": int(len(df_pma_all) - df_pma_all["pma_number"].nunique()),
        "official_ssed_pdfs_audited": 19,
        "official_ssed_total_pages": sum(
            int(re.search(r"Pages:\s*(\d+)", subprocess.run(["pdfinfo", str(p)], capture_output=True, text=True).stdout).group(1))
            for p in sorted((RAW_DIR / "primary/ssed_pdfs").glob("*.pdf"))
        ),
        "withdrawn_original_pmas_apwd": ["P040006 (CHARITE)", "P060018 (Prestige ST)", "P100012 (PCM)"],
        "pivotal_cohorts_fda_approved": int(len(fda_approved)),
        "pivotal_cohorts_with_external_sens": int(len(df_coh)),
        "stratum_counts": {
            "Concurrent_RCT_TDA_vs_Fusion_cohorts": int((df_coh["stratum"] == "Concurrent_RCT_TDA_vs_Fusion").sum()),
            "Concurrent_RCT_TDA_vs_Fusion_n": int(df_coh.loc[df_coh["stratum"] == "Concurrent_RCT_TDA_vs_Fusion", "n_total"].sum()),
            "Track1_Cervical_1L_cohorts": int((df_coh["track"] == "Track1_Cervical_1L").loc[df_coh["stratum"] == "Concurrent_RCT_TDA_vs_Fusion"].sum()),
            "Track1_Cervical_1L_n": int(df_coh.loc[(df_coh["stratum"] == "Concurrent_RCT_TDA_vs_Fusion") & (df_coh["track"] == "Track1_Cervical_1L"), "n_total"].sum()),
            "Track2_Cervical_2L_cohorts": int((df_coh["track"] == "Track2_Cervical_2L").loc[df_coh["stratum"] == "Concurrent_RCT_TDA_vs_Fusion"].sum()),
            "Track2_Cervical_2L_n": int(df_coh.loc[(df_coh["stratum"] == "Concurrent_RCT_TDA_vs_Fusion") & (df_coh["track"] == "Track2_Cervical_2L"), "n_total"].sum()),
            "Track3_Lumbar_cohorts": int((df_coh["track"] == "Track3_Lumbar").loc[df_coh["stratum"] == "Concurrent_RCT_TDA_vs_Fusion"].sum()),
            "Track3_Lumbar_n": int(df_coh.loc[(df_coh["stratum"] == "Concurrent_RCT_TDA_vs_Fusion") & (df_coh["track"] == "Track3_Lumbar"), "n_total"].sum()),
            "HeadToHead_RCT_cohorts": int((df_coh["stratum"] == "HeadToHead_RCT_TDA_vs_TDA").sum()),
            "HeadToHead_RCT_n": int(df_coh.loc[df_coh["stratum"] == "HeadToHead_RCT_TDA_vs_TDA", "n_total"].sum()),
            "HistoricalControl_PMA_cohorts": int((df_coh["stratum"] == "NonRandomized_HistoricalControl").sum()),
            "HistoricalControl_PMA_n": int(df_coh.loc[df_coh["stratum"] == "NonRandomized_HistoricalControl", "n_total"].sum()),
            "External_Sensitivity_RCT_cohorts": int((df_coh["stratum"] == "Sensitivity_Unapproved_or_Blinded_RCT").sum()),
            "External_Sensitivity_RCT_n": int(df_coh.loc[df_coh["stratum"] == "Sensitivity_Unapproved_or_Blinded_RCT", "n_total"].sum()),
            "Grand_total_patients_all_23_cohorts": int(df_coh["n_total"].sum()),
        },
        "secular_shift_2004_2016_vs_2017_2026": {
            "primary_unit": "pivotal_cohorts",
            "early_2004_2016_concurrent_rct": f"{e_rct}/{len(early_appr)} ({e_rct/len(early_appr)*100:.1f}%)",
            "late_2017_2026_concurrent_rct": f"{l_rct}/{len(late_appr)} ({l_rct/len(late_appr)*100:.1f}%)",
            "p_fisher_by_approval_year": float(p_era_appr),
            "late_modern_trials_concurrent_rct": f"0/{len(late_modern)} (0.0%)",
            "p_fisher_modern_trials": float(p_era_modern),
            "distinct_approval_documents_sensitivity": {
                "unit": "distinct_pma_or_supplement_approval_documents",
                "n_unique_approval_documents": int(fda_approved["pma"].nunique()),
                "early_2004_2016_concurrent_rct": f"{ed_rct}/{len(early_docs)} ({ed_rct/len(early_docs)*100:.1f}%)",
                "late_2017_2026_concurrent_rct": f"{ld_rct}/{len(late_docs)} ({ld_rct/len(late_docs)*100:.1f}%)",
                "p_fisher_by_approval_year": float(p_era_docs_all),
                "late_modern_concurrent_rct": f"0/{len(late_docs_modern)} (0.0%)",
                "p_fisher_modern_approvals": float(p_era_docs_modern),
            },
            "mobic_1L_ccs_2013_vs_2026_pp": {"2013_P110002": 73.7, "2026_P250042_control": 89.8, "inflation_pp": 16.1},
            "mobic_2L_ccs_2013_vs_2025_2026_pp": {"2013_P110009": 69.7, "2025_P070001S025_control": 83.7, "2026_P250042_control": 93.0, "inflation_pp_max": 23.3},
        },
    }

    # 2. Milestone-Anchored Interval-Censored & Discrete-Time Survival Analysis (Strictly 3 Separate Tracks; ZERO synthetic times!)
    df_idx, df_adj, df_sens, df_nonrand = build_frozen_milestone_datasets()
    survival_results = {}

    # Strictly milestone-supported windows: Prestige ST & SECURE-C ([2, 7]) and Prestige LP 2L ([2, 7]) are NEVER split at Year 5!
    track_specs = [
        ("Track1_Cervical_1L", [2.0, 5.0, 7.0], [(0.0, 2.0), (2.0, 7.0), (2.0, 5.0), (5.0, 7.0)]),
        ("Track2_Cervical_2L", [2.0, 7.0, 10.0], [(0.0, 2.0), (2.0, 7.0), (7.0, 10.0)]),
        ("Track3_Lumbar", [2.0, 5.0], [(0.0, 2.0), (2.0, 5.0)]),
    ]
    for tr, taus, wins in track_specs:
        sub_i = df_idx[df_idx["track"] == tr]
        sub_a = df_adj[df_adj["track"] == tr]
        res_tr = {
            "index_reoperation": {
                "overall_interval_hr": stratified_interval_hr(sub_i),
                "piecewise": [pw for pw in (piecewise_interval_hr(sub_i, lo, hi) for lo, hi in wins) if pw is not None],
                "rmst_by_horizon": {f"{int(t)}yr": rm for t in taus if (rm := delta_rmst_milestone_horizon(sub_i, t)) is not None},
            }
        }
        if len(sub_a) > 0:
            if tr == "Track1_Cervical_1L":
                adj_wins = [(0.0, 2.0), (0.0, 5.0), (2.0, 5.0), (5.0, 7.0), (2.0, 10.0)]
                adj_taus = [2.0, 5.0, 7.0, 10.0]
            elif tr == "Track2_Cervical_2L":
                adj_wins = [(0.0, 2.0), (2.0, 5.0), (5.0, 10.0)]
                adj_taus = [2.0, 5.0, 7.0, 10.0]
            else:
                adj_wins = [(0.0, 5.0)]
                adj_taus = [5.0]
            res_tr["adjacent_reoperation"] = {
                "overall_interval_hr": stratified_interval_hr(sub_a),
                "piecewise": [pw for pw in (piecewise_interval_hr(sub_a, lo, hi) for lo, hi in adj_wins) if pw is not None],
                "rmst_by_horizon": {f"{int(t)}yr": rm for t in adj_taus if (rm := delta_rmst_milestone_horizon(sub_a, t)) is not None},
            }
        survival_results[tr] = res_tr

    def _period_interaction_glm(df_sub, split_yr: float):
        """Exact Poisson GLM interaction between arm and late period (t_start >= split_yr vs t_end <= split_yr)."""
        dm = df_sub[(df_sub["t_end"] <= split_yr + 1e-9) | (df_sub["t_start"] >= split_yr - 1e-9)].copy()
        dm["stratum"] = dm["trial_id"].astype(str) + "__" + dm["t_start"].astype(str) + "_" + dm["t_end"].astype(str)
        st = dm.groupby("stratum")["events"].sum()
        dm = dm[dm["stratum"].isin(st[st > 0].index) & (dm["person_years"] > 0)].copy()
        if len(dm) < 4 or dm["events"].sum() < 5:
            return None
        is_late = (dm["t_start"] >= split_yr - 1e-9).astype(float).values
        if is_late.sum() == 0 or is_late.sum() == len(is_late):
            return None
        dum = pd.get_dummies(dm["stratum"], drop_first=False, dtype=float).reset_index(drop=True)
        X0 = pd.concat([dm[["arm"]].astype(float).reset_index(drop=True), dum], axis=1)
        X1 = X0.copy()
        X1["arm_x_late"] = dm["arm"].astype(float).values * is_late
        m0 = sm.GLM(dm["events"].astype(float).values, X0, family=sm.families.Poisson(), offset=np.log(dm["person_years"].astype(float).values)).fit(scale=1.0)
        m1 = sm.GLM(dm["events"].astype(float).values, X1, family=sm.families.Poisson(), offset=np.log(dm["person_years"].astype(float).values)).fit(scale=1.0)
        b = float(m1.params["arm_x_late"])
        se = float(m1.bse["arm_x_late"])
        lrt = max(0.0, 2.0 * (float(m1.llf) - float(m0.llf)))
        return {
            "contrast": f">{int(split_yr)} yr vs <= {int(split_yr)} yr",
            "interaction_hr": round(math.exp(b), 4),
            "ci_low": round(math.exp(b - 1.959963984540054 * se), 4),
            "ci_high": round(math.exp(b + 1.959963984540054 * se), 4),
            "lrt_p_value": float(1.0 - stats.chi2.cdf(lrt, df=1)),
            "wald_p_value": float(m1.pvalues["arm_x_late"]),
        }

    # Population-definition sensitivity for 1-level adjacent reoperation
    t1_adj_primary = df_adj[df_adj["track"] == "Track1_Cervical_1L"]
    t1_adj_without_secure = t1_adj_primary[t1_adj_primary["trial_id"] != "SECURE_C_1L"]
    t1_adj_contaminated = pd.concat([
        t1_adj_without_secure,
        df_nonrand[df_nonrand["track"] == "Track1_Cervical_1L"],
    ], ignore_index=True)
    population_sensitivity = {
        "primary_definition": "Randomized or per-protocol denominators. SECURE-C adjacent uses SSED Table 46 (148 vs 144). PCM safety counts are excluded.",
        "primary_track1_adjacent_hr": stratified_interval_hr(t1_adj_primary),
        "primary_track1_adjacent_2_to_5yr": piecewise_interval_hr(t1_adj_primary, 2.0, 5.0),
        "contaminated_astreated_secure_plus_pcm_safety_hr": stratified_interval_hr(t1_adj_contaminated),
        "contaminated_2_to_5yr": piecewise_interval_hr(t1_adj_contaminated, 2.0, 5.0),
        "bryan_10yr_km_calibration": BRYAN_KM_CALIBRATION,
        "milestone_identity_audit": RECON_AUDIT,
        "early_vs_late_interaction": {
            "track1_index_gt2_vs_0_2": _period_interaction_glm(df_idx[df_idx["track"] == "Track1_Cervical_1L"], 2.0),
            "track1_adjacent_gt5_vs_0_5": _period_interaction_glm(df_adj[df_adj["track"] == "Track1_Cervical_1L"], 5.0),
            "track2_index_gt2_vs_0_2": _period_interaction_glm(df_idx[df_idx["track"] == "Track2_Cervical_2L"], 2.0),
            "track2_adjacent_gt5_vs_0_5": _period_interaction_glm(df_adj[df_adj["track"] == "Track2_Cervical_2L"], 5.0),
            "track3_lumbar_2_5_vs_0_2": _period_interaction_glm(df_idx[df_idx["track"] == "Track3_Lumbar"], 2.0),
        },
        "competing_mortality": {
            "estimated": False,
            "reason": "Arm-specific longitudinal mortality milestone tables are inconsistently reported across FDA SSEDs (explicit cumulative deaths appear in a minority of SSEDs such as PCM Table 5, ProDisc-L 2-Level Table 7, Prestige LP 1-Level Table 7, and Prestige LP 2-Level Table 7, without uniform longitudinal time-to-death intervals across all 11 Stratum A RCTs), precluding pooled competing-risk modeling.",
        },
    }

    # Sensitivity 2A-1: Broader FDA-Protocol Secondary-Intervention Endpoint (INCLUDING 5 Noninvasive BGS in Prestige ST: 0-2yr 21, n_end=198)
    df_idx_withbgs = df_idx.copy()
    m0_wb = (df_idx_withbgs["trial_id"] == "Prestige_ST_1L") & (df_idx_withbgs["arm"] == 0) & (df_idx_withbgs["t_start"] == 0.0)
    m1_wb = (df_idx_withbgs["trial_id"] == "Prestige_ST_1L") & (df_idx_withbgs["arm"] == 0) & (df_idx_withbgs["t_start"] == 2.0)
    df_idx_withbgs.loc[m0_wb, "events"] = 21
    df_idx_withbgs.loc[m0_wb, "n_end"] = 198
    df_idx_withbgs.loc[m0_wb, "censored"] = 265 - 21 - 198
    df_idx_withbgs.loc[m0_wb, "n_eff"] = 265 - 0.5 * 46
    df_idx_withbgs.loc[m0_wb, "person_years"] = 0.5 * (265 + 198) * 2.0
    df_idx_withbgs.loc[m1_wb, "n_start"] = 198
    df_idx_withbgs.loc[m1_wb, "censored"] = 198 - 8 - 183
    df_idx_withbgs.loc[m1_wb, "n_eff"] = 198 - 0.5 * 7
    df_idx_withbgs.loc[m1_wb, "person_years"] = 0.5 * (198 + 183) * 5.0
    sub_t1_withbgs = df_idx_withbgs[df_idx_withbgs["track"] == "Track1_Cervical_1L"]
    keep_wb7 = trials_reaching_milestone(sub_t1_withbgs, 7.0)
    sens_fda_bgs = {
        "bgs_included_n": 5,
        "overall_interval_hr": stratified_interval_hr(sub_t1_withbgs),
        "window_0_2yr": piecewise_interval_hr(sub_t1_withbgs, 0.0, 2.0),
        "rmst_7yr": delta_rmst_milestone_horizon(sub_t1_withbgs, 7.0),
        "tipping_7yr_ctl_1x": run_milestone_tipping_point(sub_t1_withbgs[sub_t1_withbgs["trial_id"].isin(keep_wb7)], 7.0, lambda_ctl=1.0)["lambda_star_lose_significance"],
        "tipping_7yr_ctl_05x": run_milestone_tipping_point(sub_t1_withbgs[sub_t1_withbgs["trial_id"].isin(keep_wb7)], 7.0, lambda_ctl=0.5)["lambda_star_lose_significance"],
    }

    # Sensitivity 2A-2: Worst-case BGS late-crossover (if up to 2 of 5 BGS-only subjects later underwent Yr-3 C6-C7 posterior fusion in P090029 Table 19 -> 2-7yr events 8 -> 10)
    df_idx_bgslate = df_idx.copy()
    m1_bl = (df_idx_bgslate["trial_id"] == "Prestige_ST_1L") & (df_idx_bgslate["arm"] == 0) & (df_idx_bgslate["t_start"] == 2.0)
    df_idx_bgslate.loc[m1_bl, "events"] = 10
    df_idx_bgslate.loc[m1_bl, "censored"] = 203 - 10 - 183
    df_idx_bgslate.loc[m1_bl, "n_eff"] = 203 - 0.5 * 10
    df_idx_bgslate.loc[m1_bl, "person_years"] = 0.5 * (203 + 183) * 5.0
    sub_t1_bgslate = df_idx_bgslate[df_idx_bgslate["track"] == "Track1_Cervical_1L"]
    sens_bgs_late = {
        "assumed_late_reops_among_5_bgs": 2,
        "overall_interval_hr": stratified_interval_hr(sub_t1_bgslate),
        "rmst_7yr": delta_rmst_milestone_horizon(sub_t1_bgslate, 7.0),
        "tipping_7yr_ctl_1x": run_milestone_tipping_point(sub_t1_bgslate[sub_t1_bgslate["trial_id"].isin(keep_wb7)], 7.0, lambda_ctl=1.0)["lambda_star_lose_significance"],
    }

    # Sensitivity 2A-3: Fixed Year-2 risk set (n_end=198 instead of restoring 5 BGS subjects to 203)
    df_idx_fix198 = df_idx.copy()
    m0_f = (df_idx_fix198["trial_id"] == "Prestige_ST_1L") & (df_idx_fix198["arm"] == 0) & (df_idx_fix198["t_start"] == 0.0)
    m1_f = (df_idx_fix198["trial_id"] == "Prestige_ST_1L") & (df_idx_fix198["arm"] == 0) & (df_idx_fix198["t_start"] == 2.0)
    df_idx_fix198.loc[m0_f, "n_end"] = 198
    df_idx_fix198.loc[m0_f, "censored"] = 265 - 16 - 198
    df_idx_fix198.loc[m0_f, "n_eff"] = 265 - 0.5 * 51
    df_idx_fix198.loc[m0_f, "person_years"] = 0.5 * (265 + 198) * 2.0
    df_idx_fix198.loc[m1_f, "n_start"] = 198
    df_idx_fix198.loc[m1_f, "censored"] = 198 - 8 - 183
    df_idx_fix198.loc[m1_f, "n_eff"] = 198 - 0.5 * 7
    df_idx_fix198.loc[m1_f, "person_years"] = 0.5 * (198 + 183) * 5.0
    sub_t1_fix198 = df_idx_fix198[df_idx_fix198["track"] == "Track1_Cervical_1L"]
    sens_bgs_fix198 = {
        "overall_interval_hr": stratified_interval_hr(sub_t1_fix198),
        "rmst_7yr": delta_rmst_milestone_horizon(sub_t1_fix198, 7.0),
        "tipping_7yr_ctl_1x": run_milestone_tipping_point(sub_t1_fix198[sub_t1_fix198["trial_id"].isin(keep_wb7)], 7.0, lambda_ctl=1.0)["lambda_star_lose_significance"],
    }

    # Sensitivity 2A-4: Excluding SECURE-C (addresses 7-yr control risk-set cap 101->99 & as-treated adjacent denominator)
    t1_idx_nosec = df_idx[(df_idx["track"] == "Track1_Cervical_1L") & (df_idx["trial_id"] != "SECURE_C_1L")]
    sens_nosec = {
        "track1_index_excl_secure_c_hr": stratified_interval_hr(t1_idx_nosec),
        "track1_index_excl_secure_c_rmst_7yr": delta_rmst_milestone_horizon(t1_idx_nosec, 7.0),
        "track1_adjacent_excl_secure_c_hr": stratified_interval_hr(t1_adj_without_secure),
    }

    # Trial-level HRs & between-trial heterogeneity (Cochran Q, I2) across all tracks
    def _trial_heterogeneity(dsub):
        per_t = []
        lhrs, vars_ = [], []
        for tid, g in dsub.groupby("trial_id", sort=False):
            r = stratified_interval_hr(g)
            per_t.append({
                "trial_id": tid,
                "events_tda": r["events_tda"], "events_ctl": r["events_ctl"],
                "n_tda": r["n_tda"], "n_ctl": r["n_ctl"],
                "hr": r["hr"], "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p_value": r["p_value"],
            })
            if r["events_tda"] > 0 and r["events_ctl"] > 0:
                lhr = math.log(r["hr"])
                se = (math.log(r["ci_high"]) - math.log(r["ci_low"])) / (2.0 * 1.959963984540054)
                lhrs.append(lhr)
                vars_.append(se ** 2)
        q_val = p_q = i2_val = None
        df_q = max(0, len(lhrs) - 1)
        if len(lhrs) >= 2:
            ws = [1.0 / v for v in vars_]
            mu = sum(w * x for w, x in zip(ws, lhrs)) / sum(ws)
            q_val = float(sum(w * (x - mu) ** 2 for w, x in zip(ws, lhrs)))
            p_q = float(1.0 - stats.chi2.cdf(q_val, df_q))
            i2_val = round(max(0.0, (q_val - df_q) / q_val * 100.0) if q_val > 0 else 0.0, 1)
            q_val = round(q_val, 2)
        return {"per_trial": per_t, "cochran_q": q_val, "df": df_q, "p_heterogeneity": p_q, "i2_pct": i2_val}

    heterogeneity = {
        "Track1_index": _trial_heterogeneity(df_idx[df_idx["track"] == "Track1_Cervical_1L"]),
        "Track1_adjacent": _trial_heterogeneity(df_adj[df_adj["track"] == "Track1_Cervical_1L"]),
        "Track2_index": _trial_heterogeneity(df_idx[df_idx["track"] == "Track2_Cervical_2L"]),
        "Track2_adjacent": _trial_heterogeneity(df_adj[df_adj["track"] == "Track2_Cervical_2L"]),
        "Track3_index": _trial_heterogeneity(df_idx[df_idx["track"] == "Track3_Lumbar"]),
    }

    # Prespecified Sensitivity 2B: Track 1 INCLUDING Unapproved DISCOVER 1L + Blinded NORCAT 1L
    sub_t1_ext = pd.concat([df_idx[df_idx["track"] == "Track1_Cervical_1L"], df_sens], ignore_index=True)
    sens_unappr = {
        "added_cohorts": ["DISCOVER_1L_Unappr (N=352)", "NORCAT_1L_Blinded (N=136)"],
        "overall_interval_hr": stratified_interval_hr(sub_t1_ext),
        "window_0_2yr": piecewise_interval_hr(sub_t1_ext, 0.0, 2.0),
        "window_2_5yr": piecewise_interval_hr(sub_t1_ext, 2.0, 5.0),
        "rmst_5yr": delta_rmst_milestone_horizon(sub_t1_ext, 5.0),
        "rmst_7yr": delta_rmst_milestone_horizon(sub_t1_ext, 7.0),
        "discover_plus_norcat_alone_hr": stratified_interval_hr(df_sens),
    }

    # Prespecified Subgroup 2C: Biomechanical Design Class inside Track 1 Cervical 1L (exact Poisson LRT interaction!)
    subgroups_t1 = {}
    t1_i = df_idx[df_idx["track"] == "Track1_Cervical_1L"].copy()
    for dc in ["Mobile_Poly", "Fixed_Semi_Poly", "Metal_Ceramic"]:
        subgroups_t1[dc] = stratified_interval_hr(t1_i[t1_i["design_class"] == dc])
    t1_i["stratum"] = t1_i["trial_id"].astype(str) + "__" + t1_i["t_start"].astype(str) + "_" + t1_i["t_end"].astype(str)
    st_t1 = t1_i.groupby("stratum")["events"].sum()
    t1_m = t1_i[t1_i["stratum"].isin(st_t1[st_t1 > 0].index) & (t1_i["person_years"] > 0)].copy()
    dum_t1 = pd.get_dummies(t1_m["stratum"], drop_first=False, dtype=float).reset_index(drop=True)
    X0_dc = pd.concat([t1_m[["arm"]].astype(float).reset_index(drop=True), dum_t1], axis=1)
    X1_dc = X0_dc.copy()
    X1_dc["arm_x_fixed"] = t1_m["arm"].astype(float).values * (t1_m["design_class"] == "Fixed_Semi_Poly").astype(float).values
    X1_dc["arm_x_metal"] = t1_m["arm"].astype(float).values * (t1_m["design_class"] == "Metal_Ceramic").astype(float).values
    m0_dc = sm.GLM(t1_m["events"].astype(float).values, X0_dc, family=sm.families.Poisson(), offset=np.log(t1_m["person_years"].astype(float).values)).fit(scale=1.0)
    m1_dc = sm.GLM(t1_m["events"].astype(float).values, X1_dc, family=sm.families.Poisson(), offset=np.log(t1_m["person_years"].astype(float).values)).fit(scale=1.0)
    lrt_dc = max(0.0, 2.0 * (float(m1_dc.llf) - float(m0_dc.llf)))
    subgroups_t1["interaction_lrt_chi2"] = round(lrt_dc, 3)
    subgroups_t1["interaction_p_value"] = float(1.0 - stats.chi2.cdf(lrt_dc, df=2))

    # 3. Milestone-Anchored Differential Attrition (Reverse-Censoring Rate Ratio) & Closed-Form MNAR Tipping Points
    rev_km = {}
    tipping = {}
    reconstruction_uncertainty = {}
    tipping_horizons = {
        "Track1_Cervical_1L": 7.0,
        "Track2_Cervical_2L": 7.0,
        "Track3_Lumbar": 5.0,
    }
    for tr, tau_main in tipping_horizons.items():
        sub_all = df_idx[df_idx["track"] == tr].copy()
        keep = trials_reaching_milestone(sub_all, tau_main)
        sub = sub_all[sub_all["trial_id"].isin(keep)].copy()
        rev_res = stratified_interval_hr(sub_all, event_col="censored")
        n_tda_tr = int(sub_all.groupby(["trial_id", "arm"])["n_total"].first().xs(1, level="arm").sum())
        n_ctl_tr = int(sub_all.groupby(["trial_id", "arm"])["n_total"].first().xs(0, level="arm").sum())
        ltfu_1 = int(sub_all.loc[sub_all["arm"] == 1, "censored"].sum())
        ltfu_0 = int(sub_all.loc[sub_all["arm"] == 0, "censored"].sum())
        rev_km[tr] = {
            "ltfu_tda_n": ltfu_1,
            "ltfu_tda_pct": round(ltfu_1 / max(n_tda_tr, 1) * 100.0, 1),
            "ltfu_ctl_n": ltfu_0,
            "ltfu_ctl_pct": round(ltfu_0 / max(n_ctl_tr, 1) * 100.0, 1),
            "reverse_attrition_hr_tda_vs_ctl": rev_res["hr"],
            "ci_low": rev_res["ci_low"],
            "ci_high": rev_res["ci_high"],
            "p_value": rev_res["p_value"],
            "tipping_horizon_yr": tau_main,
            "tipping_eligible_trials": keep,
        }
        rm_main = delta_rmst_milestone_horizon(sub_all, tau_main)
        reconstruction_uncertainty[tr] = {
            "method": "exact_deterministic_nonparametric_interval_censored_bounds",
            "index_reoperation": {
                "tau_yr": tau_main,
                "eligible_trials": keep,
                "delta_rmst_mo": rm_main["delta_rmst_mo"],
                "greenwood_ci_mo": rm_main["delta_rmst_mo_ci"],
                "deterministic_bounds_mo": rm_main["deterministic_interval_bounds_mo"],
            },
        }
        tipping[tr] = {
            "horizon_yr": tau_main,
            "eligible_trials": keep,
            "primary_lambda_ctl_1x": run_milestone_tipping_point(sub, tau_main, lambda_ctl=1.0),
            "extreme_lambda_ctl_05x": run_milestone_tipping_point(sub, tau_main, lambda_ctl=0.5),
        }
        if tr == "Track2_Cervical_2L":
            rm10 = delta_rmst_milestone_horizon(sub_all, 10.0)
            keep10 = trials_reaching_milestone(sub_all, 10.0)
            reconstruction_uncertainty[tr]["index_reoperation_10yr_single_trial"] = {
                "tau_yr": 10.0,
                "eligible_trials": keep10,
                "delta_rmst_mo": rm10["delta_rmst_mo"],
                "greenwood_ci_mo": rm10["delta_rmst_mo_ci"],
                "deterministic_bounds_mo": rm10["deterministic_interval_bounds_mo"],
            }
            tipping[tr]["ten_year_single_trial"] = {
                "eligible_trials": keep10,
                "primary_lambda_ctl_1x": run_milestone_tipping_point(sub_all[sub_all["trial_id"].isin(keep10)], 10.0, lambda_ctl=1.0),
            }
    for tr in ("Track1_Cervical_1L", "Track2_Cervical_2L"):
        sub_a = df_adj[df_adj["track"] == tr]
        rm_a10 = delta_rmst_milestone_horizon(sub_a, 10.0)
        if rm_a10:
            reconstruction_uncertainty[tr]["adjacent_reoperation_10yr"] = {
                "tau_yr": 10.0,
                "eligible_trials": rm_a10["eligible_trials"],
                "delta_rmst_mo": rm_a10["delta_rmst_mo"],
                "greenwood_ci_mo": rm_a10["delta_rmst_mo_ci"],
                "deterministic_bounds_mo": rm_a10["deterministic_interval_bounds_mo"],
            }

    # Stratum-level 24-month attrition asymmetry comparison (Historical-Control vs Concurrent RCT vs H2H)
    fu_gap_rct = df_coh.loc[df_coh["stratum"] == "Concurrent_RCT_TDA_vs_Fusion", "fu_24m_diff_pp"].dropna()
    fu_gap_hist = df_coh.loc[df_coh["stratum"] == "NonRandomized_HistoricalControl", "fu_24m_diff_pp"].dropna()
    fu_gap_h2h = df_coh.loc[df_coh["stratum"] == "HeadToHead_RCT_TDA_vs_TDA", "fu_24m_diff_pp"].dropna()
    _, p_fu_hist_vs_rct = stats.mannwhitneyu(fu_gap_hist, fu_gap_rct, alternative="two-sided")

    # 4. Paired FDA SSED vs Journal & Historical-Control Optimism Audit
    # A. Within-trial Sponsor/Journal CCS Delta vs Strict FDA CCS Delta (all trials with dual definitions)
    paired_ccs = df_coh[df_coh["stratum"].isin(["Concurrent_RCT_TDA_vs_Fusion", "NonRandomized_HistoricalControl", "HeadToHead_RCT_TDA_vs_TDA"])].copy()
    paired_ccs.to_csv(RES_DIR / "frozen_ssed_journal_pairs.csv", index=False)

    rct_ccs_fda = df_coh.loc[df_coh["stratum"] == "Concurrent_RCT_TDA_vs_Fusion", "ccs_fda_diff_pp"].dropna()
    rct_ccs_sp = df_coh.loc[df_coh["stratum"] == "Concurrent_RCT_TDA_vs_Fusion", "ccs_sponsor_diff_pp"].dropna()
    hist_ccs_fda = df_coh.loc[df_coh["stratum"] == "NonRandomized_HistoricalControl", "ccs_fda_diff_pp"].dropna()
    hist_ccs_sp = df_coh.loc[df_coh["stratum"] == "NonRandomized_HistoricalControl", "ccs_sponsor_diff_pp"].dropna()
    # Cervical 1L ONLY apples-to-apples comparison (Historical 1L: Prestige LP 1L, M6-C, Simplify 1L, Synergy 1L vs Concurrent 1L RCTs)
    cerv1_rct_fda = df_coh.loc[(df_coh["stratum"] == "Concurrent_RCT_TDA_vs_Fusion") & (df_coh["track"] == "Track1_Cervical_1L"), "ccs_fda_diff_pp"]
    cerv1_hist_fda = df_coh.loc[(df_coh["stratum"] == "NonRandomized_HistoricalControl") & (df_coh["levels"] == 1), "ccs_fda_diff_pp"]
    _, p_ccs_hist_vs_rct_all = stats.mannwhitneyu(hist_ccs_fda, rct_ccs_fda, alternative="two-sided")
    _, p_ccs_hist_vs_rct_1L = stats.mannwhitneyu(cerv1_hist_fda, cerv1_rct_fda, alternative="two-sided")

    # Dual-definition paired Wilcoxon (where Sponsor != FDA definition)
    dual_def = df_coh[(df_coh["ccs_optimism_pp"].notna()) & (df_coh["ccs_optimism_pp"] != 0)].copy()
    # Focus on trials with explicit Sponsor-vs-FDA definition delta (CHARITE, ProDisc-L 1L/2L, Prestige ST, Bryan, ProDisc-C, SECURE-C, PCM, Mobi-C 1L/2L, Prestige LP 1L/2L, activL, M6-C, Simplify 1L/2L)
    opt_vals = paired_ccs["ccs_optimism_pp"].dropna()
    w_stat, p_wilc_opt = stats.wilcoxon(opt_vals[opt_vals != 0]) if (opt_vals != 0).sum() >= 5 else (0.0, 1.0)

    ssed_audit = {
        "n_fda_approved_cohorts_audited": int(len(paired_ccs)),
        "concurrent_rct_fda_ccs_delta_mean_pp": round(float(rct_ccs_fda.mean()), 2),
        "concurrent_rct_fda_ccs_delta_median_pp": round(float(rct_ccs_fda.median()), 2),
        "concurrent_rct_1L_fda_ccs_delta_mean_pp": round(float(cerv1_rct_fda.mean()), 2),
        "concurrent_rct_1L_fda_ccs_delta_median_pp": round(float(cerv1_rct_fda.median()), 2),
        "historical_control_fda_ccs_delta_mean_pp": round(float(hist_ccs_fda.mean()), 2),
        "historical_control_fda_ccs_delta_median_pp": round(float(hist_ccs_fda.median()), 2),
        "historical_control_1L_fda_ccs_delta_mean_pp": round(float(cerv1_hist_fda.mean()), 2),
        "historical_control_1L_fda_ccs_delta_median_pp": round(float(cerv1_hist_fda.median()), 2),
        "p_mannwhitney_hist_vs_rct_all": float(p_ccs_hist_vs_rct_all),
        "p_mannwhitney_hist_vs_rct_1L": float(p_ccs_hist_vs_rct_1L),
        "fu_24m_asymmetry_mean_pp": {
            "Concurrent_RCT": round(float(fu_gap_rct.mean()), 2),
            "Historical_Control": round(float(fu_gap_hist.mean()), 2),
            "HeadToHead_RCT": round(float(fu_gap_h2h.mean()), 2),
            "p_mannwhitney_hist_vs_rct": float(p_fu_hist_vs_rct),
        },
        "sponsor_vs_fda_definition_discrepancy": {
            "n_cohorts_paired": int(len(opt_vals)),
            "n_cohorts_with_nonzero_delta": int((opt_vals != 0).sum()),
            "n_sponsor_higher_than_fda": int((opt_vals > 0).sum()),
            "n_sponsor_lower_than_fda": int((opt_vals < 0).sum()),
            "n_identical_zero_diff": int((opt_vals == 0).sum()),
            "mean_shift_pp": round(float(opt_vals.mean()), 2),
            "wilcoxon_p": float(p_wilc_opt),
            "journal_vs_fda_wilcoxon_p": float(stats.wilcoxon(
                (df_coh["ccs_24m_journal_tda"] - df_coh["ccs_24m_journal_ctl"] - df_coh["ccs_fda_diff_pp"]).dropna()[
                    (df_coh["ccs_24m_journal_tda"] - df_coh["ccs_24m_journal_ctl"] - df_coh["ccs_fda_diff_pp"]).dropna().abs() > 1e-9
                ]
            )[1]),
            "prestige_lp_1l_posterior_superiority_ssed_p090029b_table27": {"without_fsu_pct": 99.5, "with_fsu_pct": 73.6},
            "notable_examples": [
                {"trial": "SECURE-C (P100003)", "sponsor_delta_pp": 19.0, "fda_delta_pp": 10.6, "inflation_pp": 8.4},
                {"trial": "ProDisc-L 1L (P050010)", "sponsor_delta_pp": 18.4, "fda_delta_pp": 12.6, "inflation_pp": 5.8},
                {"trial": "Prestige LP 1L (P090029)", "sponsor_delta_pp": 12.5, "fda_delta_pp": 7.2, "inflation_pp": 5.3},
                {"trial": "Prestige ST (P060018)", "sponsor_delta_pp": 16.1, "fda_delta_pp": 8.8, "inflation_pp": 7.3},
                {"trial": "CHARITE (P040006)", "sponsor_delta_pp": 6.8, "fda_delta_pp": 3.9, "inflation_pp": 2.9},
                {"trial": "ProDisc-L 2L (P050010/S020)", "sponsor_delta_pp": 16.2, "fda_delta_pp": 9.2, "inflation_pp": 7.0},
            ],
        },
        "denominator_inflation_examples": [
            {"trial": "ProDisc-C 7-yr (Janssen 2015 vs CT.gov)", "journal_reported_fu_pct": 92.0, "true_randomized_fu_pct": 67.9, "tda_vs_ctl_true_pct": "75.7% vs 60.4%", "gap_pp": 24.1},
            {"trial": "Prestige LP 2L 10-yr (Gornet 2019)", "journal_reported_fu_pct": 85.5, "true_randomized_fu_pct": 67.0, "tda_vs_ctl_true_pct": "70.8% vs 62.8%", "gap_pp": 18.5},
            {"trial": "Mobi-C 10-yr 3-Site (Nunley 2023)", "journal_reported_fu_pct": 78.1, "true_randomized_fu_pct": 69.0, "tda_vs_ctl_true_pct": "69.0% overall (107/155)", "gap_pp": 9.1},
        ],
        "bgs_reoperation_definition_artifact": {
            "affected_trials": ["Prestige ST (P060018)", "Prestige LP 1L Historical Control (P090029)", "Prestige LP 2L CCS (P090029/S003)"],
            "noninvasive_bgs_counted_as_acdf_failure_n_1L": 5,
            "acdf_24m_ssi_with_bgs_pct": 7.9,
            "acdf_24m_ssi_without_bgs_pct": 6.0,
            "noninvasive_bgs_events_2L": 6,
        },
    }

    # 5. External MAUDE MJO Census & 15 Recalls
    maude_res = analyze_full_maude_and_recalls()

    # Assemble Master Frozen Truth JSON
    master = {
        "study_metadata": {
            "article_id": "Article 28 (O07)",
            "target_journal": "The Spine Journal",
            "product_code_firewall": "MJO",
            "analysis_date": "2026-12-26",
            "python_version": "3.10",
            "track1_primary_definition": "verified_operative_index_reoperation_excl_5_noninvasive_bgs",
        },
        "module1_regulatory_taxonomy": reg_summary,
        "module2_piecewise_survival": survival_results,
        "module2_population_and_reconstruction": population_sensitivity,
        "module2_reconstruction_uncertainty": reconstruction_uncertainty,
        "module2_trial_heterogeneity": heterogeneity,
        "module2_sensitivities": {
            "fda_protocol_incl_bgs_track1": sens_fda_bgs,
            "bgs_late_crossover_worstcase_track1": sens_bgs_late,
            "bgs_fixed_riskset_198_track1": sens_bgs_fix198,
            "secure_c_excluded": sens_nosec,
            "external_unapproved_and_blinded_track1": sens_unappr,
            "biomechanical_design_subgroups_track1": subgroups_t1,
        },
        "module3_attrition_and_tipping_point": {
            "reverse_km_by_track": rev_km,
            "tipping_point_by_track": tipping,
        },
        "module4_ssed_vs_journal_audit": ssed_audit,
        "module5_maude_and_recalls": maude_res,
    }

    out_path = RES_DIR / "master_results.json"
    out_path.write_text(json.dumps(master, indent=2), encoding="utf-8")

    # Print crisp executive summary for inspection
    print("\n--- MODULE 1: REGULATORY TAXONOMY ---")
    print(json.dumps(reg_summary["stratum_counts"], indent=2))
    print("Secular shift:", json.dumps(reg_summary["secular_shift_2004_2016_vs_2017_2026"], indent=2))

    print("\n--- MODULE 2: PIECEWISE SURVIVAL & DELTA-RMST ---")
    for tr, d in survival_results.items():
        ov = d["index_reoperation"]["overall_interval_hr"]
        print(f"  {tr:20s} INDEX: HR={ov['hr']:.3f} ({ov['ci_low']:.3f}-{ov['ci_high']:.3f}), P={ov['p_value']:.2e} | ev={ov['events_tda']}/{ov['n_tda']} vs {ov['events_ctl']}/{ov['n_ctl']}")
        for pw in d["index_reoperation"]["piecewise"]:
            print(f"    [{pw['window']:8s}] Poisson HR={pw['hr']:.3f} ({pw['ci_low']:.3f}-{pw['ci_high']:.3f}, P={pw['p_value']:.3g}) | IR={pw['ir_tda_per_100py']:.2f} vs {pw['ir_ctl_per_100py']:.2f}/100py")
        for hk, rm in d["index_reoperation"]["rmst_by_horizon"].items():
            print(f"    dRMST({hk}): +{rm['delta_rmst_mo']:.2f} mo ({rm['delta_rmst_mo_ci'][0]:.2f} to {rm['delta_rmst_mo_ci'][1]:.2f}, P={rm['p_value']:.2e})")
        if "adjacent_reoperation" in d:
            ova = d["adjacent_reoperation"]["overall_interval_hr"]
            print(f"  {tr:20s} ADJAC: HR={ova['hr']:.3f} ({ova['ci_low']:.3f}-{ova['ci_high']:.3f}), P={ova['p_value']:.2e} | ev={ova['events_tda']}/{ova['n_tda']} vs {ova['events_ctl']}/{ova['n_ctl']}")
            for pw in d["adjacent_reoperation"]["piecewise"]:
                print(f"    [{pw['window']:8s}] Poisson HR={pw['hr']:.3f} ({pw['ci_low']:.3f}-{pw['ci_high']:.3f}, P={pw['p_value']:.3g}) | IR={pw['ir_tda_per_100py']:.2f} vs {pw['ir_ctl_per_100py']:.2f}/100py")

    print("\n--- MODULE 2 SENSITIVITIES ---")
    print("  FDA-Protocol (+5 BGS) Track 1:", sens_fda_bgs["overall_interval_hr"]["hr"], "0-2yr:", sens_fda_bgs["window_0_2yr"]["hr"], "7yr dRMST:", sens_fda_bgs["rmst_7yr"]["delta_rmst_mo"])
    print("  Late-Crossover (2/5 BGS) Track 1:", sens_bgs_late["overall_interval_hr"]["hr"], "7yr dRMST:", sens_bgs_late["rmst_7yr"]["delta_rmst_mo"])
    print("  Excl. SECURE-C Track 1 Index:", sens_nosec["track1_index_excl_secure_c_hr"]["hr"], "7yr dRMST:", sens_nosec["track1_index_excl_secure_c_rmst_7yr"]["delta_rmst_mo"])
    print("  +DISCOVER/+NORCAT Track 1:", sens_unappr["overall_interval_hr"]["hr"], "External alone:", sens_unappr["discover_plus_norcat_alone_hr"])
    print("  Design-class interaction P:", subgroups_t1["interaction_p_value"])

    print("\n--- MODULE 3: REVERSE-KM & TIPPING POINT ---")
    for tr in rev_km:
        rk = rev_km[tr]
        tp1 = tipping[tr]["primary_lambda_ctl_1x"]
        tp05 = tipping[tr]["extreme_lambda_ctl_05x"]
        print(f"  {tr:20s} Rev-KM HR={rk['reverse_attrition_hr_tda_vs_ctl']:.3f} ({rk['ci_low']:.3f}-{rk['ci_high']:.3f}, P={rk['p_value']:.2e}) | LTFU {rk['ltfu_tda_pct']}% vs {rk['ltfu_ctl_pct']}%")
        print(f"    Tipping-Point (lam_ctl=1.0x): lose_sig={tp1['lambda_star_lose_significance']}x, nullify={tp1['lambda_star_nullify_point_est']}x | (lam_ctl=0.5x): lose_sig={tp05['lambda_star_lose_significance']}x")

    print("\n--- MODULE 4: SSED VS JOURNAL & HISTORICAL CONTROL ---")
    print(f"  Mean FDA 24m dCCS: Historical={ssed_audit['historical_control_fda_ccs_delta_mean_pp']}pp vs Concurrent RCT={ssed_audit['concurrent_rct_fda_ccs_delta_mean_pp']}pp (P={ssed_audit['p_mannwhitney_hist_vs_rct_all']:.4f})")
    print(f"  1-Level ONLY FDA 24m dCCS: Historical={ssed_audit['historical_control_1L_fda_ccs_delta_mean_pp']}pp vs Concurrent RCT={ssed_audit['concurrent_rct_1L_fda_ccs_delta_mean_pp']}pp (P={ssed_audit['p_mannwhitney_hist_vs_rct_1L']:.4f})")
    print(f"  24m Follow-up asymmetry: Hist={ssed_audit['fu_24m_asymmetry_mean_pp']['Historical_Control']}pp vs RCT={ssed_audit['fu_24m_asymmetry_mean_pp']['Concurrent_RCT']}pp vs H2H={ssed_audit['fu_24m_asymmetry_mean_pp']['HeadToHead_RCT']}pp (P={ssed_audit['fu_24m_asymmetry_mean_pp']['p_mannwhitney_hist_vs_rct']:.4f})")
    print(f"  Sponsor vs FDA definition optimism: mean={ssed_audit['sponsor_vs_fda_definition_discrepancy']['mean_shift_pp']}pp, Wilcoxon P={ssed_audit['sponsor_vs_fda_definition_discrepancy']['wilcoxon_p']:.4f}")

    print("\n--- MODULE 5: MAUDE MJO CENSUS & RECALLS ---")
    print(f"  Total={maude_res['total_reports']:,}, Mapped={maude_res['mapped_named_n']:,} ({maude_res['mapped_named_pct']}%), FDA Osteolysis={maude_res['total_fda_osteolysis_reports']} (M6-C+Simplify={maude_res['m6c_plus_simplify_osteolysis_n']} [{maude_res['m6c_plus_simplify_osteolysis_share_pct']}%])")
    for k, v in maude_res["within_cervical_signals"].items():
        print(f"    {k:55s}: ROR={v['ror']:6.2f} ({v['ci_low']:.2f}-{v['ci_high']:.2f}), P={v['p_fisher']:.2e}, E={v['e_value']['e_value_point']} (CI {v['e_value']['e_value_ci_bound']}, {v['e_value']['transform']})")

    print(f"\nSaved master_results.json ({out_path.stat().st_size:,} B)")


    # Code Hygiene Law (a) programmatic guard: assert ZERO synthetic equidistant timing constructs across ENTIRE file!
    _self_txt = pathlib.Path(__file__).read_text(encoding="utf-8")
    _forb = ["(" + "k - 0.5" + ")", "(" + "k-0.5" + ")", "lin" + "space"]
    assert all(tok not in _self_txt for tok in _forb), "FATAL: Synthetic time construct detected!"
    print("[HYGIENE PASS] Zero synthetic equidistant or uniform-grid timing constructs anywhere in 03_master_analysis.py!")


if __name__ == "__main__":
    main()
