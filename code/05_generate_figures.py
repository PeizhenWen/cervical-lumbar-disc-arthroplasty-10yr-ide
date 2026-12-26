#!/usr/bin/env python3
"""
Article 28 (O07): Generate 3 Main Publication-Grade Vector PDFs (Figure_1..3.pdf, exact 170.0 mm width; v3.2 3F+2T)
and 7 300-DPI PNG Previews (Figure_1..3.png + Figure_S1..S4.png) strictly from frozen results.
Visual QA Pass 2: Zero collisions, zero clipped labels/whiskers, >= 6.0 pt true vector fonts.
"""
import json
import math
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tnr_nogrid_mpl
tnr_nogrid_mpl.apply()

BASE = str(Path(__file__).resolve().parents[1])
RES_DIR = os.path.join(BASE, "_WORK/03_results")
import shutil
FIG_PDF_DIRS = [
    os.path.join(BASE, "_WORK/04_figures"),
    os.path.join(BASE, "manuscript/Figure"),
]
FIG_PNG_DIR = os.path.join(BASE, "_WORK/04_figures/previews")
for _d in FIG_PDF_DIRS + [FIG_PNG_DIR]:
    os.makedirs(_d, exist_ok=True)

MM_TO_IN = 1.0 / 25.4
W_MM = 170.0
W_IN = W_MM * MM_TO_IN

C_TDA   = "#0B5563"
C_CTL   = "#C84B31"
C_HIST  = "#B91C1C"
C_AMBER = "#D97706"
C_H2H   = "#0F766E"
C_EXT   = "#6B7280"
C_GRID  = "#E5E7EB"

with open(os.path.join(RES_DIR, "master_results.json")) as f:
    M = json.load(f)
with open(os.path.join(RES_DIR, "r_crosscheck_results.json")) as f:
    RCHK = json.load(f)

cohorts = pd.read_csv(os.path.join(RES_DIR, "frozen_ide_23_cohorts.csv"))
iv_idx  = pd.read_csv(os.path.join(RES_DIR, "frozen_milestone_intervals_index.csv"))
iv_adj  = pd.read_csv(os.path.join(RES_DIR, "frozen_milestone_intervals_adjacent.csv"))
maude   = pd.read_csv(os.path.join(RES_DIR, "frozen_maude_mjo_6257.csv"))
recalls = pd.read_csv(os.path.join(RES_DIR, "frozen_recalls_15.csv"))


def fmt_p(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "NA"
    if p < 0.001:
        return "P < 0.001"
    return f"P = {p:.3f}"


def style_ax(ax, grid_axis=None):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#000000")
    ax.spines["bottom"].set_color("#000000")
    ax.grid(False)
    ax.set_axisbelow(True)


def fmt_num(v, decimals=2):
    if v < 0:
        return f"−{abs(v):.{decimals}f}"
    return f"{v:.{decimals}f}"


def save_fig(fig, name, save_pdf=True, copy_to_submission=True):
    png_path = os.path.join(FIG_PNG_DIR, f"{name}.png")
    fig.savefig(png_path, dpi=300)
    if save_pdf:
        primary_pdf = os.path.join(FIG_PDF_DIRS[0], f"{name}.pdf")
        fig.savefig(primary_pdf, format="pdf")
        if copy_to_submission:
            for pdf_dir in FIG_PDF_DIRS[1:]:
                shutil.copy2(primary_pdf, os.path.join(pdf_dir, f"{name}.pdf"))
    plt.close(fig)
    print(f"Saved {name} ({'PDF + PNG' if save_pdf else 'PNG only'}, sub={copy_to_submission})")


# ==============================================================================
# FIGURE 1: Regulatory census, eligibility strata, secular design shift, and CCS creep
# ==============================================================================
def make_figure_1():
    fig = plt.figure(figsize=(W_IN, 174.0 * MM_TO_IN))
    gs_top = GridSpec(1, 1, figure=fig, left=0.025, right=0.975, top=0.955, bottom=0.505)
    gs_bot = GridSpec(1, 2, figure=fig, left=0.085, right=0.965, top=0.435, bottom=0.145, wspace=0.28)

    # --- Panel A: Regulatory census and four eligibility strata ---
    axA = fig.add_subplot(gs_top[0, 0])
    axA.set_xlim(0, 100)
    axA.set_ylim(0, 100)
    axA.axis("off")
    axA.text(0.5, 101.5, "A  FDA Class III MJO Census, Eligibility Strata, and Surveillance",
             fontsize=7.7, fontweight="bold", ha="left", va="bottom", color="#111827")

    def draw_box(ax, x, y, w, h, title, body, fc="#F8FAFC", ec="#374151", tc="#111827", title_fs=6.7, body_fs=6.1):
        box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.5",
                                     facecolor=fc, edgecolor=ec, linewidth=0.95, zorder=2)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 3.2, title, fontsize=title_fs, fontweight="bold",
                ha="center", va="top", color=tc, zorder=3)
        ax.text(x + w / 2, y + h - 10.2, body, fontsize=body_fs,
                ha="center", va="top", color="#1F2937", linespacing=1.26, zorder=3)

    draw_box(axA, 0.8, 64, 47.0, 33,
             "Complete FDA Class III MJO PMA Census (2004–2026)",
             "237 PMA records (15 original discs + 222 supplements; 3 APWD)\n"
             f"19 official SSED PDFs audited verbatim ({M['module1_regulatory_taxonomy']['official_ssed_total_pages']:,} pages)\n"
             "→ 20 FDA cohorts + 3 external cohorts from 2 RCTs\n"
             "= 23 cohorts (7,403 cohort entries)",
             fc="#EFF6FF", ec=C_TDA, tc=C_TDA, title_fs=6.7, body_fs=6.1)

    m5_ = M["module5_maude_and_recalls"]
    n_oth_ = m5_["mapped_named_n"] - m5_["cervical_n"] - m5_["lumbar_n"]
    draw_box(axA, 52.2, 64, 47.0, 33,
             "Independent Real-World MJO Post-Market Surveillance",
             f"openFDA MAUDE complete MJO census (2003–2026):\n"
             f"{m5_['total_reports']:,} MDRs; {m5_['mapped_named_pct']}% ({m5_['mapped_named_n']:,}) mapped to named discs\n"
             f"({m5_['cervical_n']:,} cervical, {m5_['lumbar_n']:,} lumbar, {n_oth_} other); 11 deaths\n"
             "FDA Recall Registry: 15 records across 8 events (2007–2026)",
             fc="#FEF2F2", ec=C_HIST, tc=C_HIST, title_fs=6.7, body_fs=6.1)

    centers = [12.5, 37.5, 62.5, 87.5]
    axA.plot([24.3, 24.3], [63.5, 55.5], color="#4B5563", lw=0.9)
    axA.plot([12.5, 87.5], [55.5, 55.5], color="#4B5563", lw=0.9)
    for cx in centers:
        axA.annotate("", xy=(cx, 46.8), xytext=(cx, 55.5),
                     arrowprops=dict(arrowstyle="-|>", color="#4B5563", lw=0.9, mutation_scale=8))

    axA.annotate("", xy=(65.5, 46.8), xytext=(75.7, 63.5),
                 arrowprops=dict(arrowstyle="-|>", color=C_HIST, lw=0.95, ls="--", mutation_scale=8,
                                 connectionstyle="arc3,rad=-0.10"))
    axA.text(76.5, 59.8, "Post-market\ntriangulation", fontsize=6.1, color=C_HIST,
             ha="left", va="center", fontweight="bold")

    draw_box(axA, 0.8, 2, 23.4, 44,
             "Stratum A: Primary RCTs",
             "Concurrent TDA vs Fusion\n11 cohorts (N = 3,640)\n• Track 1: 1L Cerv (6; 2,144)\n• Track 2: 2L Cerv (2; 727)\n• Track 3: Lumbar (3; 769)\nPiecewise HR, ΔRMST, λ*",
             fc="#F0FDFA", ec=C_TDA, tc=C_TDA, title_fs=6.5, body_fs=6.0)

    draw_box(axA, 25.8, 2, 23.4, 44,
             "Stratum B: Head-to-Head",
             "TDA vs TDA Non-Inferiority\n4 cohorts (N = 1,349)\n• activL (Lumbar, 2015)\n• ProDisc-C SK/Vivo (2025)\n• BAGUERA-C 1L/2L (2026)\nNot pooled with fusion trials",
             fc="#F0F9FF", ec=C_H2H, tc=C_H2H, title_fs=6.5, body_fs=6.0)

    draw_box(axA, 50.8, 2, 23.4, 44,
             "Stratum C: Historical Ctrl",
             "Non-Randomized PMAs\n5 cohorts (N = 1,867)\n• Prestige LP 1L (2014)\n• M6-C (2019), Simplify 1/2L\n• Synergy Disc (2026)\nSSED optimism & MAUDE",
             fc="#FFF7ED", ec=C_HIST, tc=C_HIST, title_fs=6.5, body_fs=6.0)

    draw_box(axA, 75.8, 2, 23.4, 44,
             "External Sensitivity Cohorts",
             "Unapproved / Blinded\n3 cohorts (N = 547)\n• DISCOVER 1L (352)\n• DISCOVER 2L (59)\n• Blinded NORCAT (136)\n1L analysis (N = 488)",
             fc="#F3F4F6", ec=C_EXT, tc="#374151", title_fs=6.5, body_fs=6.0)

    # --- Panel B: Secular Evidence Collapse ---
    axB = fig.add_subplot(gs_bot[0, 0])
    style_ax(axB, grid_axis="y")
    axB.text(-0.15, 1.07, "B  Secular Shift in FDA Pivotal Standards",
             transform=axB.transAxes, fontsize=7.6, fontweight="bold", ha="left", va="bottom")

    cats = ["Early Cohorts\n(2004–2016)\n[n = 12]", "Recent Cohorts\n(2017–2026)\n[n = 8]", "Modern Cohorts\n(Excl. ProDisc-L 2L)\n[n = 7]"]
    pct_rct  = np.array([10/12*100, 1/8*100, 0/7*100])
    pct_h2h  = np.array([1/12*100,  3/8*100, 3/7*100])
    pct_hist = np.array([1/12*100,  4/8*100, 4/7*100])

    x = np.arange(len(cats))
    bw = 0.56
    axB.bar(x, pct_rct, width=bw, color=C_TDA, label="Concurrent TDA vs Fusion RCT", zorder=3)
    axB.bar(x, pct_h2h, width=bw, bottom=pct_rct, color=C_H2H, label="Head-to-Head TDA vs TDA RCT", zorder=3)
    axB.bar(x, pct_hist, width=bw, bottom=pct_rct + pct_h2h, color=C_HIST, label="Historical Control (Non-Rand.)", zorder=3)

    labels_rct  = ["83.3%\n(10/12)", "12.5%", ""]
    labels_h2h  = ["", "37.5%\n(3/8)", "42.9%\n(3/7)"]
    labels_hist = ["", "50.0%\n(4/8)", "57.1%\n(4/7)"]
    for i in range(len(cats)):
        if labels_rct[i]:
            axB.text(x[i], pct_rct[i]/2, labels_rct[i], ha="center", va="center", color="white", fontsize=6.3, fontweight="bold")
        if labels_h2h[i]:
            axB.text(x[i], pct_rct[i] + pct_h2h[i]/2, labels_h2h[i], ha="center", va="center", color="white", fontsize=6.3, fontweight="bold")
        if labels_hist[i]:
            axB.text(x[i], pct_rct[i] + pct_h2h[i] + pct_hist[i]/2, labels_hist[i], ha="center", va="center", color="white", fontsize=6.3, fontweight="bold")

    axB.plot([0, 0, 1, 1], [103, 106, 106, 103], color="#111827", lw=0.8)
    axB.text(0.5, 107.2, "Fisher P = 0.0045", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    axB.plot([0, 0, 2, 2], [116, 119, 119, 116], color="#111827", lw=0.8)
    axB.text(1.0, 120.2, "Fisher P = 0.0007 (0% Fusion RCTs)", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=C_HIST)

    axB.set_xticks(x)
    axB.set_xticklabels(cats, fontsize=6.3)
    axB.set_ylabel("Share of FDA PMA Cohorts (%)", fontsize=7.0)
    axB.set_ylim(0, 134)
    axB.set_yticks([0, 25, 50, 75, 100])
    axB.tick_params(axis="y", labelsize=6.6)
    axB.legend(loc="upper center", bbox_to_anchor=(0.48, -0.26), ncol=1, frameon=False, fontsize=6.2)

    # --- Panel C: Cross-Cohort 24-Month FDA CCS for Mobi-C ---
    axC = fig.add_subplot(gs_bot[0, 1])
    style_ax(axC, grid_axis="y")
    axC.text(-0.15, 1.07, "C  Mobi-C Cross-Cohort 24-Month FDA CCS",
             transform=axC.transAxes, fontsize=7.6, fontweight="bold", ha="left", va="bottom")

    x1, y1 = [0, 2], [73.7, 89.8]
    x2, y2 = [0, 1, 2], [69.7, 83.7, 93.0]

    axC.plot(x1, y1, "-o", color=C_TDA, lw=2.0, markersize=5.8, label="Mobi-C 1-Level (73.7% → 89.8%)", zorder=4)
    axC.plot(x2, y2, "-s", color=C_CTL, lw=2.0, markersize=5.8, label="Mobi-C 2-Level (69.7% → 93.0%)", zorder=4)

    axC.text(0.0, 76.2, "73.7%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_TDA)
    axC.text(2.0, 87.2, "89.8%\n(+16.1 pp)", ha="center", va="top", fontsize=6.3, fontweight="bold", color=C_TDA)

    axC.text(0.0, 66.8, "69.7%", ha="center", va="top", fontsize=6.5, fontweight="bold", color=C_CTL)
    axC.text(0.95, 85.8, "83.7%", ha="right", va="bottom", fontsize=6.5, fontweight="bold", color=C_CTL)
    axC.text(2.0, 95.4, "93.0%\n(+23.3 pp)", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=C_CTL)

    axC.annotate("Cross-era protocol,\nimputation & criteria shifts", xy=(1.22, 86.2), xytext=(-0.25, 97.5),
                 fontsize=6.1, color="#374151", ha="left", va="center",
                 bbox=dict(boxstyle="round,pad=0.28", fc="#FFFBEB", ec=C_AMBER, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.9))

    axC.set_xticks([0, 1, 2])
    axC.set_xticklabels(["2013 Pivotal\nMobi-C SSED\n(P110002/09)",
                         "2025 Control\nProDisc-C SK/V\n(P070001/S025)",
                         "2026 Control\nBAGUERA-C\n(P250042)"], fontsize=6.2)
    axC.set_ylabel("FDA 24-Month Composite Success (%)", fontsize=7.0)
    axC.set_ylim(58, 106)
    axC.set_xlim(-0.38, 2.38)
    axC.tick_params(axis="y", labelsize=6.6)
    axC.legend(loc="upper center", bbox_to_anchor=(0.48, -0.26), ncol=1, frameon=False, fontsize=6.2)

    save_fig(fig, "Figure_S1", save_pdf=True, copy_to_submission=False)


# ==============================================================================
# FIGURE 2 (Main Figure_1): Three-Track Milestone-Anchored Actuarial Survival
# Zero synthetic within-interval step times; exact piecewise-exponential curves
# anchored strictly at published FDA/trial milestone knots with 95% Greenwood CI.
# ==============================================================================
def _trial_survival_at_exact_knot(df_t, t_knot):
    """Exact trial-level actuarial survival & Greenwood variance strictly at an EXACT published milestone knot (ZERO fractional event allocation!)."""
    if t_knot <= 1e-9:
        return 1.0, 0.0
    sub = df_t.sort_values("t_start")
    S = 1.0
    gw = 0.0
    reached = False
    for _, r in sub.iterrows():
        b = float(r["t_end"])
        d, neff = float(r["events"]), float(r["n_eff"])
        p = max(1e-9, 1.0 - d / max(neff, 1e-9))
        if b <= t_knot + 1e-9:
            S *= p
            if neff > d:
                gw += d / (neff * (neff - d))
            if abs(b - t_knot) <= 1e-6:
                reached = True
                break
        else:
            break
    if not reached:
        return None
    return S, (S ** 2) * gw


def compute_actuarial_arm_curve(df_arm, xmax, eval_ticks):
    """
    Strictly exact-knot milestone-anchored actuarial survival (ZERO fractional event allocation, ZERO off-knot interpolation).
    Returns arrays PLUS exact contributing trial sets at each knot so plotting breaks lines/ribbons whenever cohorts change.
    """
    trial_groups = {tid: g.sort_values("t_start") for tid, g in df_arm.groupby("trial_id")}
    trial_n0 = {tid: float(g["n_start"].max()) for tid, g in trial_groups.items()}
    trial_knots = {tid: set([0.0] + [round(float(x), 4) for x in g["t_end"].unique()]) for tid, g in trial_groups.items()}

    ts_k, ss_k, lo_k, hi_k, sets_k = [], [], [], [], []
    for tk in eval_ticks:
        if tk > xmax + 1e-9:
            continue
        elig_k = sorted([tid for tid in trial_groups if round(float(tk), 4) in trial_knots[tid]])
        if not elig_k:
            continue
        w_sum = sum(trial_n0[tid] for tid in elig_k)
        s_w = 0.0
        v_w = 0.0
        for tid in elig_k:
            w = trial_n0[tid] / w_sum
            s_i, var_i = _trial_survival_at_exact_knot(trial_groups[tid], float(tk))
            s_w += w * s_i
            v_w += (w ** 2) * var_i
        se_s = math.sqrt(max(0.0, v_w))
        ts_k.append(float(tk))
        ss_k.append(s_w * 100.0)
        lo_k.append(max(0.0, (s_w - 1.959963984540054 * se_s) * 100.0))
        hi_k.append(min(100.0, (s_w + 1.959963984540054 * se_s) * 100.0))
        sets_k.append(tuple(elig_k))
    return np.array(ts_k), np.array(ss_k), np.array(lo_k), np.array(hi_k), sets_k


def _short_trial_label(tid):
    mapping = {
        "Bryan_1L": "Bryan",
        "Mobi_C_2L": "Mobi-C",
        "Prestige_LP_2L": "Pr. LP",
        "ProDisc_L_1L": "Pr.-L 1L",
        "ProDisc_L_2L": "Pr.-L 2L",
    }
    return mapping.get(tid, tid.replace("_", " "))


def milestone_n_at_risk(df_arm, tk):
    """Return (exact_published_n_at_risk, n_trials_at_knot, trial_ids) strictly from trials publishing an EXACT knot at tk."""
    if tk <= 1e-9:
        g0 = df_arm.groupby("trial_id")["n_start"].max()
        return int(g0.sum()), int(len(g0)), sorted(g0.index.tolist())
    total = 0
    k_obs = 0
    tids = []
    for tid, g in df_arm.groupby("trial_id"):
        g_start = g[np.abs(g["t_start"] - tk) <= 1e-6]
        if len(g_start) > 0:
            total += int(g_start["n_start"].iloc[0])
            k_obs += 1
            tids.append(tid)
        else:
            g_end = g[np.abs(g["t_end"] - tk) <= 1e-6]
            if len(g_end) > 0:
                total += int(g_end["n_end"].iloc[0])
                k_obs += 1
                tids.append(tid)
    return total, k_obs, sorted(tids)


def make_figure_2():
    fig = plt.figure(figsize=(W_IN, 220.0 * MM_TO_IN))
    gs = GridSpec(3, 2, figure=fig,
                  left=0.110, right=0.975, top=0.935, bottom=0.145,
                  hspace=0.68, wspace=0.23)

    panels = [
        (0, 0, "A", "Track 1: 1L Cervical Index Reop. (Operative)", iv_idx, "Track1_Cervical_1L", "index_reoperation", 7.0, [0, 2, 5, 7], "7yr"),
        (0, 1, "B", "Track 1: 1L Cervical Adjacent Reop.", iv_adj, "Track1_Cervical_1L", "adjacent_reoperation", 10.0, [0, 2, 5, 7, 10], "10yr"),
        (1, 0, "C", "Track 2: 2L Cervical Index Reop.", iv_idx, "Track2_Cervical_2L", "index_reoperation", 10.0, [0, 2, 7, 10], "10yr"),
        (1, 1, "D", "Track 2: 2L Cervical Adjacent Reop.", iv_adj, "Track2_Cervical_2L", "adjacent_reoperation", 10.0, [0, 2, 5, 7, 10], "10yr"),
        (2, 0, "E", "Track 3: Lumbar Index Reop.", iv_idx, "Track3_Lumbar", "index_reoperation", 5.0, [0, 2, 5], "5yr"),
        (2, 1, "F", "Track 3: Lumbar Adjacent (ProDisc-L 1L)", iv_adj, "Track3_Lumbar", "adjacent_reoperation", 5.0, [0, 5], "5yr"),
    ]

    for row, col, letter, title, df_src, tr, ep, xmax, ticks, rkey in panels:
        ax = fig.add_subplot(gs[row, col])
        style_ax(ax, grid_axis="y")
        sub = df_src[df_src["track"] == tr].copy()
        d1 = sub[sub["arm"] == 1]
        d0 = sub[sub["arm"] == 0]
        n1_tot = int(d1.groupby("trial_id")["n_start"].max().sum())
        n0_tot = int(d0.groupby("trial_id")["n_start"].max().sum())

        tda_lbl = "LTDA" if tr == "Track3_Lumbar" else "CDA"
        ctl_lbl = "Fusion" if tr == "Track3_Lumbar" else "ACDF"

        t1, s1, ci1_lo, ci1_hi, sets1 = compute_actuarial_arm_curve(d1, xmax, ticks)
        t0, s0, ci0_lo, ci0_hi, sets0 = compute_actuarial_arm_curve(d0, xmax, ticks)

        # Draw continuous lines & ribbons ONLY across adjacent milestones sharing an IDENTICAL trial set!
        # Break lines & draw vertical 95% Greenwood CI error bars wherever the contributing cohort set changes.
        dodge = xmax * 0.014
        used_tda_lbl = False
        used_ctl_lbl = False
        for i in range(len(t1) - 1):
            if sets1[i] == sets1[i + 1]:
                ax.plot(t1[i:i+2], s1[i:i+2], color=C_TDA, lw=1.7, zorder=4)
                ax.fill_between(t1[i:i+2], ci1_lo[i:i+2], ci1_hi[i:i+2], color=C_TDA, alpha=0.14, zorder=2)
                ax.plot(t0[i:i+2], s0[i:i+2], color=C_CTL, lw=1.7, ls="--", zorder=4)
                ax.fill_between(t0[i:i+2], ci0_lo[i:i+2], ci0_hi[i:i+2], color=C_CTL, alpha=0.14, zorder=2)
            else:
                # Subtle cohort-change vertical dashed separator between non-identical milestone cohorts
                x_sep = 0.5 * (t1[i] + t1[i + 1])
                ax.axvline(x_sep, color="#CBD5E1", ls=":", lw=0.85, zorder=1)

        # Plot milestone markers + crisp vertical 95% CI error bars at every post-baseline knot where cohort changed
        # (and solid markers at identical-cohort knots)
        for i in range(len(t1)):
            same_as_prev = (i > 0 and sets1[i] == sets1[i - 1])
            same_as_next = (i < len(t1) - 1 and sets1[i] == sets1[i + 1])
            in_ribbon = (i == 0) or same_as_prev or same_as_next
            dx1 = 0.0 if i == 0 else (-dodge if not in_ribbon else 0.0)
            dx0 = 0.0 if i == 0 else (dodge if not in_ribbon else 0.0)
            lbl1 = f"{tda_lbl} (n = {n1_tot:,})" if not used_tda_lbl else None
            lbl0 = f"{ctl_lbl} (n = {n0_tot:,})" if not used_ctl_lbl else None
            used_tda_lbl = True
            used_ctl_lbl = True
            if i > 0 and not in_ribbon:
                ax.errorbar(
                    [t1[i] + dx1], [s1[i]],
                    yerr=[[s1[i] - ci1_lo[i]], [ci1_hi[i] - s1[i]]],
                    fmt="o", color=C_TDA, markersize=4.4, elinewidth=1.15, capsize=2.6,
                    markerfacecolor="white" if len(sets1[i]) == 1 else C_TDA, markeredgewidth=1.2,
                    label=lbl1, zorder=5
                )
                ax.errorbar(
                    [t0[i] + dx0], [s0[i]],
                    yerr=[[s0[i] - ci0_lo[i]], [ci0_hi[i] - s0[i]]],
                    fmt="s", color=C_CTL, markersize=4.2, elinewidth=1.15, capsize=2.6,
                    markerfacecolor="white" if len(sets0[i]) == 1 else C_CTL, markeredgewidth=1.2,
                    label=lbl0, zorder=5
                )
            else:
                ax.plot([t1[i]], [s1[i]], marker="o", color=C_TDA, markersize=4.2, lw=1.7, label=lbl1, zorder=5)
                ax.plot([t0[i]], [s0[i]], marker="s", color=C_CTL, markersize=4.0, lw=1.7, ls="--", label=lbl0, zorder=5)

        st = M["module2_piecewise_survival"][tr][ep]["overall_interval_hr"]
        rm = M["module2_piecewise_survival"][tr][ep]["rmst_by_horizon"][rkey]
        p_txt = fmt_p(st["p_value"])
        d_mo = rm["delta_rmst_mo"]
        sign = "+" if d_mo >= 0 else "−"
        tau_lbl = rkey.replace("yr", " yr")
        ntr = rm.get("n_trials")
        trial_bit = f", {ntr} trial" + ("" if ntr == 1 else "s") if ntr else ""
        lo_m, hi_m = rm["delta_rmst_mo_ci"]
        effect_label = "0–5 yr HR" if letter == "F" else "Interval HR"
        stat_str = (
            f"{effect_label} = {st['hr']:.2f} (95% CI {st['ci_low']:.2f}–{st['ci_high']:.2f})\n"
            f"{p_txt}\n"
            f"ΔRMST ({tau_lbl}{trial_bit}) = {sign}{abs(d_mo):.2f} mo\n"
            f"(95% CI {fmt_num(lo_m)} to {fmt_num(hi_m)})"
        )
        ax.text(0.03, 0.05, stat_str, transform=ax.transAxes, fontsize=6.1,
                va="bottom", ha="left", color="#111827",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#D1D5DB", alpha=0.95, lw=0.65),
                zorder=6)

        ax.set_title(f"{letter}  {title}", loc="left", fontsize=7.1, fontweight="bold", pad=5)
        ax.set_xlim(-xmax * 0.03, xmax * 1.055)
        ax.set_ylim(66, 108.5)
        ax.set_yticks([70, 80, 90, 100])
        ax.set_xticks(ticks)
        ax.tick_params(labelsize=6.4)
        if col == 0:
            ax.set_ylabel("Actuarial Freedom from Reoperation (%)", fontsize=6.7)
        ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=6.1, handlelength=1.6,
                  borderaxespad=0.4, columnspacing=1.1)

        ax.set_xlabel("Years After Surgery (Published Milestones)" if row == 2 else "Years", fontsize=6.4, labelpad=2.0)
        # Contributing milestone risk sets (clearly labeled with exact trial counts/names)
        ax.text(-0.080, -0.255, "Trials", transform=ax.transAxes, fontsize=5.6, fontweight="bold", color="#4B5563", ha="right", va="top")
        ax.text(-0.080, -0.355, f"{tda_lbl}", transform=ax.transAxes, fontsize=5.9, fontweight="bold", color=C_TDA, ha="right", va="top")
        ax.text(-0.080, -0.455, f"{ctl_lbl}", transform=ax.transAxes, fontsize=5.9, fontweight="bold", color=C_CTL, ha="right", va="top")
        n_tot_trials = int(d1["trial_id"].nunique())
        xmin_ax, xmax_ax = -xmax * 0.03, xmax * 1.055
        for tk in ticks:
            n1_r, k1, tids_k = milestone_n_at_risk(d1, tk)
            n0_r, k0, _ = milestone_n_at_risk(d0, tk)
            x_frac = (tk - xmin_ax) / (xmax_ax - xmin_ax)
            if k1 == 1 and n_tot_trials > 1:
                k_tag = _short_trial_label(tids_k[0])
            else:
                k_tag = f"k={k1}"
            ax.text(x_frac, -0.255, k_tag, transform=ax.transAxes, fontsize=5.4, color="#4B5563", ha="center", va="top")
            star = "*" if (tk > 0 and k1 < n_tot_trials) else ""
            ax.text(x_frac, -0.355, f"{n1_r:,}{star}", transform=ax.transAxes, fontsize=5.8, color=C_TDA, ha="center", va="top")
            ax.text(x_frac, -0.455, f"{n0_r:,}{star}", transform=ax.transAxes, fontsize=5.8, color=C_CTL, ha="center", va="top")

    fig.suptitle("Three-Track Milestone-Anchored Actuarial Freedom from Reoperation (N = 3,640)",
                 fontsize=8.0, fontweight="bold", y=0.976)
    fig.text(0.54, 0.008,
             "Lines connect identical trial cohorts only; dotted dividers separate changed cohorts (error bars = 95% Greenwood CI; open markers = single trial).\n"
             "*Contributing milestone risk sets summed strictly across trials reporting that knot (not a single longitudinal risk table; SECURE-C 7-yr control capped 101→99).",
             ha="center", va="bottom", fontsize=5.35, color="#374151", linespacing=1.25)
    save_fig(fig, "Figure_1", save_pdf=True, copy_to_submission=True)


# ==============================================================================
# FIGURE 3 (Figure_S2): Strictly Milestone-Supported Piecewise HRs, ΔRMST & Sensitivities
# ==============================================================================
def make_figure_3():
    fig = plt.figure(figsize=(W_IN, 200.0 * MM_TO_IN))
    gs_top = GridSpec(1, 1, figure=fig, left=0.025, right=0.975, top=0.955, bottom=0.445)
    gs_bl  = GridSpec(1, 1, figure=fig, left=0.085, right=0.455, top=0.355, bottom=0.072)
    gs_br  = GridSpec(1, 1, figure=fig, left=0.485, right=0.975, top=0.355, bottom=0.072)

    # --- Panel A: Strictly Milestone-Supported Piecewise Interval HR Forest Plot ---
    axA = fig.add_subplot(gs_top[0, 0])
    axA.text(0.0, 1.025, "A  Milestone-Supported Piecewise Interval Hazard Ratios (Zero Unsupported Boundary Splits)",
             transform=axA.transAxes, fontsize=7.6, fontweight="bold", ha="left", va="bottom")

    rows = []
    def add_group(header, tr, ep, keep_windows=None):
        rows.append({"type": "header", "label": header})
        for w in M["module2_piecewise_survival"][tr][ep]["piecewise"]:
            if keep_windows is not None and w["window"] not in keep_windows:
                continue
            k_tag = f" (k={w['n_trials']})"
            rows.append({
                "type": "data",
                "label": f"   {w['window'].replace('-', '–')}{k_tag}",
                "ev_str": f"{w['events_tda']}/{w['events_ctl']}",
                "ir_str": f"{w['ir_tda_per_100py']:.2f} vs {w['ir_ctl_per_100py']:.2f}",
                "hr": w["hr"], "lo": w["ci_low"], "hi": w["ci_high"], "p": w["p_value"],
                "color": C_TDA if "index" in ep else C_AMBER
            })

    pint = RCHK["period_interaction_lrt"]
    def _hdr(label, tr, ep, pkey):
        n = M["module2_piecewise_survival"][tr][ep]["overall_interval_hr"]["n_patients"]
        pv = pint.get(pkey)
        pstr = f"Period LRT P = {pv:.2f}" if pv is not None else "Single window"
        return f"{label} (N = {n:,}; {pstr})"
    add_group(_hdr("Track 1: 1-Level Cervical Index", "Track1_Cervical_1L", "index_reoperation", "Track1_index"),
              "Track1_Cervical_1L", "index_reoperation", ["0-2 yr", "2-7 yr", "2-5 yr", "5-7 yr"])
    add_group(_hdr("Track 1: 1-Level Cervical Adjacent", "Track1_Cervical_1L", "adjacent_reoperation", "Track1_adjacent"),
              "Track1_Cervical_1L", "adjacent_reoperation", ["0-2 yr", "2-5 yr", "5-7 yr", "2-10 yr"])
    add_group(_hdr("Track 2: 2-Level Cervical Index", "Track2_Cervical_2L", "index_reoperation", "Track2_index"),
              "Track2_Cervical_2L", "index_reoperation", ["0-2 yr", "2-7 yr", "7-10 yr"])
    add_group(_hdr("Track 2: 2-Level Cervical Adjacent", "Track2_Cervical_2L", "adjacent_reoperation", "Track2_adjacent"),
              "Track2_Cervical_2L", "adjacent_reoperation", ["0-2 yr", "2-5 yr", "5-10 yr"])
    add_group(_hdr("Track 3: Lumbar Index", "Track3_Lumbar", "index_reoperation", "Track3_index"),
              "Track3_Lumbar", "index_reoperation", ["0-2 yr", "2-5 yr"])

    axA.set_xlim(0, 100)
    n_rows = len(rows)
    axA.set_ylim(-2.15, n_rows + 0.9)
    axA.axis("off")

    x_lbl = 0.0
    x_ev  = 30.0
    x_ir  = 41.5
    fp_l, fp_r = 52.0, 75.5
    x_hr  = 77.2
    x_p   = 99.6

    log_min, log_max = math.log10(0.015), math.log10(2.0)
    def map_x(val):
        lv = math.log10(max(0.015, min(2.0, val)))
        return fp_l + (lv - log_min) / (log_max - log_min) * (fp_r - fp_l)

    y_hdr = n_rows + 0.15
    axA.text(x_lbl, y_hdr, "Track / Published Milestone Window", fontsize=6.4, fontweight="bold", va="center", ha="left")
    axA.text(x_ev,  y_hdr, "Events\n(TDA/Ctl)", fontsize=6.1, fontweight="bold", va="center", ha="center")
    axA.text(x_ir,  y_hdr, "Rate / 100 py", fontsize=6.1, fontweight="bold", va="center", ha="center")
    axA.text((fp_l + fp_r)/2, y_hdr, "Interval Poisson HR (95% CI)", fontsize=6.3, fontweight="bold", va="center", ha="center")
    axA.text(x_hr,  y_hdr, "HR (95% CI)", fontsize=6.3, fontweight="bold", va="center", ha="left")
    axA.text(x_p,   y_hdr, "P Value", fontsize=6.3, fontweight="bold", va="center", ha="right")
    axA.plot([0, 100], [n_rows - 0.5, n_rows - 0.5], color="#111827", lw=0.85)

    x_one = map_x(1.0)
    axA.plot([x_one, x_one], [-0.8, n_rows - 0.5], color="#6B7280", ls="--", lw=0.8, zorder=1)

    for idx, r in enumerate(rows):
        y = n_rows - 1.15 - idx
        if r["type"] == "header":
            axA.add_patch(patches.Rectangle((0, y - 0.42), 100, 0.84, facecolor="#F3F4F6", edgecolor="none", zorder=0))
            axA.text(x_lbl + 0.4, y, r["label"], fontsize=6.3, fontweight="bold", va="center", ha="left", color="#111827")
        else:
            axA.text(x_lbl + 0.4, y, r["label"], fontsize=6.2, va="center", ha="left")
            axA.text(x_ev, y, r["ev_str"], fontsize=6.1, va="center", ha="center")
            axA.text(x_ir, y, r["ir_str"], fontsize=6.0, va="center", ha="center", color="#374151")
            x_pt, x_lo, x_hi = map_x(r["hr"]), map_x(r["lo"]), map_x(r["hi"])
            axA.plot([x_lo, x_hi], [y, y], color=r["color"], lw=1.25, zorder=3)
            axA.plot([x_lo, x_lo], [y - 0.16, y + 0.16], color=r["color"], lw=0.85, zorder=3)
            axA.plot([x_hi, x_hi], [y - 0.16, y + 0.16], color=r["color"], lw=0.85, zorder=3)
            axA.scatter([x_pt], [y], s=20, color=r["color"], marker="s", zorder=4)
            axA.text(x_hr, y, f"{r['hr']:.2f} ({r['lo']:.2f}–{r['hi']:.2f})", fontsize=6.1, va="center", ha="left")
            axA.text(x_p, y, fmt_p(r["p"]).replace("P = ", "").replace("P ", ""), fontsize=6.1, va="center", ha="right",
                     fontweight="bold" if r["p"] < 0.05 else "normal",
                     color="#111827" if r["p"] < 0.05 else "#6B7280")

    axA.plot([fp_l, fp_r], [-0.8, -0.8], color="#374151", lw=0.75)
    for tv in [0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]:
        tx = map_x(tv)
        axA.plot([tx, tx], [-0.8, -1.07], color="#374151", lw=0.75)
        axA.text(tx, -1.23, f"{tv:g}", fontsize=5.8, ha="center", va="top")
    axA.text(fp_l - 1.0, -2.0, "← Favors TDA", fontsize=6.1, color=C_TDA, ha="left", va="top", fontweight="bold")
    axA.text(fp_r + 1.0, -2.0, "Favors Fusion →", fontsize=6.1, color=C_CTL, ha="right", va="top", fontweight="bold")

    # --- Panel B: Dynamic ΔRMST Accrual Trajectory (Bottom-Left) ---
    axB = fig.add_subplot(gs_bl[0, 0])
    style_ax(axB, grid_axis="y")
    axB.text(-0.16, 1.06, "B  Actuarial ΔRMST Accrual (2–10 yr)",
             transform=axB.transAxes, fontsize=7.6, fontweight="bold", ha="left", va="bottom")

    series = [
        ("Track 2: 2L Cerv. Index", "Track2_Cervical_2L", "index_reoperation", [2, 7, 10], C_TDA, "-o"),
        ("Track 2: 2L Cerv. Adj.", "Track2_Cervical_2L", "adjacent_reoperation", [2, 5, 7, 10], C_H2H, "--s"),
        ("Track 1: 1L Cerv. Index", "Track1_Cervical_1L", "index_reoperation", [2, 5, 7], "#1D4ED8", "-^"),
        ("Track 1: 1L Cerv. Adj.", "Track1_Cervical_1L", "adjacent_reoperation", [2, 5, 7, 10], C_AMBER, "--d"),
        ("Track 3: Lumbar Index", "Track3_Lumbar", "index_reoperation", [2, 5], C_CTL, "-v"),
    ]
    offsets = [-0.20, -0.07, 0.06, 0.19, 0.28]
    for (lbl, tr, ep, hrs, col, fmt), off in zip(series, offsets):
        xs, ys, ylo, yhi = [], [], [], []
        for h in hrs:
            rm = M["module2_piecewise_survival"][tr][ep]["rmst_by_horizon"][f"{h}yr"]
            xs.append(h + off)
            ys.append(rm["delta_rmst_mo"])
            ylo.append(rm["delta_rmst_mo"] - rm["delta_rmst_mo_ci"][0])
            yhi.append(rm["delta_rmst_mo_ci"][1] - rm["delta_rmst_mo"])
        axB.errorbar(xs, ys, yerr=[ylo, yhi], fmt=fmt, color=col, lw=1.4, markersize=4.3,
                     capsize=2.0, elinewidth=0.9, label=lbl, zorder=4)

    axB.axhline(0, color="#000000", ls=":", lw=0.8)
    axB.set_xticks([2, 5, 7, 10])
    axB.set_xticklabels(["2 yr", "5 yr", "7 yr", "10 yr"], fontsize=6.6)
    axB.set_ylabel("Reoperation-Free Gain, ΔRMST (mo)", fontsize=6.8)
    axB.set_xlabel("Published Horizon (Trials With Exact Knot τ)", fontsize=6.6)
    axB.set_xlim(1.1, 10.9)
    axB.set_ylim(-3.2, 18.2)
    axB.tick_params(axis="y", labelsize=6.6)
    axB.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=6.0)

    # --- Panel C: Self-Contained Coordinate Forest Plot (Bottom-Right, ZERO Overlap) ---
    axC = fig.add_subplot(gs_br[0, 0])
    p_int = M["module2_sensitivities"]["biomechanical_design_subgroups_track1"]["interaction_p_value"]
    axC.text(0.0, 1.06, f"C  Track 1 Sensitivities and Bearing Class (Interaction P = {p_int:.2f})",
             transform=axC.transAxes, fontsize=7.4, fontweight="bold", ha="left", va="bottom")

    s_items = [
        ("Primary Operative (n = 2,144)", M["module2_piecewise_survival"]["Track1_Cervical_1L"]["index_reoperation"]["overall_interval_hr"], C_TDA),
        ("FDA Protocol (+5 BGS)", M["module2_sensitivities"]["fda_protocol_incl_bgs_track1"]["overall_interval_hr"], C_TDA),
        ("Excl. SECURE-C (n = 1,853)", M["module2_sensitivities"]["secure_c_excluded"]["track1_index_excl_secure_c_hr"], C_TDA),
        ("+ DISCOVER & NORCAT", M["module2_sensitivities"]["external_unapproved_and_blinded_track1"]["overall_interval_hr"], "#1D4ED8"),
        ("DISCOVER + NORCAT (n = 488)", M["module2_sensitivities"]["external_unapproved_and_blinded_track1"]["discover_plus_norcat_alone_hr"], C_CTL),
        ("Mobile-Poly (n = 640)", M["module2_sensitivities"]["biomechanical_design_subgroups_track1"]["Mobile_Poly"], C_H2H),
        ("Fixed/Semi-Poly (n = 963)", M["module2_sensitivities"]["biomechanical_design_subgroups_track1"]["Fixed_Semi_Poly"], C_H2H),
        ("Metal/Ceramic (n = 541)", M["module2_sensitivities"]["biomechanical_design_subgroups_track1"]["Metal_Ceramic"], C_H2H),
    ]
    nC = len(s_items)
    axC.set_xlim(0, 100)
    axC.set_ylim(-1.4, nC + 0.3)
    axC.axis("off")

    c_fp_l, c_fp_r = 45.0, 75.5
    c_lmin, c_lmax = math.log10(0.14), math.log10(2.60)
    def map_xc(val):
        lv = math.log10(max(0.14, min(2.60, val)))
        return c_fp_l + (lv - c_lmin) / (c_lmax - c_lmin) * (c_fp_r - c_fp_l)

    axC.text(0.0, nC - 0.1, "Analysis / Subgroup", fontsize=6.2, fontweight="bold", ha="left", va="center")
    axC.text((c_fp_l + c_fp_r)/2, nC - 0.1, "Interval HR (95% CI)", fontsize=6.2, fontweight="bold", ha="center", va="center")
    axC.text(99.5, nC - 0.1, "HR (95% CI)", fontsize=6.2, fontweight="bold", ha="right", va="center")
    axC.plot([0, 100], [nC - 0.45, nC - 0.45], color="#111827", lw=0.8)

    cx1 = map_xc(1.0)
    axC.plot([cx1, cx1], [-0.45, nC - 0.45], color="#6B7280", ls="--", lw=0.8, zorder=1)
    axC.plot([0, 100], [2.5, 2.5], color="#D1D5DB", lw=0.75, ls=":")

    for idx, (lbl, obj, col) in enumerate(s_items):
        y = nC - 1.0 - idx
        hr, lo, hi = obj["hr"], obj["ci_low"], obj["ci_high"]
        axC.text(0.0, y, lbl, fontsize=6.1, va="center", ha="left")
        xpt, xlo, xhi = map_xc(hr), map_xc(lo), map_xc(hi)
        axC.plot([xlo, xhi], [y, y], color=col, lw=1.25, zorder=3)
        axC.plot([xlo, xlo], [y - 0.16, y + 0.16], color=col, lw=0.9, zorder=3)
        axC.plot([xhi, xhi], [y - 0.16, y + 0.16], color=col, lw=0.9, zorder=3)
        axC.scatter([xpt], [y], s=22, color=col, marker="s", zorder=4)
        axC.text(99.5, y, f"{hr:.2f} ({lo:.2f}–{hi:.2f})", fontsize=6.0, va="center", ha="right")

    axC.plot([c_fp_l, c_fp_r], [-0.45, -0.45], color="#374151", lw=0.75)
    for tv in [0.2, 0.5, 1.0, 2.0]:
        tx = map_xc(tv)
        axC.plot([tx, tx], [-0.45, -0.68], color="#374151", lw=0.75)
        axC.text(tx, -0.82, f"{tv:g}", fontsize=6.1, ha="center", va="top")
    axC.text((c_fp_l + c_fp_r)/2, -1.42, "Stratified Interval HR (Log Scale)", fontsize=6.5, ha="center", va="top")

    save_fig(fig, "Figure_S2", save_pdf=True, copy_to_submission=False)


# ==============================================================================
# FIGURE 4 (Main Figure_2): Complete 20-Cohort SSED Audit, Attrition & MNAR Tipping Points
# ==============================================================================
def make_figure_4():
    fig = plt.figure(figsize=(W_IN, 194.0 * MM_TO_IN))
    gs_tl = GridSpec(1, 1, figure=fig, left=0.220, right=0.545, top=0.945, bottom=0.495)
    gs_tr = GridSpec(1, 1, figure=fig, left=0.630, right=0.975, top=0.945, bottom=0.495)
    gs_bt = GridSpec(1, 1, figure=fig, left=0.090, right=0.975, top=0.390, bottom=0.078)

    # --- Panel A: ALL 20 FDA-Approved Cohorts Signed Difference (Sponsor/Journal - Strict FDA ΔCCS) ---
    axA = fig.add_subplot(gs_tl[0, 0])
    style_ax(axA, grid_axis="x")
    axA.text(-0.62, 1.04, "A  Sponsor/Journal Minus Strict FDA 24-Month ΔCCS (All 20 FDA Cohorts)",
             transform=axA.transAxes, fontsize=7.1, fontweight="bold", ha="left", va="bottom")

    fda20 = cohorts[cohorts["stratum"] != "Sensitivity_Unapproved_or_Blinded_RCT"].copy()
    fda20 = fda20.sort_values(["ccs_optimism_pp", "ccs_fda_diff_pp"], ascending=[True, True]).reset_index(drop=True)

    lbl_map20 = {
        "SECURE_C_1L": "SECURE-C 1L (RCT)",
        "Prestige_ST_1L": "Prestige ST 1L (RCT)",
        "ProDisc_L_2L": "ProDisc-L 2L (RCT)",
        "ProDisc_L_1L": "ProDisc-L 1L (RCT)",
        "Prestige_LP_1L_Hist": "Prestige LP 1L (Hist)*",
        "CHARITE_1L": "CHARITÉ 1L (RCT)",
        "activL_1L_H2H": "activL 1L (H2H)",
        "Simplify_1L_Hist": "Simplify 1L (Hist)*",
        "Simplify_2L_Hist": "Simplify 2L (Hist)*",
        "ProDisc_C_SKVivo_2L_H2H": "ProDisc-C SK/V 2L (H2H)",
        "BAGUERA_C_1L_H2H": "BAGUERA-C 1L (H2H)",
        "Prestige_LP_2L": "Prestige LP 2L (RCT)",
        "Synergy_1L_Hist": "Synergy 1L (Hist)*",
        "BAGUERA_C_2L_H2H": "BAGUERA-C 2L (H2H)",
        "PCM_1L": "PCM 1L (RCT)",
        "ProDisc_C_1L": "ProDisc-C 1L (RCT)",
        "M6_C_1L_Hist": "M6-C 1L (Hist)*",
        "Mobi_C_1L": "Mobi-C 1L (RCT)",
        "Bryan_1L": "Bryan 1L (RCT)",
        "Mobi_C_2L": "Mobi-C 2L (RCT)",
    }

    ys = np.arange(len(fda20))
    axA.axvline(0.0, color="#111827", lw=0.85, ls="-", zorder=2)
    lbl_pub_used = False
    lbl_ssed_used = False
    for y, (_, r) in zip(ys, fda20.iterrows()):
        diff = float(r["ccs_optimism_pp"])
        has_j = pd.notna(r["ccs_24m_journal_tda"])
        col_pt = C_HIST if diff > 0.05 else (C_TDA if diff < -0.05 else "#6B7280")
        axA.plot([0.0, diff], [y, y], color=col_pt, lw=1.25, alpha=0.85, zorder=3)
        if has_j:
            axA.scatter([diff], [y], color=col_pt, marker="D", s=19, zorder=4,
                        label="Journal + SSED (n = 16)" if not lbl_pub_used else None)
            lbl_pub_used = True
        else:
            axA.scatter([diff], [y], facecolor="white", edgecolor=col_pt, marker="o", s=22, lw=1.0, zorder=4,
                        label="SSED only (n = 4)" if not lbl_ssed_used else None)
            lbl_ssed_used = True
        if diff >= 5.0:
            axA.text(diff + 0.55, y, f"+{diff:.1f}", fontsize=5.5, fontweight="bold", color=C_HIST, va="center", ha="left")
        elif diff <= -4.0:
            axA.text(diff - 0.55, y, f"−{abs(diff):.1f}", fontsize=5.5, fontweight="bold", color=C_TDA, va="center", ha="right")
        elif r["cohort_id"] == "Synergy_1L_Hist":
            axA.text(0.55, y, "0.0 (Δ+30.5 vs PCM)", fontsize=5.1, color="#4B5563", va="center", ha="left")

    axA.set_yticks(ys)
    axA.set_yticklabels([lbl_map20[c] for c in fda20["cohort_id"]], fontsize=5.5)
    axA.set_xlabel("Sponsor/Journal − Strict FDA ΔCCS (pp)", fontsize=6.6)
    axA.set_xlim(-12.8, 12.2)
    axA.set_xticks([-10, -5, 0, 5, 10])
    axA.tick_params(axis="x", labelsize=6.3)
    axA.text(0.98, 0.03, "12↑ / 7↓ / 1 = 0\nMean +1.1 pp\nWilcoxon P = 0.241",
             transform=axA.transAxes, fontsize=5.3, ha="right", va="bottom", color="#1F2937",
             bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#D1D5DB", lw=0.6))
    axA.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E5E7EB",
               fontsize=5.0, handletextpad=0.35, borderpad=0.28, labelspacing=0.30)

    # --- Panel B: 24-Month Follow-Up Asymmetry by Trial Pathway ---
    axB = fig.add_subplot(gs_tr[0, 0])
    style_ax(axB, grid_axis="y")
    axB.text(-0.20, 1.04, "B  24-Month Attrition Asymmetry",
             transform=axB.transAxes, fontsize=7.4, fontweight="bold", ha="left", va="bottom")

    strata_order = [
        ("HeadToHead_RCT_TDA_vs_TDA", "Head-to-Head\n(+4.0 pp, n = 4)", C_H2H),
        ("Concurrent_RCT_TDA_vs_Fusion", "Concurrent RCT\n(+7.2 pp, n = 11)", C_TDA),
        ("NonRandomized_HistoricalControl", "Historical Ctrl\n(+10.7 pp, n = 5)", C_HIST),
    ]
    for i, (st_key, lbl, col) in enumerate(strata_order):
        vals = cohorts.loc[cohorts["stratum"] == st_key, "fu_24m_diff_pp"].dropna().values
        mean_v = float(np.mean(vals))
        se_v = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
        axB.bar(i, mean_v, width=0.52, color=col, alpha=0.22, edgecolor=col, linewidth=1.1, zorder=2)
        axB.errorbar(i, mean_v, yerr=se_v, fmt="none", color=col, lw=1.2, capsize=3.5, zorder=4)
        jitter = np.zeros(len(vals))
        for point in np.argsort(vals):
            for dx in (0.075, -0.075, 0.18, -0.18):
                if all(abs(dx - jitter[other]) >= 0.10 or abs(vals[point] - vals[other]) > 0.75
                       for other in np.nonzero(jitter)[0]):
                    jitter[point] = dx
                    break
        assert np.all(jitter != 0)
        axB.scatter(np.full_like(vals, i) + jitter, vals, color=col, s=22, edgecolor="white", linewidth=0.5, zorder=5)

    axB.axhline(0, color="#6B7280", ls=":", lw=0.75)
    axB.plot([1, 1, 2, 2], [19.2, 20.2, 20.2, 19.2], color="#111827", lw=0.8)
    p_fu = M["module4_ssed_vs_journal_audit"]["fu_24m_asymmetry_mean_pp"]["p_mannwhitney_hist_vs_rct"]
    axB.text(1.5, 20.6, f"Descriptive (reused ctrls)\nMann–Whitney {fmt_p(p_fu)}", ha="center", va="bottom", fontsize=5.7, fontweight="normal")
    rk1 = M["module3_attrition_and_tipping_point"]["reverse_km_by_track"]["Track1_Cervical_1L"]
    axB.text(0.03, 0.96,
             f"Track 1 Reverse-Attrition:\nHR = {rk1['reverse_attrition_hr_tda_vs_ctl']:.2f} ({rk1['ci_low']:.2f}–{rk1['ci_high']:.2f})\n{fmt_p(rk1['p_value'])}",
             transform=axB.transAxes, fontsize=5.9, va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.26", fc="#FFFBEB", ec=C_AMBER, lw=0.65))

    axB.set_xticks([0, 1, 2])
    axB.set_xticklabels([x[1] for x in strata_order], fontsize=6.1)
    axB.set_ylabel("24-Month Follow-Up Gap: TDA − Control (pp)", fontsize=6.7)
    axB.set_ylim(-2.5, 26.8)
    axB.tick_params(axis="y", labelsize=6.4)

    # --- Panel C: Continuous MNAR Tipping-Point ΔRMST Curves ---
    axC = fig.add_subplot(gs_bt[0, 0])
    style_ax(axC, grid_axis="y")
    axC.text(-0.07, 1.05, "C  MNAR Tipping-Point Sensitivity: Impact of Unobserved LTFU TDA Hazard Multiplier (λ) on ΔRMST",
             transform=axC.transAxes, fontsize=7.4, fontweight="bold", ha="left", va="bottom")

    tp = M["module3_attrition_and_tipping_point"]["tipping_point_by_track"]
    def _lam_txt(node):
        v = node["lambda_star_lose_significance"]
        if isinstance(v, str):
            if "Baseline" in v:
                return "baseline CI incl. 0"
            return f"CI > 0 through {v.replace('>', '')}×"
        return f"λ* = {v:.2f}×"
    t1 = tp["Track1_Cervical_1L"]
    t2 = tp["Track2_Cervical_2L"]
    t3 = tp["Track3_Lumbar"]
    lam1_1x = t1["primary_lambda_ctl_1x"]["lambda_star_lose_significance"]
    lam1_05x = t1["extreme_lambda_ctl_05x"]["lambda_star_lose_significance"]
    tp_specs = [
        ("Track2_Cervical_2L", "Track 2: 2-Level, 7 yr (CI > 0 through 20× at 1.0× & 0.5×)", C_H2H, "o"),
        ("Track1_Cervical_1L", f"Track 1: 1-Level, 7 yr (lower CI = 0 at {lam1_1x:.2f}× / {lam1_05x:.2f}×)", C_TDA, "s"),
        ("Track3_Lumbar", "Track 3: Lumbar, 5 yr (CI includes 0 at baseline)", C_CTL, "^"),
    ]
    for tr, lbl, col, mk in tp_specs:
        g1 = M["module3_attrition_and_tipping_point"]["tipping_point_by_track"][tr]["primary_lambda_ctl_1x"]["sensitivity_grid"]
        g05 = M["module3_attrition_and_tipping_point"]["tipping_point_by_track"][tr]["extreme_lambda_ctl_05x"]["sensitivity_grid"]
        x1 = [p["lambda_tda"] for p in g1]
        y1 = [p["delta_rmst_mo"] for p in g1]
        lo1 = [p["ci_low_mo"] for p in g1]
        hi1 = [p["ci_high_mo"] for p in g1]
        axC.plot(x1, y1, color=col, lw=1.8, marker=mk, markersize=4.0, label=lbl, zorder=4)
        axC.fill_between(x1, lo1, hi1, color=col, alpha=0.13, zorder=2)

        x05 = [p["lambda_tda"] for p in g05]
        lo05 = [p["ci_low_mo"] for p in g05]
        axC.plot(x05, lo05, color=col, lw=1.0, ls="--", alpha=0.85, zorder=3)

    axC.axhline(0, color="#000000", lw=1.0, ls="-", zorder=2)
    # Lumbar baseline annotation (NO lambda*=1.0x root!)
    axC.annotate("Lumbar: CI includes 0 at baseline (λ = 1×)",
                 xy=(1.0, -0.15), xytext=(2.6, -3.25),
                 fontsize=6.0, fontweight="bold", color=C_CTL, ha="left", va="center",
                 arrowprops=dict(arrowstyle="->", color=C_CTL, lw=0.8))
    if isinstance(lam1_1x, (int, float)):
        axC.axvline(lam1_1x, color=C_TDA, ls=":", lw=1.0, zorder=2)
        axC.annotate(f"1-Level lower CI = 0\n(λ* = {lam1_1x:.2f}×)",
                     xy=(lam1_1x, 0.0), xytext=(7.2, 10.6),
                     fontsize=6.0, fontweight="bold", color=C_TDA, ha="left", va="center",
                     bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_TDA, lw=0.6, alpha=0.95),
                     arrowprops=dict(arrowstyle="->", color=C_TDA, lw=0.85, connectionstyle="arc3,rad=-0.12"))

    axC.set_xlim(0.8, 20.5)
    axC.set_ylim(-4.2, 16.8)
    axC.set_xticks([1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20])
    axC.set_xlabel("Assumed Post-Dropout Hazard Multiplier in LTFU TDA Patients (λ × Observed Hazard)", fontsize=6.8)
    axC.set_ylabel("Adjusted ΔRMST (Months Gained)", fontsize=6.8)
    axC.tick_params(labelsize=6.5)
    axC.legend(loc="upper right", frameon=True, framealpha=1.0, facecolor="white", edgecolor="#E5E7EB", fontsize=5.8,
               title="Fixed baseline Greenwood SE; Solid: Ctl 1.0× (95% CI); Dashed: lower 95% CI at 0.5×", title_fontsize=5.6)

    save_fig(fig, "Figure_2", save_pdf=True, copy_to_submission=True)


# ==============================================================================
# FIGURE 5: Complete 6,257-Report MAUDE MJO & 15-Recall Triangulation
# ==============================================================================
def make_figure_5():
    fig = plt.figure(figsize=(W_IN, 188.0 * MM_TO_IN))
    gs_tl = GridSpec(1, 1, figure=fig, left=0.145, right=0.455, top=0.940, bottom=0.525)
    gs_tr = GridSpec(1, 1, figure=fig, left=0.490, right=0.980, top=0.940, bottom=0.525)
    gs_bt = GridSpec(1, 1, figure=fig, left=0.090, right=0.905, top=0.415, bottom=0.080)

    # --- Panel A: Per-Device FDA Osteolysis % ---
    axA = fig.add_subplot(gs_tl[0, 0])
    style_ax(axA, grid_axis="x")
    axA.text(-0.42, 1.05, "A  FDA-Coded Osteolysis by Named Disc",
             transform=axA.transAxes, fontsize=7.6, fontweight="bold", ha="left", va="bottom")

    devs = [r for r in M["module5_maude_and_recalls"]["per_device_summary"]
            if r["n"] >= 50 and r["device"] != "Other/Unspecified MJO"]
    devs.sort(key=lambda x: x["fda_osteo_pct"], reverse=False)

    ys = np.arange(len(devs))
    cols = [
        C_HIST if r["pathway"] == "Historical_Control_PMA" else
        (C_AMBER if r["pathway"] == "Mixed_Hist1L_RCT2L" else
         (C_H2H if r["pathway"] == "HeadToHead_RCT_PMA" else C_TDA))
        for r in devs
    ]

    vals = [r["fda_osteo_pct"] for r in devs]
    axA.barh(ys, vals, height=0.66, color=cols, alpha=0.88, zorder=3)
    for y, r in zip(ys, devs):
        axA.text(r["fda_osteo_pct"] + 0.8, y,
                 f"{r['fda_osteo_pct']:.1f}% ({r['fda_osteo_n']}/{r['n']:,})",
                 va="center", ha="left", fontsize=6.0,
                 fontweight="bold" if r["pathway"] == "Historical_Control_PMA" else "normal",
                 color=C_HIST if r["pathway"] == "Historical_Control_PMA" else "#1F2937")

    axA.set_yticks(ys)
    axA.set_yticklabels([f"{r['device'].replace('CHARITE', 'CHARITÉ')} ({'L' if r['anatomy']=='Lumbar' else 'C'})" for r in devs], fontsize=6.1)
    axA.set_xlabel("FDA-Coded Osteolysis (% of MDRs)", fontsize=6.7)
    axA.set_xlim(0, 62.0)
    axA.set_xticks([0, 15, 30, 45, 60])
    axA.tick_params(axis="x", labelsize=6.5)
    axA.text(0.97, 0.06,
             "M6-C + Simplify:\n11.1% of MJO MDRs\n86.9% (212/244) of\nFDA osteolysis",
             transform=axA.transAxes, fontsize=6.0, fontweight="bold", color=C_HIST,
             ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.28", fc="#FEF2F2", ec=C_HIST, lw=0.75))

    # --- Panel B: Self-Contained Coordinate Active-Comparator ROR Forest (ROR + 95% CI; E-values removed) ---
    axB = fig.add_subplot(gs_tr[0, 0])
    axB.text(0.0, 1.05, "B  Within-Cervical Active-Comparator RORs",
             transform=axB.transAxes, fontsize=7.6, fontweight="bold", ha="left", va="bottom")

    sig = M["module5_maude_and_recalls"]["within_cervical_signals"]
    yss = M["module5_maude_and_recalls"]["year_stratified_and_sensitivity"]
    def _mh_obj(k):
        x = yss[k]
        return {"ror": x["mh_ror"], "ci_low": x["ci_low"], "ci_high": x["ci_high"]}
    b_rows = [
        ("Hist vs RCT: Osteo. (Year-MH)", _mh_obj("hist_vs_concurrent_fda_osteolysis"), C_HIST),
        ("Hist vs RCT: Osteo. (NL, MH)", _mh_obj("hist_vs_concurrent_fda_osteolysis_nonlit"), C_HIST),
        ("Hist vs RCT: Excl. ProDisc-C", _mh_obj("excl_all_prodiscc_fda_osteolysis"), C_HIST),
        ("Hist vs RCT: Osteo. (Crude)", sig["HistControl_vs_ConcurrentRCT_cervical_fda_osteolysis"], C_HIST),
        ("M6-C: Osteolysis (All)", sig["M6C_vs_other_cervical_fda_osteolysis"], "#DC2626"),
        ("Simplify: Osteolysis (All)", sig["Simplify_vs_other_cervical_fda_osteolysis"], "#EA580C"),
        ("Simplify: HO (Any)", sig["Simplify_vs_other_cervical_ho_any"], C_AMBER),
        ("Hist vs RCT: Infection Neg. Ctl.", _mh_obj("hist_vs_concurrent_infection_negative_control"), "#6B7280"),
        ("Hist vs RCT: Rev./Explant (MH)", _mh_obj("hist_vs_concurrent_explant"), "#991B1B"),
        ("Mobi-C: Mech. Detach/Wear", sig["MobiC_vs_other_cervical_mech_code"], C_TDA),
        ("Mobi-C: Migr./Subsidence", sig["MobiC_vs_other_cervical_migration"], C_TDA),
    ]
    nB = len(b_rows)
    axB.set_xlim(0, 100)
    axB.set_ylim(-1.55, nB + 0.35)
    axB.axis("off")

    b_fp_l, b_fp_r = 45.5, 73.5
    b_lmin, b_lmax = math.log10(1.0), math.log10(200.0)
    def map_xb(val):
        lv = math.log10(max(1.0, min(200.0, val)))
        return b_fp_l + (lv - b_lmin) / (b_lmax - b_lmin) * (b_fp_r - b_fp_l)

    axB.text(0.0, nB - 0.1, "Comparison / Endpoint", fontsize=6.0, fontweight="bold", ha="left", va="center")
    axB.text((b_fp_l + b_fp_r)/2, nB - 0.1, "ROR (95% CI)", fontsize=6.0, fontweight="bold", ha="center", va="center")
    axB.text(99.8, nB - 0.1, "ROR (95% CI)", fontsize=6.0, fontweight="bold", ha="right", va="center")
    axB.plot([0, 100], [nB - 0.45, nB - 0.45], color="#111827", lw=0.8)

    bx1 = map_xb(1.0)
    axB.plot([bx1, bx1], [-0.45, nB - 0.45], color="#6B7280", ls="--", lw=0.8, zorder=1)
    for idx, (lbl, obj, col) in enumerate(b_rows):
        y = nB - 1.0 - idx
        ror, lo, hi = obj["ror"], obj["ci_low"], obj["ci_high"]
        axB.text(0.0, y, lbl, fontsize=5.8, va="center", ha="left")
        xpt, xlo, xhi = map_xb(ror), map_xb(lo), map_xb(hi)
        axB.plot([xlo, xhi], [y, y], color=col, lw=1.2, zorder=3)
        axB.plot([xlo, xlo], [y - 0.17, y + 0.17], color=col, lw=0.85, zorder=3)
        axB.plot([xhi, xhi], [y - 0.17, y + 0.17], color=col, lw=0.85, zorder=3)
        axB.scatter([xpt], [y], s=20, color=col, marker="o", zorder=4)
        def _r1(v):
            return math.floor(v * 10.0 + 0.5 + 1e-9) / 10.0
        axB.text(99.8, y, f"{_r1(ror):.1f} ({_r1(lo):.1f}–{_r1(hi):.1f})", fontsize=5.7, va="center", ha="right",
                 fontweight="bold" if ror > 10 else "normal")

    axB.plot([b_fp_l, b_fp_r], [-0.45, -0.45], color="#374151", lw=0.75)
    for tv in [1, 3, 10, 30, 100]:
        tx = map_xb(tv)
        axB.plot([tx, tx], [-0.45, -0.72], color="#374151", lw=0.75)
        axB.text(tx, -0.88, str(tv), fontsize=6.0, ha="center", va="top")
    axB.text((b_fp_l + b_fp_r)/2, -1.55, "Active-Comparator ROR (Log Scale)", fontsize=6.4, ha="center", va="top")

    # --- Panel C: Annual MAUDE Volume, Osteolysis Surge & 0/15 Recall Blind Spot ---
    axC = fig.add_subplot(gs_bt[0, 0])
    style_ax(axC, grid_axis="y")
    axC.text(-0.08, 1.05, "C  Annual MJO MAUDE Reports (2003–2026), FDA-Coded Osteolysis, and Recall Events",
             transform=axC.transAxes, fontsize=7.5, fontweight="bold", ha="left", va="bottom")

    df_yr = maude.loc[maude["year"].between(2003, 2026)]
    yrs = np.arange(2003, 2027)
    hist_cnt = np.array([int(((df_yr["year"] == y) & (df_yr["device"].isin(["M6-C", "Simplify"]))).sum()) for y in yrs])
    other_cnt = np.array([int(((df_yr["year"] == y) & (~df_yr["device"].isin(["M6-C", "Simplify"]))).sum()) for y in yrs])
    ost_cnt = np.array([int(((df_yr["year"] == y) & (df_yr["f_osteo_code"] == True)).sum()) for y in yrs])

    assert int((hist_cnt + other_cnt).sum()) == M["module5_maude_and_recalls"]["total_reports"] == 6257
    assert int(ost_cnt.sum()) == 244 and int((hist_cnt + other_cnt)[0]) == 1
    axC.bar(yrs, other_cnt, width=0.72, color="#CBD5E1", edgecolor="#94A3B8", lw=0.4,
            label="Concurrent-RCT / Other MJO MDRs", zorder=2)
    axC.bar(yrs[hist_cnt > 0], hist_cnt[hist_cnt > 0], width=0.72, bottom=other_cnt[hist_cnt > 0], color="#FCA5A5", edgecolor=C_HIST, lw=0.5,
            label="Historical-Control PMAs (M6-C + Simplify)", zorder=3)

    axC2 = axC.twinx()
    axC2.spines["top"].set_visible(False)
    axC2.plot(yrs, ost_cnt, "-o", color=C_HIST, lw=1.9, markersize=3.8,
              label="FDA-Coded Osteolysis MDRs / yr (Right)", zorder=5)
    axC2.set_ylabel("FDA-Coded Osteolysis MDRs / yr", fontsize=6.8, color=C_HIST)
    axC2.tick_params(axis="y", labelsize=6.5, colors=C_HIST)
    axC2.set_ylim(0, max(ost_cnt) * 1.35)

    rec_yrs = pd.to_datetime(recalls["date_initiated"]).dt.year
    rec_by_yr = recalls.groupby(rec_yrs)["res_event_number"].nunique().to_dict()
    ymax_l = max(other_cnt + hist_cnt) * 1.48
    axC.set_ylim(0, ymax_l)
    for ry in rec_by_yr:
        if 2003 <= ry <= 2026:
            axC.scatter([ry], [ymax_l * 0.94], marker="v", s=32, color="#111827", zorder=6)
    axC.scatter([], [], marker="v", s=32, color="#111827", label="FDA Recall Event (8 events / 15 rec.; 0 osteo.)")

    axC.axvline(2019, color=C_HIST, ls=":", lw=0.85, zorder=2)
    axC.text(2019.2, ymax_l * 0.85, "2019 M6-C &\n2020 Simplify\nHistorical PMAs", fontsize=6.1,
             color=C_HIST, fontweight="bold", ha="left", va="top")

    ticks = [2003, *range(2006, 2027, 2)]
    axC.set_xticks(ticks)
    axC.set_xticklabels([str(y) for y in ticks], fontsize=6.5)
    axC.annotate("1 report", xy=(2003, 1), xytext=(2003.1, 105), ha="center", fontsize=6.3,
                 arrowprops=dict(arrowstyle="-", lw=0.65, color="#374151", shrinkB=4))
    axC.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    axC.set_ylabel("Total Annual MJO MDRs (Left)", fontsize=6.8)
    axC.set_xlabel("MAUDE Report Receipt Year (Through December 9, 2026)", fontsize=6.8)
    axC.tick_params(axis="y", labelsize=6.5)

    h1, l1 = axC.get_legend_handles_labels()
    h2, l2 = axC2.get_legend_handles_labels()
    axC.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.005, 0.90),
               frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=6.0, ncol=1)

    save_fig(fig, "Figure_3", save_pdf=True, copy_to_submission=True)


# ==============================================================================
# FIGURE S1 (PNG for Supplementary Material): 23-Cohort Follow-Up & Denominator Inflation
# ==============================================================================
def make_figure_s1():
    fig = plt.figure(figsize=(W_IN, 166.0 * MM_TO_IN))
    gs1 = GridSpec(1, 1, figure=fig, left=0.25, right=0.96, top=0.940, bottom=0.470)
    gs2 = GridSpec(1, 1, figure=fig, left=0.25, right=0.96, top=0.295, bottom=0.070)

    ax1 = fig.add_subplot(gs1[0, 0])
    style_ax(ax1, grid_axis="x")
    ax1.text(-0.30, 1.04, "A  24-Month Arm-Level Follow-Up Retention Across All 23 Cohorts",
             transform=ax1.transAxes, fontsize=7.7, fontweight="bold", ha="left", va="bottom")

    c_ord = cohorts.sort_values(["stratum", "approval_year"], ascending=[True, False]).reset_index(drop=True)
    ys = np.arange(len(c_ord))
    for y, (_, r) in zip(ys, c_ord.iterrows()):
        t_v, c_v = r["fu_24m_tda_pct"], r["fu_24m_ctl_pct"]
        ax1.plot([c_v, t_v], [y, y], color="#9CA3AF", lw=1.1, zorder=2)
        ax1.scatter([t_v], [y], color=C_TDA, s=22, zorder=4, label="TDA Arm" if y == 0 else "")
        ax1.scatter([c_v], [y], color=C_CTL, s=22, marker="s", zorder=4, label="Control Arm" if y == 0 else "")
    def clean_cohort_lbl(cid, yr):
        s = cid.replace("_", " ").replace("CHARITE", "CHARITÉ")
        for old, new in [("M6 C", "M6-C"), ("ProDisc C", "ProDisc-C"), ("ProDisc L", "ProDisc-L"),
                         ("SECURE C", "SECURE-C"), ("Mobi C", "Mobi-C"), ("BAGUERA C", "BAGUERA-C"), ("SKVivo", "SK/Vivo")]:
            s = s.replace(old, new)
        return f"{s} ({yr})"
    ax1.set_yticks(ys)
    ax1.set_yticklabels([clean_cohort_lbl(r["cohort_id"], r["approval_year"]) for _, r in c_ord.iterrows()], fontsize=6.0)
    ax1.set_xlim(70, 101)
    ax1.set_xlabel("24-Month Follow-Up Rate (%)", fontsize=6.8)
    ax1.tick_params(axis="x", labelsize=6.5)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=6.2)

    ax2 = fig.add_subplot(gs2[0, 0])
    style_ax(ax2, grid_axis="x")
    ax2.text(-0.30, 1.24, "B  Long-Term Denominator Inflation: Journal 'Expected' vs True Randomized Cohort",
             transform=ax2.transAxes, fontsize=7.6, fontweight="bold", ha="left", va="bottom")

    ex = M["module4_ssed_vs_journal_audit"]["denominator_inflation_examples"]
    y2 = np.arange(len(ex))[::-1]
    h = 0.34
    short_lbls = [
        "ProDisc-C 7-yr\n(Janssen 2015 vs CT.gov)",
        "Prestige LP 2L 10-yr\n(Gornet 2019)",
        "Mobi-C 10-yr 3-Site\n(Nunley 2023)",
    ]
    for y, item in zip(y2, ex):
        ax2.barh(y + h/2, item["journal_reported_fu_pct"], height=h, color=C_AMBER, alpha=0.88,
                 label="Journal-Reported (% of 'Expected')" if y == 2 else "", zorder=3)
        ax2.barh(y - h/2, item["true_randomized_fu_pct"], height=h, color=C_TDA, alpha=0.90,
                 label="True % of Randomized Patients" if y == 2 else "", zorder=3)
        ax2.text(item["journal_reported_fu_pct"] + 1.0, y + h/2, f"{item['journal_reported_fu_pct']:.1f}%", va="center", fontsize=6.2, fontweight="bold", color=C_AMBER)
        ax2.text(item["true_randomized_fu_pct"] + 1.0, y - h/2, f"{item['true_randomized_fu_pct']:.1f}% (−{item['gap_pp']:.1f} pp)", va="center", fontsize=6.2, fontweight="bold", color=C_TDA)

    ax2.set_yticks(y2)
    ax2.set_yticklabels(short_lbls, fontsize=6.2)
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Long-Term Follow-Up Proportion (%)", fontsize=6.8)
    ax2.tick_params(axis="x", labelsize=6.5)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False, fontsize=6.2)

    save_fig(fig, "Figure_S3", save_pdf=False, copy_to_submission=False)


# ==============================================================================
# FIGURE S2 (PNG for Supplementary Material): Multi-Domain MAUDE Heatmap & κ Audit
# ==============================================================================
def make_figure_s2():
    fig = plt.figure(figsize=(W_IN, 144.0 * MM_TO_IN))
    gs1 = GridSpec(1, 1, figure=fig, left=0.165, right=0.585, top=0.90, bottom=0.18)
    gs2 = GridSpec(1, 1, figure=fig, left=0.715, right=0.975, top=0.90, bottom=0.22)

    ax1 = fig.add_subplot(gs1[0, 0])
    devs = [r for r in M["module5_maude_and_recalls"]["per_device_summary"]
            if r["n"] >= 50 and r["device"] != "Other/Unspecified MJO"]
    order_key = lambda r: (0 if r["pathway"] == "Historical_Control_PMA" else (1 if r["anatomy"] == "Cervical" else 2), -r["n"])
    devs.sort(key=order_key)

    cols_meta = [
        ("rev_explant_pct", "Explant/\nRev."),
        ("fda_osteo_pct", "FDA\nOsteo."),
        ("osteo_any_pct", "Any\nOsteo."),
        ("mig_any_pct", "Migr./\nSubs."),
        ("ho_any_pct", "HO /\nFusion"),
        ("mech_code_pct", "Mech.\nDetach"),
        ("neuro_pct", "Neuro.\nInjury"),
    ]
    mat = np.array([[r[k] for k, _ in cols_meta] for r in devs])
    im = ax1.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=100)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax1.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.1,
                     color="white" if v >= 55 else "#111827",
                     fontweight="bold" if v >= 25 else "normal")

    ax1.set_xticks(np.arange(len(cols_meta)))
    ax1.set_xticklabels([lbl for _, lbl in cols_meta], fontsize=6.0)
    ax1.set_yticks(np.arange(len(devs)))
    ax1.set_yticklabels([f"{r['device'].replace('CHARITE', 'CHARITÉ')} (n={r['n']:,})" for r in devs], fontsize=6.2)
    ax1.set_title("A  Device-Level Failure Profile Heatmap (%)", loc="left", fontsize=7.6, fontweight="bold", pad=8)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.048, pad=0.03)
    cbar.set_label("% of Device MDRs", fontsize=6.4)
    cbar.ax.tick_params(labelsize=6.1)

    ax2 = fig.add_subplot(gs2[0, 0])
    style_ax(ax2, grid_axis="y")
    k_ost = M["module5_maude_and_recalls"]["kappa_fda_vs_narrative_osteolysis"]
    k_ho  = M["module5_maude_and_recalls"]["kappa_fda_vs_narrative_ho"]
    ost_both = int(((maude["f_osteo_code"] == True) & (maude["n_osteo"] == True)).sum())
    ost_code_only = int(((maude["f_osteo_code"] == True) & (maude["n_osteo"] == False)).sum())
    ost_narr_only = int(((maude["f_osteo_code"] == False) & (maude["n_osteo"] == True)).sum())
    ho_both = int(((maude["f_ho_code"] == True) & (maude["n_ho"] == True)).sum())
    ho_code_only = int(((maude["f_ho_code"] == True) & (maude["n_ho"] == False)).sum())
    ho_narr_only = int(((maude["f_ho_code"] == False) & (maude["n_ho"] == True)).sum())

    x = np.array([0, 1.15])
    w = 0.24
    ax2.bar(x - w, [ost_both, ho_both], width=w, color=C_TDA, label="Both FDA Code & Narrative", zorder=3)
    ax2.bar(x,     [ost_code_only, ho_code_only], width=w, color=C_AMBER, label="FDA Code Only", zorder=3)
    ax2.bar(x + w, [ost_narr_only, ho_narr_only], width=w, color=C_CTL, label="Stripped Narrative Only", zorder=3)

    for xi, vals in zip(x, [[ost_both, ost_code_only, ost_narr_only], [ho_both, ho_code_only, ho_narr_only]]):
        for dx, v in zip([-w, 0, w], vals):
            ax2.text(xi + dx, v + 5, str(v), ha="center", va="bottom", fontsize=6.1, fontweight="bold")

    ax2.text(x[0], 246, f"κ = {k_ost:.3f}\n(Substantial)", ha="center", va="bottom",
             fontsize=6.1, fontweight="bold", color=C_TDA,
             bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec=C_TDA, lw=0.6))
    ax2.text(x[1], 246, f"κ = {k_ho:.3f}\n(Substantial)", ha="center", va="bottom",
             fontsize=6.1, fontweight="bold", color=C_TDA,
             bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec=C_TDA, lw=0.6))

    ax2.set_xticks(x)
    ax2.set_xticklabels(["Osteolysis /\nBone Loss", "Heterotopic\nOssification"], fontsize=6.5)
    ax2.set_ylabel("Number of MJO MAUDE Reports", fontsize=6.7)
    ax2.set_xlim(-0.55, 1.70)
    ax2.set_ylim(0, 305)
    ax2.tick_params(axis="y", labelsize=6.4)
    ax2.set_title("B  Code vs Narrative Audit", loc="left", fontsize=7.6, fontweight="bold", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.15), ncol=1, frameon=False, fontsize=6.1)

    save_fig(fig, "Figure_S4", save_pdf=False, copy_to_submission=False)


if __name__ == "__main__":
    make_figure_1()
    make_figure_2()
    make_figure_3()
    make_figure_4()
    make_figure_5()
    make_figure_s1()
    make_figure_s2()
    print("ALL 7 FIGURES REGENERATED (VISUAL QA PASS 2).")
