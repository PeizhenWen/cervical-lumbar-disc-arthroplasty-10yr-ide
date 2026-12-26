#!/usr/bin/env Rscript
# ==============================================================================
# Article 28 (O07): Independent R (stats) Verification of Milestone-Anchored
# Interval-Censored & Actuarial Survival Estimators + MAUDE Active-Comparator RORs
# Zero synthetic equidistant timestamps; zero unsupported interval subdivisions.
# ==============================================================================
suppressPackageStartupMessages({
  library(jsonlite)
})

base_dir <- str(Path(__file__).resolve().parents[1])
res_dir  <- file.path(base_dir, "_WORK/03_results")
ver_dir  <- file.path(base_dir, "_WORK/06_verification")
dir.create(ver_dir, showWarnings = FALSE, recursive = TRUE)

py_master <- fromJSON(file.path(res_dir, "master_results.json"), simplifyVector = FALSE)
iv_idx    <- read.csv(file.path(res_dir, "frozen_milestone_intervals_index.csv"), stringsAsFactors = FALSE)
iv_adj    <- read.csv(file.path(res_dir, "frozen_milestone_intervals_adjacent.csv"), stringsAsFactors = FALSE)
iv_ext    <- read.csv(file.path(res_dir, "frozen_milestone_intervals_external_sens.csv"), stringsAsFactors = FALSE)
maude_df  <- read.csv(file.path(res_dir, "frozen_maude_mjo_6257.csv"), stringsAsFactors = FALSE)

# 1. Exact Trial x Interval Stratified Piecewise-Exponential Poisson GLM + CLogLog + Period LRT
fit_interval_hr <- function(df, event_col = "events") {
  d <- df[df$person_years > 0, , drop = FALSE]
  if (nrow(d) == 0) return(NULL)
  d$stratum <- paste(d$trial_id, sprintf("%.6f", d$t_start), sprintf("%.6f", d$t_end), sep = "__")
  d$ev_use  <- as.numeric(d[[event_col]])

  st_ev <- tapply(d$ev_use, d$stratum, sum)
  st_arms <- tapply(d$arm, d$stratum, function(x) length(unique(x)))
  keep <- names(st_ev)[st_ev > 0 & st_arms == 2]
  dm <- d[d$stratum %in% keep, , drop = FALSE]

  ev1 <- sum(d$ev_use[d$arm == 1])
  ev0 <- sum(d$ev_use[d$arm == 0])
  py1 <- sum(d$person_years[d$arm == 1])
  py0 <- sum(d$person_years[d$arm == 0])

  if (nrow(dm) == 0 || sum(dm$ev_use[dm$arm == 1]) == 0 || sum(dm$ev_use[dm$arm == 0]) == 0) {
    irr <- ((ev1 + 0.5) / py1) / ((ev0 + 0.5) / py0)
    se <- sqrt(1 / (ev1 + 0.5) + 1 / (ev0 + 0.5))
    z <- log(irr) / se
    return(list(
      hr = round(irr, 4),
      ci_low = round(exp(log(irr) - qnorm(0.975) * se), 4),
      ci_high = round(exp(log(irr) + qnorm(0.975) * se), 4),
      p_value = 2 * (1 - pnorm(abs(z))),
      cloglog_hr = NA_real_,
      period_interaction_p = NA_real_
    ))
  }

  dm$stratum_f <- factor(dm$stratum)
  fml_p <- if (nlevels(dm$stratum_f) >= 2) {
    ev_use ~ arm + stratum_f - 1 + offset(log(person_years))
  } else {
    ev_use ~ arm + offset(log(person_years))
  }
  fit_p <- suppressWarnings(
    glm(fml_p, data = dm, family = poisson(link = "log"))
  )
  s_p <- summary(fit_p, dispersion = 1)
  b <- unname(coef(fit_p)["arm"])
  se_b <- unname(s_p$coefficients["arm", "Std. Error"])
  pval <- unname(s_p$coefficients["arm", "Pr(>|z|)"])

  cl_hr <- NA_real_
  if (event_col == "events" && all(dm$n_eff > dm$ev_use)) {
    fml_cl <- if (nlevels(dm$stratum_f) >= 2) {
      cbind(ev_use, n_eff - ev_use) ~ arm + stratum_f - 1
    } else {
      cbind(ev_use, n_eff - ev_use) ~ arm
    }
    fit_cl <- tryCatch(
      suppressWarnings(
        glm(fml_cl, data = dm, family = binomial(link = "cloglog"))
      ),
      error = function(e) NULL
    )
    if (!is.null(fit_cl)) {
      cl_hr <- round(exp(unname(coef(fit_cl)["arm"])), 4)
    }
  }

  # Exact LRT for early (0-2 yr) vs late (>2 yr) period interaction
  p_int <- NA_real_
  if (event_col == "events") {
    has_early <- any(dm$t_end <= 2.0 + 1e-9)
    has_late  <- any(dm$t_start >= 2.0 - 1e-9)
    if (has_early && has_late) {
      dm_el <- dm[dm$t_end <= 2.0 + 1e-9 | dm$t_start >= 2.0 - 1e-9, , drop = FALSE]
      st_el <- tapply(dm_el$ev_use, dm_el$stratum, sum)
      dm_el <- dm_el[dm_el$stratum %in% names(st_el)[st_el > 0], , drop = FALSE]
      if (nrow(dm_el) >= 4) {
        dm_el$stratum_f <- factor(dm_el$stratum)
        dm_el$arm_x_late <- dm_el$arm * as.numeric(dm_el$t_start >= 2.0 - 1e-9)
        m0 <- suppressWarnings(glm(ev_use ~ arm + stratum_f - 1 + offset(log(person_years)),
                                   data = dm_el, family = poisson()))
        m1 <- suppressWarnings(glm(ev_use ~ arm + arm_x_late + stratum_f - 1 + offset(log(person_years)),
                                   data = dm_el, family = poisson()))
        lrt <- max(0, 2 * (as.numeric(logLik(m1)) - as.numeric(logLik(m0))))
        p_int <- pchisq(lrt, df = 1, lower.tail = FALSE)
      }
    }
  }

  list(
    events_tda = ev1,
    events_ctl = ev0,
    hr = round(exp(b), 4),
    ci_low = round(exp(b - qnorm(0.975) * se_b), 4),
    ci_high = round(exp(b + qnorm(0.975) * se_b), 4),
    p_value = pval,
    cloglog_hr = cl_hr,
    period_interaction_p = p_int,
    loglik = as.numeric(logLik(fit_p))
  )
}

# 2. Strictly Milestone-Supported Piecewise Interval HR (NEVER splits spanning intervals)
fit_piecewise_interval <- function(df, windows) {
  out <- list()
  for (w in windows) {
    lo <- w[1]; hi <- w[2]
    sub <- df[df$t_start >= lo - 1e-9 & df$t_end <= hi + 1e-9, , drop = FALSE]
    if (nrow(sub) == 0) next
    stopifnot(all(sub$t_start >= lo - 1e-9 & sub$t_end <= hi + 1e-9))
    wlab <- paste0(lo, "-", hi, " yr")
    res <- fit_interval_hr(sub, "events")
    if (!is.null(res)) out[[wlab]] <- res
  }
  out
}

# 3. Exact Milestone-Anchored Piecewise-Constant-Hazard Actuarial RMST + Greenwood Delta SE + Deterministic Bounds
calc_milestone_arm_rmst <- function(df_arm, tau) {
  sub <- df_arm[df_arm$t_end <= tau + 1e-9, , drop = FALSE]
  sub <- sub[order(sub$t_start), , drop = FALSE]
  stopifnot(nrow(sub) > 0 && abs(max(sub$t_end) - tau) <= 1e-6)

  S_prev <- 1.0
  S_lo_prev <- 1.0
  S_hi_prev <- 1.0
  K <- nrow(sub)
  areas <- numeric(K)
  dA <- numeric(K)
  vt <- numeric(K)
  rmst_lo <- 0.0
  rmst_hi <- 0.0

  for (j in seq_len(K)) {
    L <- sub$width_yr[j]
    d <- sub$events[j]
    n_start <- sub$n_start[j]
    n_end <- sub$n_end[j]
    n_eff <- sub$n_eff[j]
    q <- min(max(d / max(n_eff, 1e-9), 0.0), 1.0 - 1e-9)
    p <- 1.0 - q
    S_curr <- S_prev * p
    if (d <= 0 || q <= 1e-12) {
      areas[j] <- S_prev * L
      dA[j] <- 0.0
      vt[j] <- 0.0
    } else {
      u <- -log(p)
      areas[j] <- S_prev * L * (1.0 - p) / u
      dA[j] <- S_prev * L * ((1.0 - p) - p * u) / (u * u)
      vt[j] <- if (n_eff > d) d / (n_eff * (n_eff - d)) else 0.0
    }
    p_min <- max(0.0, n_end / max(n_end + d, 1e-9))
    p_max <- max(0.0, (n_start - d) / max(n_start, 1e-9))
    S_lo_curr <- S_lo_prev * p_min
    rmst_lo <- rmst_lo + S_lo_curr * L
    rmst_hi <- rmst_hi + S_hi_prev * L
    S_lo_prev <- S_lo_curr
    S_hi_prev <- S_hi_prev * p_max
    S_prev <- S_curr
  }

  var_rmst <- 0.0
  for (j in seq_len(K)) {
    tail_a <- if (j < K) sum(areas[(j + 1):K]) else 0.0
    G_j <- dA[j] + tail_a
    var_rmst <- var_rmst + (G_j^2) * vt[j]
  }
  list(rmst = sum(areas), var = max(0, var_rmst), rmst_lo = rmst_lo, rmst_hi = rmst_hi)
}

calc_delta_rmst_iv <- function(df, tau) {
  tids <- sort(unique(df$trial_id))
  elig <- c()
  for (tid in tids) {
    sub_t <- df[df$trial_id == tid, , drop = FALSE]
    k1 <- any(abs(sub_t$t_end[sub_t$arm == 1] - tau) <= 1e-6)
    k0 <- any(abs(sub_t$t_end[sub_t$arm == 0] - tau) <= 1e-6)
    if (k1 && k0) elig <- c(elig, tid)
  }
  if (length(elig) == 0) return(NULL)
  diffs <- c(); vars <- c(); b_los <- c(); b_his <- c()
  for (tid in elig) {
    sub_t <- df[df$trial_id == tid, , drop = FALSE]
    r1 <- calc_milestone_arm_rmst(sub_t[sub_t$arm == 1, ], tau)
    r0 <- calc_milestone_arm_rmst(sub_t[sub_t$arm == 0, ], tau)
    diffs <- c(diffs, r1$rmst - r0$rmst)
    vars  <- c(vars, max(r1$var + r0$var, 1e-12))
    b_los <- c(b_los, r1$rmst_lo - r0$rmst_hi)
    b_his <- c(b_his, r1$rmst_hi - r0$rmst_lo)
  }
  wts <- 1.0 / vars
  w_sum <- sum(wts)
  p_diff <- sum(wts * diffs) / w_sum
  p_se <- sqrt(1.0 / w_sum)
  p_lo <- sum(wts * b_los) / w_sum
  p_hi <- sum(wts * b_his) / w_sum
  z <- if (p_se > 0) p_diff / p_se else 0
  list(
    n_trials = length(elig),
    delta_rmst_mo = round(p_diff * 12, 2),
    ci_low_mo = round((p_diff - qnorm(0.975) * p_se) * 12, 2),
    ci_high_mo = round((p_diff + qnorm(0.975) * p_se) * 12, 2),
    bound_low_mo = round(p_lo * 12, 2),
    bound_high_mo = round(p_hi * 12, 2),
    se_yr = round(p_se, 5),
    p_value = 2 * (1 - pnorm(abs(z)))
  )
}

# Track specs matching master_results.json exactly
specs <- list(
  Track1_Cervical_1L = list(
    index = list(df = iv_idx[iv_idx$track == "Track1_Cervical_1L", ],
                 wins = list(c(0,2), c(2,7), c(2,5), c(5,7)), taus = c(2, 5, 7)),
    adjacent = list(df = iv_adj[iv_adj$track == "Track1_Cervical_1L", ],
                    wins = list(c(0,2), c(0,5), c(2,5), c(5,7), c(2,10)), taus = c(2, 5, 7, 10))
  ),
  Track2_Cervical_2L = list(
    index = list(df = iv_idx[iv_idx$track == "Track2_Cervical_2L", ],
                 wins = list(c(0,2), c(2,7), c(7,10)), taus = c(2, 7, 10)),
    adjacent = list(df = iv_adj[iv_adj$track == "Track2_Cervical_2L", ],
                    wins = list(c(0,2), c(2,5), c(5,10)), taus = c(2, 5, 7, 10))
  ),
  Track3_Lumbar = list(
    index = list(df = iv_idx[iv_idx$track == "Track3_Lumbar", ],
                 wins = list(c(0,2), c(2,5)), taus = c(2, 5)),
    adjacent = list(df = iv_adj[iv_adj$track == "Track3_Lumbar", ],
                    wins = list(c(0,5)), taus = c(5))
  )
)

r_surv <- list()
parity_rows <- list()
max_diff_hr <- 0
max_diff_cloglog <- 0
max_diff_rmst_mo <- 0
max_diff_bounds_mo <- 0
max_diff_rev_hr <- 0

for (tr in names(specs)) {
  r_surv[[tr]] <- list()
  for (ep_short in c("index", "adjacent")) {
    ep_py <- paste0(ep_short, "_reoperation")
    sp <- specs[[tr]][[ep_short]]
    df_ep <- sp$df
    ov <- fit_interval_hr(df_ep, "events")
    pw <- fit_piecewise_interval(df_ep, sp$wins)
    rmsts <- list()
    for (tau in sp$taus) {
      rmsts[[paste0(tau, "yr")]] <- calc_delta_rmst_iv(df_ep, tau)
    }
    r_surv[[tr]][[ep_py]] <- list(
      overall_interval_hr = ov,
      piecewise = pw,
      rmst_by_horizon = rmsts
    )

    py_ov <- py_master$module2_piecewise_survival[[tr]][[ep_py]]$overall_interval_hr
    d_hr <- abs(ov$hr - py_ov$hr)
    max_diff_hr <- max(max_diff_hr, d_hr)
    parity_rows[[length(parity_rows) + 1]] <- list(
      metric = paste(tr, ep_py, "overall_poisson_hr", sep = "::"),
      r_val = ov$hr, py_val = py_ov$hr, abs_diff = round(d_hr, 6)
    )
    if (!is.na(ov$cloglog_hr) && !is.null(py_ov$cloglog_hr)) {
      d_cl <- abs(ov$cloglog_hr - py_ov$cloglog_hr)
      max_diff_cloglog <- max(max_diff_cloglog, d_cl)
      parity_rows[[length(parity_rows) + 1]] <- list(
        metric = paste(tr, ep_py, "overall_cloglog_hr", sep = "::"),
        r_val = ov$cloglog_hr, py_val = py_ov$cloglog_hr, abs_diff = round(d_cl, 6)
      )
    }

    py_pws <- py_master$module2_piecewise_survival[[tr]][[ep_py]]$piecewise
    for (pitem in py_pws) {
      wlab <- pitem$window
      if (!is.null(pw[[wlab]])) {
        dw <- abs(pw[[wlab]]$hr - pitem$hr)
        max_diff_hr <- max(max_diff_hr, dw)
        parity_rows[[length(parity_rows) + 1]] <- list(
          metric = paste(tr, ep_py, "pw_poisson_hr", wlab, sep = "::"),
          r_val = pw[[wlab]]$hr, py_val = pitem$hr, abs_diff = round(dw, 6)
        )
      }
    }

    py_rmsts <- py_master$module2_piecewise_survival[[tr]][[ep_py]]$rmst_by_horizon
    for (tau_k in names(rmsts)) {
      if (!is.null(py_rmsts[[tau_k]]) && !is.null(rmsts[[tau_k]])) {
        dm <- abs(rmsts[[tau_k]]$delta_rmst_mo - py_rmsts[[tau_k]]$delta_rmst_mo)
        max_diff_rmst_mo <- max(max_diff_rmst_mo, dm)
        parity_rows[[length(parity_rows) + 1]] <- list(
          metric = paste(tr, ep_py, "delta_rmst_mo", tau_k, sep = "::"),
          r_val = rmsts[[tau_k]]$delta_rmst_mo, py_val = py_rmsts[[tau_k]]$delta_rmst_mo, abs_diff = round(dm, 6)
        )
        db1 <- abs(rmsts[[tau_k]]$bound_low_mo - py_rmsts[[tau_k]]$deterministic_interval_bounds_mo[[1]])
        db2 <- abs(rmsts[[tau_k]]$bound_high_mo - py_rmsts[[tau_k]]$deterministic_interval_bounds_mo[[2]])
        max_diff_bounds_mo <- max(max_diff_bounds_mo, db1, db2)
      }
    }
  }
}

# 4. Reverse-Attrition Interval Poisson HR
r_rev <- list()
for (tr in c("Track1_Cervical_1L", "Track2_Cervical_2L", "Track3_Lumbar")) {
  df_t <- iv_idx[iv_idx$track == tr, ]
  rv <- fit_interval_hr(df_t, "censored")
  r_rev[[tr]] <- rv
  py_rv <- py_master$module3_attrition_and_tipping_point$reverse_km_by_track[[tr]]
  dr <- abs(rv$hr - py_rv$reverse_attrition_hr_tda_vs_ctl)
  max_diff_rev_hr <- max(max_diff_rev_hr, dr)
  parity_rows[[length(parity_rows) + 1]] <- list(
    metric = paste(tr, "reverse_attrition_hr", sep = "::"),
    r_val = rv$hr, py_val = py_rv$reverse_attrition_hr_tda_vs_ctl, abs_diff = round(dr, 6)
  )
}

# 5. Sensitivity: Track 1 + External Unapproved DISCOVER 1L & Blinded NORCAT
df_t1_ext <- rbind(
  iv_idx[iv_idx$track == "Track1_Cervical_1L", ],
  iv_ext[iv_ext$trial_id %in% c("DISCOVER_1L_Unappr", "NORCAT_1L_Blinded"), ]
)
r_ext <- fit_interval_hr(df_t1_ext, "events")
py_ext_hr <- py_master$module2_sensitivities$external_unapproved_and_blinded_track1$overall_interval_hr$hr
d_ext <- abs(r_ext$hr - py_ext_hr)
max_diff_hr <- max(max_diff_hr, d_ext)
parity_rows[[length(parity_rows) + 1]] <- list(
  metric = "Track1_plus_DISCOVER_NORCAT::overall_poisson_hr",
  r_val = r_ext$hr, py_val = py_ext_hr, abs_diff = round(d_ext, 6)
)

# 6. Sensitivity: Biomechanical design class interaction LRT in Track 1
df_t1 <- iv_idx[iv_idx$track == "Track1_Cervical_1L", ]
df_t1$stratum <- paste(df_t1$trial_id, sprintf("%.6f", df_t1$t_start), sprintf("%.6f", df_t1$t_end), sep = "__")
st_ev <- tapply(df_t1$events, df_t1$stratum, sum)
df_t1 <- df_t1[df_t1$stratum %in% names(st_ev)[st_ev > 0], ]
df_t1$stratum_f <- factor(df_t1$stratum)
df_t1$design_f <- factor(df_t1$design_class)
f0 <- suppressWarnings(glm(events ~ arm + stratum_f - 1 + offset(log(person_years)), data = df_t1, family = poisson()))
f1 <- suppressWarnings(glm(events ~ arm:design_f + stratum_f - 1 + offset(log(person_years)), data = df_t1, family = poisson()))
lrt_chi2 <- max(0, 2 * (as.numeric(logLik(f1)) - as.numeric(logLik(f0))))
lrt_p <- pchisq(lrt_chi2, df = 2, lower.tail = FALSE)
py_lrt_p <- py_master$module2_sensitivities$biomechanical_design_subgroups_track1$interaction_p_value

# 7. MAUDE active-comparator crude ROR & year-stratified Mantel-Haenszel ROR cross-check
calc_ror <- function(a, b, c, d) {
  ror <- (a * d) / (b * c)
  se <- sqrt(1/a + 1/b + 1/c + 1/d)
  ci_lo <- exp(log(ror) - qnorm(0.975) * se)
  ci_hi <- exp(log(ror) + qnorm(0.975) * se)
  ft <- fisher.test(matrix(c(a, b, c, d), nrow = 2, byrow = TRUE))
  list(a=a, b=b, c=c, d=d, ror=round(ror, 2), ci_low=round(ci_lo, 2), ci_high=round(ci_hi, 2), p_fisher=ft$p.value)
}

cerv <- maude_df[maude_df$anatomy == "Cervical", ]
cerv$is_lit_b    <- tolower(as.character(cerv$is_literature)) == "true"
cerv$is_cons_b   <- tolower(as.character(cerv$is_consumer_only)) == "true"
cerv$f_osteo_b   <- tolower(as.character(cerv$f_osteo_code)) == "true"
cerv$osteo_any_b <- tolower(as.character(cerv$osteo_any)) == "true"
cerv$f_inf_b     <- tolower(as.character(cerv$f_inf_code)) == "true"
cerv$n_rev_b     <- tolower(as.character(cerv$n_rev)) == "true"
cerv$mig_any_b   <- tolower(as.character(cerv$mig_any)) == "true"
cerv$is_pc_var_b <- tolower(as.character(cerv$is_prodiscc_variant)) == "true"
cerv_nolit <- cerv[!cerv$is_lit_b & !cerv$is_cons_b, ]

hc_rct <- cerv[cerv$pathway %in% c("Historical_Control_PMA", "Concurrent_RCT_PMA"), ]
hc_rct_nl <- cerv_nolit[cerv_nolit$pathway %in% c("Historical_Control_PMA", "Concurrent_RCT_PMA"), ]

ror_check <- function(frame, mask, col) {
  a <- sum(frame[[col]][mask])
  b <- sum(!frame[[col]][mask])
  c <- sum(frame[[col]][!mask])
  d <- sum(!frame[[col]][!mask])
  calc_ror(a, b, c, d)
}

r_maude <- list(
  HistControl_vs_ConcurrentRCT_cervical_fda_osteolysis = ror_check(hc_rct, hc_rct$pathway == "Historical_Control_PMA", "f_osteo_b"),
  HistControl_vs_ConcurrentRCT_cervical_fda_osteolysis_nonlit = ror_check(hc_rct_nl, hc_rct_nl$pathway == "Historical_Control_PMA", "f_osteo_b"),
  M6C_vs_other_cervical_fda_osteolysis = ror_check(cerv, cerv$device == "M6-C", "f_osteo_b"),
  Simplify_vs_other_cervical_fda_osteolysis = ror_check(cerv, cerv$device == "Simplify", "f_osteo_b"),
  MobiC_vs_other_cervical_migration = ror_check(cerv, cerv$device == "Mobi-C", "mig_any_b")
)

max_diff_ror <- 0
for (k in names(r_maude)) {
  py_r <- py_master$module5_maude_and_recalls$within_cervical_signals[[k]]$ror
  dr <- abs(r_maude[[k]]$ror - py_r)
  max_diff_ror <- max(max_diff_ror, dr)
  parity_rows[[length(parity_rows) + 1]] <- list(
    metric = paste("MAUDE_ROR", k, sep = "::"),
    r_val = r_maude[[k]]$ror, py_val = py_r, abs_diff = round(dr, 6)
  )
}

mh_check <- function(frame, col) {
  sub <- frame[!is.na(frame$year), ]
  exp_v <- sub$pathway == "Historical_Control_PMA"
  out_v <- sub[[col]]
  yrs <- sort(unique(sub$year))
  keep_yrs <- yrs[sapply(yrs, function(y) {
    m <- sub$year == y
    sum(exp_v[m]) > 0 && sum(!exp_v[m]) > 0
  })]
  sub2 <- sub[sub$year %in% keep_yrs, ]
  exp2 <- factor(sub2$pathway == "Historical_Control_PMA", levels = c(TRUE, FALSE))
  out2 <- factor(sub2[[col]], levels = c(TRUE, FALSE))
  tab <- table(exp2, out2, sub2$year)
  mt <- mantelhaen.test(tab, correct = FALSE)
  list(
    mh_ror = round(unname(mt$estimate), 2),
    ci_low = round(mt$conf.int[1], 2),
    ci_high = round(mt$conf.int[2], 2),
    n_strata = length(keep_yrs),
    p_value = mt$p.value
  )
}

r_maude_mh <- list(
  hist_vs_concurrent_fda_osteolysis = mh_check(hc_rct, "f_osteo_b"),
  hist_vs_concurrent_osteo_any = mh_check(hc_rct, "osteo_any_b"),
  hist_vs_concurrent_infection_negative_control = mh_check(hc_rct, "f_inf_b"),
  hist_vs_concurrent_explant = mh_check(hc_rct, "n_rev_b"),
  hist_vs_concurrent_fda_osteolysis_nonlit = mh_check(hc_rct_nl, "f_osteo_b"),
  leave_out_M6C_fda_osteolysis = mh_check(hc_rct[hc_rct$device != "M6-C", ], "f_osteo_b"),
  leave_out_Simplify_fda_osteolysis = mh_check(hc_rct[hc_rct$device != "Simplify", ], "f_osteo_b"),
  leave_out_Synergy_fda_osteolysis = mh_check(hc_rct[hc_rct$device != "Synergy Disc", ], "f_osteo_b"),
  excl_prodiscc_skvivo_fda_osteolysis = mh_check(hc_rct[!hc_rct$is_pc_var_b, ], "f_osteo_b"),
  excl_all_prodiscc_fda_osteolysis = mh_check(hc_rct[hc_rct$device != "ProDisc-C", ], "f_osteo_b")
)

for (k in names(r_maude_mh)) {
  py_mh <- py_master$module5_maude_and_recalls$year_stratified_and_sensitivity[[k]]$mh_ror
  dr <- abs(r_maude_mh[[k]]$mh_ror - py_mh)
  max_diff_ror <- max(max_diff_ror, dr)
  parity_rows[[length(parity_rows) + 1]] <- list(
    metric = paste("MAUDE_MH_ROR", k, sep = "::"),
    r_val = r_maude_mh[[k]]$mh_ror, py_val = py_mh, abs_diff = round(dr, 6)
  )
}

all_ok <- (max_diff_hr <= 0.001) && (max_diff_cloglog <= 0.001) &&
          (max_diff_rmst_mo <= 0.01) && (max_diff_bounds_mo <= 0.01) &&
          (max_diff_rev_hr <= 0.001) && (max_diff_ror <= 0.01)

out_obj <- list(
  r_version = R.version.string,
  estimator_framework = "milestone_anchored_interval_censored_poisson_and_cloglog",
  parity_summary = list(
    n_metrics_compared = length(parity_rows),
    max_abs_diff_poisson_hr = round(max_diff_hr, 6),
    max_abs_diff_cloglog_hr = round(max_diff_cloglog, 6),
    max_abs_diff_rmst_mo = round(max_diff_rmst_mo, 6),
    max_abs_diff_deterministic_bounds_mo = round(max_diff_bounds_mo, 6),
    max_abs_diff_reverse_attrition_hr = round(max_diff_rev_hr, 6),
    max_abs_diff_maude_ror = round(max_diff_ror, 6),
    all_parity_passed = all_ok
  ),
  period_interaction_lrt = list(
    Track1_index = r_surv$Track1_Cervical_1L$index_reoperation$overall_interval_hr$period_interaction_p,
    Track1_adjacent = r_surv$Track1_Cervical_1L$adjacent_reoperation$overall_interval_hr$period_interaction_p,
    Track2_index = r_surv$Track2_Cervical_2L$index_reoperation$overall_interval_hr$period_interaction_p,
    Track2_adjacent = r_surv$Track2_Cervical_2L$adjacent_reoperation$overall_interval_hr$period_interaction_p,
    Track3_index = r_surv$Track3_Lumbar$index_reoperation$overall_interval_hr$period_interaction_p
  ),
  r_survival_results = r_surv,
  r_reverse_attrition = r_rev,
  r_external_sensitivity = r_ext,
  r_design_interaction_lrt = list(chi2 = round(lrt_chi2, 4), p_value = lrt_p, py_p_value = py_lrt_p),
  r_maude_ror_crosscheck = r_maude,
  r_maude_mh_crosscheck = r_maude_mh,
  parity_table = parity_rows
)

write_json(out_obj, file.path(res_dir, "r_crosscheck_results.json"), pretty = TRUE, auto_unbox = TRUE, digits = 6)

sink(file.path(ver_dir, "r_session_info.txt"))
cat("=== R Session Info (Article 28 / O07 - Milestone-Anchored Engine) ===\n")
print(sessionInfo())
sink()

cat("=== R CROSS-CHECK COMPLETE (MILESTONE-ANCHORED ENGINE) ===\n")
cat(sprintf("Metrics compared: %d\n", length(parity_rows)))
cat(sprintf("Max |diff| Poisson HR: %.6f\n", max_diff_hr))
cat(sprintf("Max |diff| CLogLog HR: %.6f\n", max_diff_cloglog))
cat(sprintf("Max |diff| Delta-RMST (mo): %.6f\n", max_diff_rmst_mo))
cat(sprintf("Max |diff| Det. Bounds (mo): %.6f\n", max_diff_bounds_mo))
cat(sprintf("Max |diff| Reverse-Attrition HR: %.6f\n", max_diff_rev_hr))
cat(sprintf("Max |diff| MAUDE ROR/MH: %.6f\n", max_diff_ror))
cat(sprintf("Design interaction LRT: chi2=%.4f, P=%.4f (Py=%.4f)\n", lrt_chi2, lrt_p, py_lrt_p))
cat(sprintf("ALL PARITY PASSED: %s\n", all_ok))
cat("\n=== EARLY (0-2yr) VS LATE (>2yr) PERIOD INTERACTION LRT ===\n")
for (k in names(out_obj$period_interaction_lrt)) {
  cat(sprintf("  %-18s P=%.4f\n", k, out_obj$period_interaction_lrt[[k]]))
}
if (!all_ok) quit(status = 1)
