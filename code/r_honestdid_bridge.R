#!/usr/bin/env Rscript
# Official Rambachan & Roth (2023) HonestDiD R Bridge (V2.3 Amended)
# Calls official CRAN HonestDiD::createSensitivityResults_relativeMagnitudes (method = "C-LF")
# and HonestDiD::createSensitivityResults (method = "FLCI") using the exact full joint
# pre+post covariance matrix, preserving consecutive event-time spacing (including ell = 0
# with l_vec[0] = 0 and retaining post-target nuisance horizons at weight 0 in balanced contrasts).
# V2.3 Amendment: explicitly passes & logs grid.lb, grid.ub, gridPoints, and captures all R warnings
# so grid-boundary-censored intervals are flagged as grid_censored_unresolved rather than ok.

user_lib <- Sys.getenv("R_LIBS_USER")
if (nzchar(user_lib) && dir.exists(user_lib)) {
  .libPaths(c(user_lib, .libPaths()))
}

suppressPackageStartupMessages({
  library(jsonlite)
  library(HonestDiD)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript r_honestdid_bridge.R <input.json> <output.json>")
}
inp <- fromJSON(args[1], simplifyVector = TRUE)

betahat <- as.numeric(inp$betahat)
sigma <- as.matrix(inp$sigma)
numPre <- as.integer(inp$numPrePeriods)
numPost <- as.integer(inp$numPostPeriods)
l_vec <- as.numeric(inp$l_vec)
alpha <- as.numeric(inp$alpha)
mbar_vec <- as.numeric(inp$Mbarvec)
m_sd_vec <- as.numeric(inp$Mvec)
method_rm <- if (!is.null(inp$method_rm)) as.character(inp$method_rm) else "C-LF"
method_sd <- if (!is.null(inp$method_sd)) as.character(inp$method_sd) else "FLCI"
grid_points <- if (!is.null(inp$gridPoints)) as.integer(inp$gridPoints) else 1000L
grid_se_mult <- if (!is.null(inp$grid_se_mult)) as.numeric(inp$grid_se_mult) else 20.0

# Enforce exact symmetry on sigma (guards against 1e-16 floating-point asymmetry)
sigma <- 0.5 * (sigma + t(sigma))

# Compute exact target SE and explicit search-grid limits (default HonestDiD uses +/- 20*SE)
post_idx <- (numPre + 1L):(numPre + numPost)
sigma_post <- sigma[post_idx, post_idx, drop = FALSE]
se_target <- sqrt(max(as.numeric(t(l_vec) %*% sigma_post %*% l_vec), 1e-18))
grid_lb <- if (!is.null(inp$grid_lb)) as.numeric(inp$grid_lb) else (-grid_se_mult * se_target)
grid_ub <- if (!is.null(inp$grid_ub)) as.numeric(inp$grid_ub) else (grid_se_mult * se_target)
grid_step <- (grid_ub - grid_lb) / max(grid_points - 1L, 1L)

out <- list(
  r_version = R.version.string,
  honestdid_version = as.character(packageVersion("HonestDiD")),
  solver_versions = list(
    Rglpk = as.character(packageVersion("Rglpk")),
    CVXR = as.character(packageVersion("CVXR")),
    TruncatedNormal = as.character(packageVersion("TruncatedNormal")),
    highs = as.character(packageVersion("highs")),
    clarabel = as.character(packageVersion("clarabel")),
    lpSolveAPI = as.character(packageVersion("lpSolveAPI"))
  ),
  session_platform = R.version$platform,
  session_info_text = paste(capture.output(sessionInfo()), collapse = "\n"),
  method_rm = method_rm,
  method_sd = method_sd,
  numPrePeriods = numPre,
  numPostPeriods = numPost,
  l_vec = l_vec,
  alpha = alpha,
  se_target = se_target,
  grid_points = grid_points,
  grid_lb = grid_lb,
  grid_ub = grid_ub,
  grid_step = grid_step,
  rm_warnings = I(character(0)),
  sd_warnings = I(character(0))
)

# 1. Official Delta^RM(Mbar) (defaults to C-LF; explicit grid.lb/grid.ub + warning capture)
if (length(mbar_vec) > 0 && numPre >= 1 && numPost >= 1) {
  rm_warns <- character(0)
  rm_df <- tryCatch(
    withCallingHandlers(
      HonestDiD::createSensitivityResults_relativeMagnitudes(
        betahat = betahat,
        sigma = sigma,
        numPrePeriods = numPre,
        numPostPeriods = numPost,
        l_vec = l_vec,
        Mbarvec = mbar_vec,
        method = method_rm,
        alpha = alpha,
        gridPoints = grid_points,
        grid.lb = grid_lb,
        grid.ub = grid_ub
      ),
      warning = function(w) {
        rm_warns <<- c(rm_warns, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    ),
    error = function(e) {
      out$rm_error <<- conditionMessage(e)
      NULL
    }
  )
  out$rm_warnings <- I(unique(rm_warns))
  if (!is.null(rm_df)) {
    out$rm_results <- data.frame(
      Mbar = as.numeric(rm_df$Mbar),
      lb = as.numeric(rm_df$lb),
      ub = as.numeric(rm_df$ub),
      method = as.character(rm_df$method),
      Delta = as.character(rm_df$Delta),
      stringsAsFactors = FALSE
    )
  }
}

# 2. Official Delta^SD(M) (defaults to optimal FLCI; warning capture)
if (length(m_sd_vec) > 0 && numPre >= 1 && numPost >= 1) {
  sd_warns <- character(0)
  sd_df <- tryCatch(
    withCallingHandlers(
      HonestDiD::createSensitivityResults(
        betahat = betahat,
        sigma = sigma,
        numPrePeriods = numPre,
        numPostPeriods = numPost,
        l_vec = l_vec,
        Mvec = m_sd_vec,
        method = method_sd,
        alpha = alpha
      ),
      warning = function(w) {
        sd_warns <<- c(sd_warns, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    ),
    error = function(e) {
      out$sd_error <<- conditionMessage(e)
      NULL
    }
  )
  out$sd_warnings <- I(unique(sd_warns))
  if (!is.null(sd_df)) {
    out$sd_results <- data.frame(
      M = as.numeric(sd_df$M),
      lb = as.numeric(sd_df$lb),
      ub = as.numeric(sd_df$ub),
      method = as.character(sd_df$method),
      Delta = as.character(sd_df$Delta),
      stringsAsFactors = FALSE
    )
  }
}

write_json(out, args[2], auto_unbox = TRUE, digits = 12, pretty = TRUE, na = "null")
