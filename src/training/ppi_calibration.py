"""Prediction-Powered Inference (PPI) calibration estimators for SBi-FAGAT Gate 2.

Implements asymptotically valid confidence intervals and bias-corrected point estimates
following Angelopoulos et al. (Science, 2023; PPI++ NeurIPS 2023) for:
  1. Mean / prevalence estimation (`ppi_mean_ci`) combining gold human labels `Y_gold`
     on a small audited sample `(n)` with imperfect ML teacher predictions `f_gold` and
     a large unlabeled pool `f_unlabeled` `(N)`.
  2. OLS slope/mean calibration (`ppi_ols_slope_ci`) for continuous downstream proxies
     such as thread polarization `y_polar` anchored on audited Likert tree grades.
  3. End-to-end stance + tree-level audit wrapper (`ppi_evaluate_stance_and_tree_audit`).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import norm


def _z_crit(alpha: float) -> float:
    a = min(0.5, max(1e-6, float(alpha)))
    return float(norm.ppf(1.0 - a / 2.0))


def _as_1d_float(arr: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values")
    return out


def ppi_mean_ci(
    y_gold: Sequence[float] | np.ndarray,
    f_gold: Sequence[float] | np.ndarray,
    f_unlabeled: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
    power_tune: bool = True,
    weights_gold: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute power-tuned Prediction-Powered Inference CI for a population mean.

    Estimator:
      theta_PPI(lam) = lam * mean(f_unlabeled) + mean_w(Y_gold - lam * f_gold)
    where optimal power-tuning scalar (PPI++) is:
      lam* = clip(Cov(Y_gold, f_gold) / ((1 + n/N) * Var(f_gold)), 0, 1).
    When `Y_gold` and `f_gold` have zero or negative correlation, `lam* -> 0`,
    reducing safely to the classical unbiased human-only estimate without harm.
    """
    y = _as_1d_float(y_gold, "y_gold")
    fg = _as_1d_float(f_gold, "f_gold")
    fu = _as_1d_float(f_unlabeled, "f_unlabeled")
    if y.size != fg.size:
        raise ValueError(f"y_gold ({y.size}) and f_gold ({fg.size}) must match in length")
    n = int(y.size)
    big_n = int(fu.size)
    if n < 2:
        raise ValueError("ppi_mean_ci requires at least 2 gold-labeled observations")
    if big_n < 1:
        raise ValueError("ppi_mean_ci requires at least 1 unlabeled prediction")

    if weights_gold is not None:
        w = _as_1d_float(weights_gold, "weights_gold")
        if w.size != n:
            raise ValueError("weights_gold length must match y_gold")
        if np.any(w <= 0):
            raise ValueError("weights_gold must be strictly positive")
        w = w / float(np.sum(w))
        y_mean = float(np.sum(w * y))
        fg_mean = float(np.sum(w * fg))
        var_y = float(np.sum(w * (y - y_mean) ** 2)) * (float(n) / max(1.0, float(n - 1)))
        var_fg = float(np.sum(w * (fg - fg_mean) ** 2)) * (float(n) / max(1.0, float(n - 1)))
        cov_yf = float(np.sum(w * (y - y_mean) * (fg - fg_mean))) * (float(n) / max(1.0, float(n - 1)))
        n_eff = float(1.0 / np.sum(w**2))
    else:
        w = None
        y_mean = float(np.mean(y))
        fg_mean = float(np.mean(fg))
        var_y = float(np.var(y, ddof=1))
        var_fg = float(np.var(fg, ddof=1))
        cov_yf = float(np.sum((y - y_mean) * (fg - fg_mean)) / max(1, n - 1))
        n_eff = float(n)

    fu_mean = float(np.mean(fu))
    var_fu = float(np.var(fu, ddof=1)) if big_n >= 2 else 0.0

    if power_tune:
        if var_fg > 1e-12:
            lam = cov_yf / ((1.0 + float(n_eff) / float(big_n)) * var_fg)
            lam = float(min(1.0, max(0.0, lam)))
        else:
            lam = 0.0
    else:
        lam = 1.0

    rectifier = y - lam * fg
    rect_mean = float(np.sum(w * rectifier)) if w is not None else float(np.mean(rectifier))
    if w is not None:
        var_rect = float(np.sum(w * (rectifier - rect_mean) ** 2)) * (float(n) / max(1.0, float(n - 1)))
    else:
        var_rect = float(np.var(rectifier, ddof=1))

    theta_ppi = lam * fu_mean + rect_mean
    se_ppi = math.sqrt(max(0.0, (lam**2) * var_fu / float(big_n) + var_rect / max(1.0, n_eff)))
    se_classical = math.sqrt(max(0.0, var_y / max(1.0, n_eff)))
    z = _z_crit(alpha)

    ci_ppi = [float(theta_ppi - z * se_ppi), float(theta_ppi + z * se_ppi)]
    ci_classical = [float(y_mean - z * se_classical), float(y_mean + z * se_classical)]
    width_ppi = 2.0 * z * se_ppi
    width_classical = 2.0 * z * se_classical
    width_reduction = (
        float((width_classical - width_ppi) / width_classical)
        if width_classical > 1e-12
        else 0.0
    )
    eff_sample_mult = (
        float((se_classical / se_ppi) ** 2) if se_ppi > 1e-12 else 1.0
    )
    corr = cov_yf / math.sqrt(max(1e-15, var_y * var_fg)) if (var_y > 1e-12 and var_fg > 1e-12) else 0.0

    return {
        "n_gold": n,
        "n_unlabeled": big_n,
        "alpha": float(alpha),
        "lambda_power": float(lam),
        "gold_teacher_corr": float(corr),
        "classical_mean": float(y_mean),
        "classical_se": float(se_classical),
        "classical_ci": ci_classical,
        "naive_ml_mean": float(fu_mean),
        "naive_bias_estimate": float(fg_mean - y_mean),
        "ppi_mean": float(theta_ppi),
        "ppi_se": float(se_ppi),
        "ppi_ci": ci_ppi,
        "ci_width_classical": float(width_classical),
        "ci_width_ppi": float(width_ppi),
        "ci_width_reduction_ratio": float(width_reduction),
        "effective_sample_multiplier": float(eff_sample_mult),
    }


def ppi_ols_slope_ci(
    x_gold: Sequence[float] | np.ndarray,
    y_gold: Sequence[float] | np.ndarray,
    f_gold: Sequence[float] | np.ndarray,
    x_unlabeled: Sequence[float] | np.ndarray,
    f_unlabeled: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
    power_tune: bool = True,
) -> dict[str, Any]:
    """Compute PPI bias-corrected univariate OLS slope of `y ~ 1 + x` via proxy `f`."""
    xg = _as_1d_float(x_gold, "x_gold")
    yg = _as_1d_float(y_gold, "y_gold")
    fg = _as_1d_float(f_gold, "f_gold")
    xu = _as_1d_float(x_unlabeled, "x_unlabeled")
    fu = _as_1d_float(f_unlabeled, "f_unlabeled")
    if not (xg.size == yg.size == fg.size):
        raise ValueError("x_gold, y_gold, and f_gold must have equal length")
    if xu.size != fu.size:
        raise ValueError("x_unlabeled and f_unlabeled must have equal length")
    n = int(xg.size)
    big_n = int(xu.size)
    if n < 3 or big_n < 3:
        raise ValueError("ppi_ols_slope_ci requires >= 3 gold and >= 3 unlabeled points")

    def _fit_slope(x_v: np.ndarray, t_v: np.ndarray) -> tuple[float, float, np.ndarray]:
        xm = float(np.mean(x_v))
        tm = float(np.mean(t_v))
        dx = x_v - xm
        denom = float(np.sum(dx * dx))
        if denom <= 1e-12:
            return 0.0, tm, np.zeros_like(t_v)
        slope = float(np.sum(dx * (t_v - tm)) / denom)
        intercept = tm - slope * xm
        res = t_v - (intercept + slope * x_v)
        # Influence function for slope: dx * res / (E[dx^2])
        infl = dx * res / (denom / float(x_v.size))
        return slope, intercept, infl

    slope_y, _, infl_y = _fit_slope(xg, yg)
    slope_fg, _, infl_fg = _fit_slope(xg, fg)
    slope_fu, _, infl_fu = _fit_slope(xu, fu)

    var_iy = float(np.var(infl_y, ddof=1))
    var_ifg = float(np.var(infl_fg, ddof=1))
    cov_iy_ifg = float(
        np.sum((infl_y - float(np.mean(infl_y))) * (infl_fg - float(np.mean(infl_fg)))) / max(1, n - 1)
    )
    if power_tune and var_ifg > 1e-12:
        lam = float(min(1.0, max(0.0, cov_iy_ifg / ((1.0 + float(n) / float(big_n)) * var_ifg))))
    else:
        lam = 1.0 if not power_tune else 0.0

    slope_ppi = lam * slope_fu + (slope_y - lam * slope_fg)
    rect_infl = infl_y - lam * infl_fg
    var_rect = float(np.var(rect_infl, ddof=1))
    var_fu = float(np.var(infl_fu, ddof=1))

    se_classical = math.sqrt(max(0.0, var_iy / float(n)))
    se_ppi = math.sqrt(max(0.0, (lam**2) * var_fu / float(big_n) + var_rect / float(n)))
    z = _z_crit(alpha)
    return {
        "n_gold": n,
        "n_unlabeled": big_n,
        "alpha": float(alpha),
        "lambda_power": float(lam),
        "classical_slope": float(slope_y),
        "classical_se": float(se_classical),
        "classical_ci": [float(slope_y - z * se_classical), float(slope_y + z * se_classical)],
        "naive_ml_slope": float(slope_fu),
        "ppi_slope": float(slope_ppi),
        "ppi_se": float(se_ppi),
        "ppi_ci": [float(slope_ppi - z * se_ppi), float(slope_ppi + z * se_ppi)],
        "ci_width_reduction_ratio": float(max(0.0, (se_classical - se_ppi) / se_classical)) if se_classical > 1e-12 else 0.0,
    }


def ppi_evaluate_stance_and_tree_audit(
    *,
    pair_gold_s: Sequence[float] | np.ndarray,
    pair_pred_s: Sequence[float] | np.ndarray,
    pair_unlabeled_s: Sequence[float] | np.ndarray,
    pair_weights: Sequence[float] | np.ndarray | None = None,
    tree_gold_polar_norm: Sequence[float] | np.ndarray | None = None,
    tree_pred_polar: Sequence[float] | np.ndarray | None = None,
    tree_unlabeled_polar: Sequence[float] | np.ndarray | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run PPI calibration for pair-level stance prevalence & tree-level polarization mean."""
    y_s = _as_1d_float(pair_gold_s, "pair_gold_s")
    f_s = _as_1d_float(pair_pred_s, "pair_pred_s")
    u_s = _as_1d_float(pair_unlabeled_s, "pair_unlabeled_s")

    out: dict[str, Any] = {
        "pair_mean_stance": ppi_mean_ci(
            y_s, f_s, u_s, alpha=alpha, weights_gold=pair_weights
        ),
        "pair_support_rate": ppi_mean_ci(
            (y_s >= 0.1).astype(np.float64),
            (f_s >= 0.1).astype(np.float64),
            (u_s >= 0.1).astype(np.float64),
            alpha=alpha,
            weights_gold=pair_weights,
        ),
        "pair_oppose_rate": ppi_mean_ci(
            (y_s <= -0.1).astype(np.float64),
            (f_s <= -0.1).astype(np.float64),
            (u_s <= -0.1).astype(np.float64),
            alpha=alpha,
            weights_gold=pair_weights,
        ),
    }
    if (
        tree_gold_polar_norm is not None
        and tree_pred_polar is not None
        and tree_unlabeled_polar is not None
        and len(tree_gold_polar_norm) >= 2
        and len(tree_unlabeled_polar) >= 1
    ):
        out["tree_mean_polarization"] = ppi_mean_ci(
            tree_gold_polar_norm,
            tree_pred_polar,
            tree_unlabeled_polar,
            alpha=alpha,
        )
    return out
