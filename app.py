"""Standalone Shiny for Python deployment app for the DGHN Probability Model."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from shiny import App, Inputs, Outputs, Session, reactive, render, ui


TAU_MEDIAN = float(special.ndtri(0.75))  # Phi^{-1}(3/4) ~= 0.67448975

# Weevil eggs laid per bean dataset (Kulasekera & Tonkyn, 1992; Table 2 in Gallardo et al., 2020)
WEEVIL_EGGS_COUNTS = {0: 5, 1: 68, 2: 88, 3: 32}
WEEVIL_EGGS_SAMPLE = np.repeat(
    list(WEEVIL_EGGS_COUNTS.keys()), list(WEEVIL_EGGS_COUNTS.values())
)


def validate_params(sigma: float, beta: float) -> tuple[float, float]:
    """Validate DGHN parameters sigma > 0 and beta > 0."""
    try:
        s = float(sigma)
        b = float(beta)
    except (TypeError, ValueError) as exc:
        raise ValueError("Parameters sigma and beta must be finite real numbers.") from exc
    if not (np.isfinite(s) and s > 0.0):
        raise ValueError(f"Scale parameter sigma must be strictly positive and finite; got {sigma}.")
    if not (np.isfinite(b) and b > 0.0):
        raise ValueError(f"Shape parameter beta must be strictly positive and finite; got {beta}.")
    return s, b


def _as_int_array(k: int | Iterable[int] | np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(k)
    is_scalar = arr.ndim == 0
    return arr, is_scalar


def _is_nonneg_integer(arr: np.ndarray) -> np.ndarray:
    return np.isfinite(arr) & (arr >= 0) & (np.floor(arr) == arr)


def _scaled_power(x: np.ndarray, sigma: float, beta: float) -> np.ndarray:
    """Compute (x / sigma) ** beta safely for non-negative x."""
    ratio = np.asarray(x, dtype=float) / sigma
    with np.errstate(over="ignore", invalid="ignore"):
        return np.where(ratio <= 0.0, 0.0, np.power(ratio, beta))


def log_pmf(
    k: int | Iterable[int] | np.ndarray, sigma: float, beta: float
) -> float | np.ndarray:
    """Natural logarithm of the DGHN probability mass function log P(X = k).

    Uses log_ndtr and erf in different numerical regimes to avoid catastrophic
    cancellation in the far right tail or near k = 0.
    """
    sigma, beta = validate_params(sigma, beta)
    arr, is_scalar = _as_int_array(k)
    arr_f = np.asarray(arr, dtype=float)
    valid = _is_nonneg_integer(arr_f)

    out = np.full(arr_f.shape, -np.inf, dtype=float)
    if np.any(valid):
        kv = arr_f[valid]
        z1 = _scaled_power(kv, sigma, beta)
        z2 = _scaled_power(kv + 1.0, sigma, beta)

        res = np.full(kv.shape, -np.inf, dtype=float)
        # k = 0: 2 * (Phi(z2) - 0.5) = erf(z2 / sqrt(2))
        is_zero = kv == 0
        if np.any(is_zero):
            z2_0 = z2[is_zero]
            small_0 = z2_0 < 1.0
            vals_0 = np.empty_like(z2_0)
            if np.any(small_0):
                vals_0[small_0] = np.log(special.erf(z2_0[small_0] / np.sqrt(2.0)))
            if np.any(~small_0):
                log_sf = special.log_ndtr(-z2_0[~small_0])
                vals_0[~small_0] = np.log(2.0) + np.log(-special.expm1(np.log(2.0) + log_sf))
            res[is_zero] = vals_0

        # k >= 1: 2 * (Phi(-z1) - Phi(-z2))
        pos = ~is_zero
        if np.any(pos):
            log_s1 = special.log_ndtr(-z1[pos])
            log_s2 = special.log_ndtr(-z2[pos])
            diff = log_s2 - log_s1  # <= 0
            # log(exp(log_s1) - exp(log_s2)) = log_s1 + log(-expm1(diff))
            with np.errstate(divide="ignore"):
                log_diff = np.where(diff < 0.0, log_s1 + np.log(-special.expm1(diff)), -np.inf)
            res[pos] = np.log(2.0) + log_diff

        out[valid] = res

    return float(out) if is_scalar else out


def pmf(
    k: int | Iterable[int] | np.ndarray, sigma: float, beta: float
) -> float | np.ndarray:
    """Probability mass function p(k; sigma, beta) = 2{Phi_psi((k+1)^beta) - Phi_psi(k^beta)}."""
    sigma, beta = validate_params(sigma, beta)
    arr, is_scalar = _as_int_array(k)
    arr_f = np.asarray(arr, dtype=float)
    valid = _is_nonneg_integer(arr_f)

    out = np.zeros(arr_f.shape, dtype=float)
    if np.any(valid):
        kv = arr_f[valid]
        z1 = _scaled_power(kv, sigma, beta)
        z2 = _scaled_power(kv + 1.0, sigma, beta)

        # Direct evaluation where safe, log-space in far tail
        in_tail = z1 > 5.0
        vals = np.zeros_like(kv, dtype=float)
        if np.any(~in_tail):
            z1_m = z1[~in_tail]
            z2_m = z2[~in_tail]
            is_zero = kv[~in_tail] == 0
            vals_m = np.empty_like(z1_m)
            if np.any(is_zero):
                vals_m[is_zero] = special.erf(z2_m[is_zero] / np.sqrt(2.0))
            if np.any(~is_zero):
                vals_m[~is_zero] = 2.0 * (
                    special.ndtr(-z1_m[~is_zero]) - special.ndtr(-z2_m[~is_zero])
                )
            vals[~in_tail] = np.maximum(vals_m, 0.0)
        if np.any(in_tail):
            vals[in_tail] = np.exp(log_pmf(kv[in_tail], sigma, beta))
        out[valid] = vals

    return float(out) if is_scalar else out


def cdf(
    x: float | Iterable[float] | np.ndarray, sigma: float, beta: float
) -> float | np.ndarray:
    """Cumulative distribution function F(x; sigma, beta) = P(X <= x)."""
    sigma, beta = validate_params(sigma, beta)
    arr, is_scalar = _as_int_array(x)
    arr_f = np.asarray(arr, dtype=float)

    out = np.zeros(arr_f.shape, dtype=float)
    nonneg = np.isfinite(arr_f) & (arr_f >= 0.0)
    if np.any(nonneg):
        k = np.floor(arr_f[nonneg])
        z = _scaled_power(k + 1.0, sigma, beta)
        out[nonneg] = special.erf(z / np.sqrt(2.0))
    pos_inf = np.isposinf(arr_f)
    if np.any(pos_inf):
        out[pos_inf] = 1.0
    if np.any(np.isnan(arr_f)):
        out[np.isnan(arr_f)] = np.nan

    return float(out) if is_scalar else out


def sf(
    x: float | Iterable[float] | np.ndarray, sigma: float, beta: float
) -> float | np.ndarray:
    """Survival function S(x; sigma, beta) = P(X > x) = 2 Phi_psi(-(floor(x)+1)^beta)."""
    sigma, beta = validate_params(sigma, beta)
    arr, is_scalar = _as_int_array(x)
    arr_f = np.asarray(arr, dtype=float)

    out = np.ones(arr_f.shape, dtype=float)
    nonneg = np.isfinite(arr_f) & (arr_f >= 0.0)
    if np.any(nonneg):
        k = np.floor(arr_f[nonneg])
        z = _scaled_power(k + 1.0, sigma, beta)
        out[nonneg] = 2.0 * special.ndtr(-z)
    pos_inf = np.isposinf(arr_f)
    if np.any(pos_inf):
        out[pos_inf] = 0.0
    if np.any(np.isnan(arr_f)):
        out[np.isnan(arr_f)] = np.nan

    return float(out) if is_scalar else out


def hazard(
    k: int | Iterable[int] | np.ndarray, sigma: float, beta: float
) -> float | np.ndarray:
    """Discrete failure (hazard) rate h(k; sigma, beta) = Phi_psi(-k^beta)/Phi_psi(-(k+1)^beta) - 1."""
    sigma, beta = validate_params(sigma, beta)
    arr, is_scalar = _as_int_array(k)
    arr_f = np.asarray(arr, dtype=float)
    valid = _is_nonneg_integer(arr_f)

    out = np.full(arr_f.shape, np.nan, dtype=float)
    if np.any(valid):
        kv = arr_f[valid]
        z1 = _scaled_power(kv, sigma, beta)
        z2 = _scaled_power(kv + 1.0, sigma, beta)
        log_ratio = special.log_ndtr(-z1) - special.log_ndtr(-z2)
        out[valid] = np.expm1(log_ratio)

    return float(out) if is_scalar else out


def generalized_hazard(
    k: int | Iterable[int] | np.ndarray, sigma: float, beta: float
) -> float | np.ndarray:
    """Generalized failure rate g(k; sigma, beta) = k * h(k; sigma, beta) (Section 2.3)."""
    arr = np.asarray(k, dtype=float)
    h_vals = hazard(k, sigma, beta)
    res = arr * np.asarray(h_vals, dtype=float)
    return float(res) if np.ndim(k) == 0 else res


def hazard_asymptotic_limit(sigma: float, beta: float) -> float:
    """Theoretical limit lim_{k -> infinity} h(k; sigma, beta) from Proposition 2."""
    sigma, beta = validate_params(sigma, beta)
    if np.isclose(beta, 0.5, rtol=0.0, atol=1e-12):
        return float(np.expm1(1.0 / (2.0 * sigma)))
    if beta < 0.5:
        return 0.0
    return float(np.inf)


def classify_hazard_shape(sigma: float, beta: float, k_check: int = 200) -> str:
    """Classify the failure rate shape (DFR, IFR, or Bathtub) over k = 0..k_check."""
    sigma, beta = validate_params(sigma, beta)
    if beta >= 1.0:
        return "IFR (Increasing Failure Rate)"
    if beta <= 0.5:
        # Check numerically in case small numerical curvature exists, Proposition 2 gives limit 0
        ks = np.arange(0, max(30, k_check))
        diffs = np.diff(hazard(ks, sigma, beta))
        if np.all(diffs <= 1e-12):
            return "DFR (Decreasing Failure Rate)"
    ks = np.arange(0, max(50, k_check))
    h_vals = hazard(ks, sigma, beta)
    diffs = np.diff(h_vals)
    # Ignore trailing numerical zeros if saturated
    pos_idx = np.where(diffs > 1e-12)[0]
    neg_idx = np.where(diffs < -1e-12)[0]
    if len(neg_idx) > 0 and len(pos_idx) > 0 and neg_idx[0] < pos_idx[-1]:
        return "Bathtub (Decreasing then Increasing)"
    if len(pos_idx) > 0 and len(neg_idx) == 0:
        return "IFR (Increasing Failure Rate)"
    return "DFR (Decreasing Failure Rate)"


def quantile(
    u: float | Iterable[float] | np.ndarray, sigma: float, beta: float
) -> int | np.ndarray:
    """Exact discrete quantile function inf{k in N_0 : F(k; sigma, beta) >= u} for u in (0, 1)."""
    sigma, beta = validate_params(sigma, beta)
    arr, is_scalar = _as_int_array(u)
    arr_f = np.asarray(arr, dtype=float)
    if np.any(np.isnan(arr_f)) or np.any((arr_f <= 0.0) | (arr_f >= 1.0)):
        raise ValueError("Probabilities u must lie strictly in (0, 1).")

    t = sigma * np.power(special.ndtri((1.0 + arr_f) / 2.0), 1.0 / beta)
    k = np.maximum(0, np.ceil(t - 1.0).astype(np.int64))

    # Guard floating-point boundary rounding so F(k) >= u and F(k-1) < u
    while np.any(cdf(k, sigma, beta) < arr_f):
        mask = cdf(k, sigma, beta) < arr_f
        k = np.where(mask, k + 1, k)
    while np.any((k > 0) & (cdf(np.maximum(0, k - 1), sigma, beta) >= arr_f)):
        mask = (k > 0) & (cdf(np.maximum(0, k - 1), sigma, beta) >= arr_f)
        k = np.where(mask, k - 1, k)

    return int(k) if is_scalar else k


def median_continuous_proxy(sigma: float, beta: float) -> float:
    """Continuous median proxy sigma * (Phi^{-1}(3/4))^{1/beta} - 1 used in Eq. (4) & Section 3.2."""
    sigma, beta = validate_params(sigma, beta)
    return float(sigma * (TAU_MEDIAN ** (1.0 / beta)) - 1.0)


def prob_interval(a: int, b: int, sigma: float, beta: float) -> float:
    """Compute event probability P(a <= X <= b) for integers a, b."""
    sigma, beta = validate_params(sigma, beta)
    a_int = int(np.ceil(a))
    b_int = int(np.floor(b))
    if b_int < 0 or b_int < a_int:
        return 0.0
    a_clamped = max(0, a_int)
    if a_clamped == 0:
        return float(cdf(b_int, sigma, beta))
    return float(max(0.0, sf(a_clamped - 1, sigma, beta) - sf(b_int, sigma, beta)))


def _moment_truncation_bound(
    r: int, sigma: float, beta: float, tol: float = 1e-12, max_k: int = 5_000_000
) -> tuple[float, int]:
    """Compute E[X^r] via Eq. (5) tail-sum identity until tail error < tol."""
    if r == 0:
        return 1.0, 0
    total = 0.0
    chunk = 4096
    k_start = 0
    while k_start < max_k:
        k_end = min(k_start + chunk, max_k)
        ks = np.arange(k_start, k_end, dtype=float)
        # (k+1)^r - k^r computed stably
        if r == 1:
            weights = np.ones_like(ks)
        elif r == 2:
            weights = 2.0 * ks + 1.0
        else:
            weights = np.power(ks + 1.0, r) - np.power(ks, r)
        s_vals = 2.0 * special.ndtr(-_scaled_power(ks + 1.0, sigma, beta))
        contrib = weights * s_vals
        total += float(np.sum(contrib))
        last_s = float(s_vals[-1])
        last_c = float(contrib[-1])
        if last_s < 1e-15 and last_c <= tol * max(1.0, total) * 1e-2:
            return total, k_end
        k_start = k_end
    return total, max_k


def moment(r: int, sigma: float, beta: float, tol: float = 1e-12) -> float:
    """Compute r-th raw moment E[X^r] using Eq. (5): sum_{k>=0} {(k+1)^r - k^r} S(k)."""
    sigma, beta = validate_params(sigma, beta)
    if not isinstance(r, (int, np.integer)) or r < 0:
        raise ValueError("Moment order r must be a non-negative integer.")
    val, _ = _moment_truncation_bound(int(r), sigma, beta, tol=tol)
    return val


def summary_stats(sigma: float, beta: float) -> dict[str, float | int | str]:
    """Compute mean, variance, dispersion index D = Var(X)/E(X), skewness, mode, and median."""
    sigma, beta = validate_params(sigma, beta)
    m1 = moment(1, sigma, beta)
    m2 = moment(2, sigma, beta)
    var = max(0.0, m2 - m1 * m1)
    sd = float(np.sqrt(var))
    disp = float(var / m1) if m1 > 0.0 else np.nan

    m3 = moment(3, sigma, beta)
    mu3 = m3 - 3.0 * m1 * m2 + 2.0 * (m1**3)
    skew = float(mu3 / (sd**3)) if sd > 0.0 else np.nan

    med = quantile(0.5, sigma, beta)
    # Find mode using Proposition 1 / Corollary 1
    if beta < 1.0:
        mode_k = 0
    else:
        # Unimodal; start search near continuous mode / median
        k_approx = max(0, int(round(sigma * (TAU_MEDIAN ** (1.0 / beta)))))
        lo = max(0, k_approx - 50)
        hi = k_approx + 50
        # Expand hi if still increasing
        while pmf(hi + 1, sigma, beta) > pmf(hi, sigma, beta) and hi < 1_000_000:
            lo = hi
            hi += 200
        while lo > 0 and pmf(lo - 1, sigma, beta) > pmf(lo, sigma, beta):
            hi = lo
            lo = max(0, lo - 200)
        ks = np.arange(lo, hi + 1)
        mode_k = int(ks[int(np.argmax(pmf(ks, sigma, beta)))])

    if np.isclose(disp, 1.0, atol=1e-4):
        disp_regime = "Equidispersed (D ~= 1)"
    elif disp > 1.0:
        disp_regime = "Overdispersed (D > 1)"
    else:
        disp_regime = "Underdispersed (D < 1)"

    return {
        "mean": float(m1),
        "variance": float(var),
        "std": sd,
        "dispersion_index": disp,
        "dispersion_regime": disp_regime,
        "skewness": skew,
        "median": int(med),
        "median_continuous_proxy": median_continuous_proxy(sigma, beta),
        "mode": int(mode_k),
        "hazard_shape": classify_hazard_shape(sigma, beta),
    }


def rvs_continuous_floor(
    size: int,
    sigma: float,
    beta: float,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Generate random variates using the paper's Section 2 algorithm:
    (i) u ~ U(0, 1); (ii) t = sigma * (-Phi^{-1}(u/2))^{1/beta}; (iii) X = floor(t).
    """
    sigma, beta = validate_params(sigma, beta)
    if size <= 0:
        raise ValueError("Sample size must be a positive integer.")
    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    # Draw strictly in (0, 1) to avoid Phi^{-1}(0) = -inf
    u = gen.uniform(np.finfo(float).tiny, 1.0, size=int(size))
    t = sigma * np.power(-special.ndtri(u / 2.0), 1.0 / beta)
    return np.floor(t).astype(np.int64)


def rvs_inverse_cdf(
    size: int,
    sigma: float,
    beta: float,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Independent random variate generator via exact discrete quantile inversion Q(v)."""
    sigma, beta = validate_params(sigma, beta)
    if size <= 0:
        raise ValueError("Sample size must be a positive integer.")
    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    v = gen.uniform(1e-15, 1.0 - 1e-15, size=int(size))
    return quantile(v, sigma, beta)


def log_likelihood(
    data: Iterable[int], sigma: float, beta: float
) -> float:
    """Evaluate DGHN log-likelihood (Eq. 6) on an integer sample."""
    sigma, beta = validate_params(sigma, beta)
    x = np.asarray(list(data), dtype=float)
    if x.size == 0:
        raise ValueError("Sample data cannot be empty.")
    if not np.all(_is_nonneg_integer(x)):
        raise ValueError("All observations must be non-negative integers.")
    return float(np.sum(log_pmf(x, sigma, beta)))


def log_likelihood_grad(
    data: Iterable[int], sigma: float, beta: float
) -> np.ndarray:
    """Exact analytical gradient [d ell / d sigma, d ell / d beta] from Eqs. (7)-(8)."""
    sigma, beta = validate_params(sigma, beta)
    x = np.asarray(list(data), dtype=float)
    if x.size == 0 or not np.all(_is_nonneg_integer(x)):
        raise ValueError("Sample must be non-empty non-negative integers.")

    z1 = _scaled_power(x, sigma, beta)
    z2 = _scaled_power(x + 1.0, sigma, beta)
    denom = special.ndtr(z2) - special.ndtr(z1)
    # Guard ultra-small denominator via log-space fallback if needed
    phi1 = stats.norm.pdf(z1)
    phi2 = stats.norm.pdf(z2)

    with np.errstate(divide="ignore", invalid="ignore"):
        term_sigma = (phi2 * z2 - phi1 * z1) / denom
        log_r1 = np.where(x > 0, np.log(x / sigma), 0.0)
        log_r2 = np.log((x + 1.0) / sigma)
        term_beta = (phi2 * z2 * log_r2 - phi1 * z1 * log_r1) / denom

    d_sigma = -(beta / sigma) * float(np.sum(term_sigma))
    # Note: Eq. (8) has 1/sigma^beta * ((x+1)^beta log(...) ...) = z2 * log(...) - z1 * log(...)
    d_beta = float(np.sum(term_beta))
    return np.array([d_sigma, d_beta], dtype=float)


def initial_guess_freq(data: Iterable[int]) -> tuple[float, float]:
    """Method-of-frequencies starting point (Section 3.1, p. 10-11) using p0_hat and p1_hat.

    Falls back to robust empirical quantile matching if p0_hat == 0 or p1_hat == 0
    or if the two-frequency equations yield non-positive parameters.
    """
    x = np.asarray(list(data), dtype=np.int64)
    if x.size == 0:
        raise ValueError("Sample data cannot be empty.")
    n = float(x.size)
    p0_hat = float(np.sum(x == 0)) / n
    p1_hat = float(np.sum(x == 1)) / n

    if 0.0 < p0_hat < 1.0 and p1_hat > 0.0 and (p0_hat + p1_hat) < 1.0:
        psi_tilde = 1.0 / float(special.ndtri((1.0 + p0_hat) / 2.0))
        arg = p1_hat / 2.0 + float(special.ndtr(1.0 / psi_tilde))
        if 0.5 < arg < 1.0:
            q_arg = float(special.ndtri(arg))
            if q_arg > 0.0:
                beta_tilde = (np.log(psi_tilde) + np.log(q_arg)) / np.log(2.0)
                if np.isfinite(beta_tilde) and beta_tilde > 0.0:
                    sigma_tilde = psi_tilde ** (1.0 / beta_tilde)
                    if np.isfinite(sigma_tilde) and sigma_tilde > 0.0:
                        return float(sigma_tilde), float(beta_tilde)

    # Fallback: match empirical 25% and 75% quantiles approximately
    q50 = max(0.5, float(np.median(x)))
    q75 = max(q50 + 0.5, float(np.quantile(x, 0.75)))
    beta_init = float(
        np.clip(
            np.log(special.ndtri(0.875) / special.ndtri(0.75)) / np.log((q75 + 1.0) / (q50 + 1.0)),
            0.2,
            5.0,
        )
    )
    sigma_init = float((q50 + 0.5) / (TAU_MEDIAN ** (1.0 / beta_init)))
    return max(0.1, sigma_init), beta_init


def _numerical_hessian(fn, theta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Central finite-difference Hessian of scalar function fn at theta."""
    p = theta.size
    H = np.zeros((p, p), dtype=float)
    f0 = fn(theta)
    for i in range(p):
        ei = np.zeros(p)
        ei[i] = eps * max(1.0, abs(theta[i]))
        H[i, i] = (fn(theta + ei) - 2.0 * f0 + fn(theta - ei)) / (ei[i] ** 2)
        for j in range(i + 1, p):
            ej = np.zeros(p)
            ej[j] = eps * max(1.0, abs(theta[j]))
            val = (
                fn(theta + ei + ej)
                - fn(theta + ei - ej)
                - fn(theta - ei + ej)
                + fn(theta - ei - ej)
            ) / (4.0 * ei[i] * ej[j])
            H[i, j] = val
            H[j, i] = val
    return H


@dataclass
class DGHNFitResult:
    sigma: float
    beta: float
    se_sigma: float
    se_beta: float
    cov_matrix: np.ndarray
    log_likelihood: float
    aic: float
    initial_sigma: float
    initial_beta: float
    converged: bool
    n: int


def fit_mle(data: Iterable[int]) -> DGHNFitResult:
    """Fit DGHN(sigma, beta) by Maximum Likelihood Estimation (Section 3.1)."""
    x = np.asarray(list(data), dtype=np.int64)
    if x.size == 0 or not np.all(x >= 0):
        raise ValueError("Data must be a non-empty array of non-negative integers.")

    s0, b0 = initial_guess_freq(x)

    def neg_ll_log_params(eta: np.ndarray) -> float:
        s = float(np.exp(np.clip(eta[0], -15.0, 15.0)))
        b = float(np.exp(np.clip(eta[1], -10.0, 10.0)))
        val = -log_likelihood(x, s, b)
        return val if np.isfinite(val) else 1e30

    res = optimize.minimize(
        neg_ll_log_params,
        x0=np.array([np.log(s0), np.log(b0)], dtype=float),
        method="BFGS",
        options={"gtol": 1e-8, "maxiter": 500},
    )
    sigma_hat = float(np.exp(res.x[0]))
    beta_hat = float(np.exp(res.x[1]))

    # Refine directly in (sigma, beta) space to match paper's Hessian-based SEs
    def ll_direct(theta: np.ndarray) -> float:
        return log_likelihood(x, float(theta[0]), float(theta[1]))

    H = _numerical_hessian(ll_direct, np.array([sigma_hat, beta_hat], dtype=float), eps=1e-5)
    try:
        cov = np.linalg.inv(-H)
        se_sigma = float(np.sqrt(max(0.0, cov[0, 0])))
        se_beta = float(np.sqrt(max(0.0, cov[1, 1])))
    except np.linalg.LinAlgError:
        cov = np.full((2, 2), np.nan)
        se_sigma = np.nan
        se_beta = np.nan

    ll_max = log_likelihood(x, sigma_hat, beta_hat)
    aic = 2.0 * 2.0 - 2.0 * ll_max
    return DGHNFitResult(
        sigma=sigma_hat,
        beta=beta_hat,
        se_sigma=se_sigma,
        se_beta=se_beta,
        cov_matrix=cov,
        log_likelihood=ll_max,
        aic=aic,
        initial_sigma=s0,
        initial_beta=b0,
        converged=bool(res.success),
        n=int(x.size),
    )


def event_probabilities_with_ci(
    fit: DGHNFitResult, max_k: int = 3, alpha_level: float = 0.05
) -> list[dict[str, float | str]]:
    """Compute point estimates and 95% delta-method CIs for P(X=k) (k=0..max_k) and P(X >= max_k+1),
    matching Table 4 of Gallardo et al. (2020).
    """
    z_crit = float(special.ndtri(1.0 - alpha_level / 2.0))
    theta = np.array([fit.sigma, fit.beta], dtype=float)
    eps = 1e-6

    rows: list[dict[str, float | str]] = []
    events: list[tuple[str, callable]] = [
        (f"X = {k}", (lambda th, kk=k: float(pmf(kk, th[0], th[1]))))
        for k in range(max_k + 1)
    ]
    events.append((f"X >= {max_k + 1}", lambda th: float(sf(max_k, th[0], th[1]))))

    for label, g_fn in events:
        p_hat = g_fn(theta)
        grad = np.zeros(2, dtype=float)
        for i in range(2):
            step = eps * max(1.0, abs(theta[i]))
            ei = np.zeros(2)
            ei[i] = step
            grad[i] = (g_fn(theta + ei) - g_fn(theta - ei)) / (2.0 * step)
        var_p = float(grad @ fit.cov_matrix @ grad) if np.all(np.isfinite(fit.cov_matrix)) else np.nan
        se_p = float(np.sqrt(max(0.0, var_p))) if np.isfinite(var_p) else np.nan
        ci_low = max(0.0, p_hat - z_crit * se_p) if np.isfinite(se_p) else np.nan
        ci_high = min(1.0, p_hat + z_crit * se_p) if np.isfinite(se_p) else np.nan
        rows.append(
            {
                "event": label,
                "estimate": p_hat,
                "se": se_p,
                "ci_low": ci_low,
                "ci_high": ci_high,
            }
        )
    return rows


def special_case_beta1_pmf(
    k: int | Iterable[int] | np.ndarray, sigma: float
) -> float | np.ndarray:
    """Special case beta = 1 (Gómez-Déniz et al., 2014 discrete half-normal):
    p(k; sigma, 1) = 2 * {Phi((k+1)/sigma) - Phi(k/sigma)}.
    """
    sigma, _ = validate_params(sigma, 1.0)
    arr, is_scalar = _as_int_array(k)
    arr_f = np.asarray(arr, dtype=float)
    valid = _is_nonneg_integer(arr_f)
    out = np.zeros(arr_f.shape, dtype=float)
    if np.any(valid):
        kv = arr_f[valid]
        out[valid] = 2.0 * (special.ndtr((kv + 1.0) / sigma) - special.ndtr(kv / sigma))
    return float(out) if is_scalar else out


PRESETS: dict[str, tuple[float, float, int] | None] = {
    "Custom (edit sigma & beta below)": None,
    "Moderately Overdispersed (sigma=5, beta=1.2)": (5.0, 1.2, 20),
    "Overdispersed / Decreasing (sigma=5, beta=0.5)": (5.0, 0.5, 25),
    "Bathtub Hazard (sigma=5, beta=0.75)": (5.0, 0.75, 25),
    "Special Case beta=1 (sigma=5, beta=1.0)": (5.0, 1.0, 20),
    "Underdispersed (sigma=5, beta=3.0)": (5.0, 3.0, 12),
    "Weevil Eggs MLE Fit (sigma=2.6519, beta=2.8873)": (2.6519, 2.8873, 6),
}

app_ui = ui.page_navbar(
    ui.nav_panel(
        "Distribution Explorer",
        ui.output_ui("param_alert"),
        ui.layout_columns(
            ui.value_box("Mean E[X]", ui.output_text("vb_mean"), theme="primary"),
            ui.value_box("Variance Var(X)", ui.output_text("vb_var"), theme="info"),
            ui.value_box(
                "Dispersion Index (D = Var/Mean)",
                ui.output_text("vb_disp"),
                ui.output_text("vb_disp_regime"),
                theme="teal",
            ),
            ui.value_box(
                "Median / Mode",
                ui.output_text("vb_med_mode"),
                ui.output_text("vb_hazard_badge"),
                theme="purple",
            ),
            col_widths=(3, 3, 3, 3),
        ),
        ui.layout_columns(
            ui.card(
                ui.card_header("Probability Mass Function p(k; sigma, beta)"),
                ui.output_plot("plot_pmf", height="380px"),
            ),
            ui.card(
                ui.card_header("Cumulative Distribution Function F(k; sigma, beta)"),
                ui.output_plot("plot_cdf", height="380px"),
            ),
            col_widths=(6, 6),
        ),
        ui.card(
            ui.card_header("Tabulated Probability Values"),
            ui.output_data_frame("tbl_pmf_cdf"),
        ),
    ),
    ui.nav_panel(
        "Reliability & Hazard",
        ui.output_ui("param_alert_rel"),
        ui.layout_columns(
            ui.card(
                ui.card_header("Survival Function S(k) = P(X > k)"),
                ui.output_plot("plot_sf", height="360px"),
            ),
            ui.card(
                ui.card_header("Failure Rate h(k) & Generalized Failure Rate k*h(k)"),
                ui.output_plot("plot_hazard", height="360px"),
            ),
            col_widths=(6, 6),
        ),
        ui.card(
            ui.card_header("Theoretical Reliability Diagnostics (Propositions 1 & 2)"),
            ui.output_ui("reliability_summary"),
        ),
    ),
    ui.nav_panel(
        "Probabilities, Quantiles & Sampling",
        ui.output_ui("param_alert_prob"),
        ui.layout_columns(
            ui.card(
                ui.card_header("Event Probability & Quantile Calculator"),
                ui.layout_columns(
                    ui.input_numeric("calc_k", "Point k (integer >= 0)", value=2, min=0, step=1),
                    ui.input_numeric("calc_u", "Quantile probability u in (0, 1)", value=0.5, min=0.001, max=0.999, step=0.05),
                    col_widths=(6, 6),
                ),
                ui.layout_columns(
                    ui.input_numeric("calc_a", "Interval lower bound a", value=1, min=0, step=1),
                    ui.input_numeric("calc_b", "Interval upper bound b", value=4, min=0, step=1),
                    col_widths=(6, 6),
                ),
                ui.output_ui("calc_results"),
            ),
            ui.card(
                ui.card_header("Random Variable Generation & Monte Carlo Check"),
                ui.layout_columns(
                    ui.input_numeric("sim_n", "Sample size N", value=2000, min=50, max=100000, step=500),
                    ui.input_select(
                        "sim_method",
                        "Sampling algorithm",
                        choices={
                            "floor": "Paper Section 2: floor(sigma * (-Phi^{-1}(u/2))^{1/beta})",
                            "icdf": "Independent Discrete Inverse CDF Q(v)",
                        },
                    ),
                    col_widths=(6, 6),
                ),
                ui.layout_columns(
                    ui.input_action_button("btn_resample", "Generate Sample", class_="btn-primary"),
                    ui.download_button("dl_sample_csv", "Download Sample CSV", class_="btn-outline-secondary"),
                    col_widths=(6, 6),
                ),
                ui.output_ui("sim_summary"),
                ui.output_plot("plot_sim", height="300px"),
            ),
            col_widths=(5, 7),
        ),
    ),
    ui.nav_panel(
        "MLE Fitting & Paper Example",
        ui.layout_columns(
            ui.card(
                ui.card_header("Count Data Input & Parameter Estimation"),
                ui.input_radio_buttons(
                    "data_source",
                    "Select dataset",
                    choices={
                        "weevil": "Paper Table 2: Weevil Eggs per Bean (n = 193)",
                        "custom": "Custom non-negative integer counts",
                    },
                    selected="weevil",
                ),
                ui.panel_conditional(
                    "input.data_source === 'custom'",
                    ui.input_text_area(
                        "custom_counts",
                        "Enter comma/space-separated non-negative integers:",
                        value="0, 1, 1, 2, 2, 2, 3, 1, 0, 2, 3, 4, 1, 2, 2",
                        rows=4,
                    ),
                ),
                ui.input_action_button(
                    "btn_apply_mle",
                    "Apply Fitted (sigma, beta) to Explorer",
                    class_="btn-success mt-2",
                ),
                ui.hr(),
                ui.output_ui("mle_summary"),
            ),
            ui.card(
                ui.card_header("Empirical vs. Fitted DGHN Probabilities (Table 4 Reproduction)"),
                ui.output_plot("plot_mle_fit", height="320px"),
                ui.output_data_frame("tbl_mle_ci"),
            ),
            col_widths=(5, 7),
        ),
    ),
    title="DGHN Probability Model Explorer (Gallardo et al., 2020)",
    sidebar=ui.sidebar(
        ui.input_select(
            "preset",
            "Preset scenarios",
            choices=list(PRESETS.keys()),
            selected="Moderately Overdispersed (sigma=5, beta=1.2)",
        ),
        ui.div(
            "Select a preset to auto-fill parameters, or edit sigma and beta manually below.",
            class_="form-text mb-2",
        ),
        ui.input_numeric("sigma", "Scale parameter sigma (> 0)", value=5.0, min=0.01, step=0.25),
        ui.input_numeric("beta", "Shape parameter beta (> 0)", value=1.2, min=0.01, step=0.05),
        ui.input_slider("k_max", "Plot range k_max", min=5, max=80, value=20, step=1),
        ui.hr(),
        ui.input_checkbox("show_poisson", "Overlay equal-mean Poisson PMF", value=True),
        ui.input_checkbox("show_mc", "Overlay Monte Carlo sample (N=5,000)", value=False),
        ui.input_numeric("rng_seed", "Random seed", value=2026, min=0, step=1),
        ui.hr(),
        ui.markdown(
            "**Reference:** Gallardo, Gómez-Déniz, & Gómez (2020), *SORT*, 44(2), 265–284."
        ),
        width=310,
    ),
    fillable=False,
)


def server(input: Inputs, output: Outputs, session: Session) -> None:
    @reactive.effect
    @reactive.event(input.preset)
    def _apply_preset() -> None:
        choice = PRESETS.get(input.preset())
        if choice is not None:
            s, b, km = choice
            ui.update_numeric("sigma", value=s)
            ui.update_numeric("beta", value=b)
            ui.update_slider("k_max", value=km)

    @reactive.calc
    def valid_params() -> tuple[float, float] | None:
        try:
            s = float(input.sigma())
            b = float(input.beta())
            validate_params(s, b)
        except (TypeError, ValueError):
            return None
        if b < 0.05 or s > 500.0:
            return None
        return s, b

    def _param_warning_ui() -> ui.TagChild:
        try:
            s = float(input.sigma())
            b = float(input.beta())
        except (TypeError, ValueError):
            return ui.div(
                "Invalid input: sigma and beta must be numeric.",
                class_="alert alert-danger",
            )
        if not (np.isfinite(s) and s > 0 and np.isfinite(b) and b > 0):
            return ui.div(
                "Parameter constraint violated: both sigma > 0 and beta > 0 are required.",
                class_="alert alert-danger",
            )
        if b < 0.05 or s > 500.0:
            return ui.div(
                "Out of interactive range: please choose beta >= 0.05 and sigma <= 500 to keep numerical moment series responsive.",
                class_="alert alert-warning",
            )
        return ui.span()

    @render.ui
    def param_alert() -> ui.TagChild:
        return _param_warning_ui()

    @render.ui
    def param_alert_rel() -> ui.TagChild:
        return _param_warning_ui()

    @render.ui
    def param_alert_prob() -> ui.TagChild:
        return _param_warning_ui()

    @reactive.calc
    def stats_calc() -> dict[str, float | int | str] | None:
        p = valid_params()
        if p is None:
            return None
        return summary_stats(*p)

    @render.text
    def vb_mean() -> str:
        st = stats_calc()
        return f"{st['mean']:.4f}" if st else "--"

    @render.text
    def vb_var() -> str:
        st = stats_calc()
        return f"{st['variance']:.4f}" if st else "--"

    @render.text
    def vb_disp() -> str:
        st = stats_calc()
        return f"{st['dispersion_index']:.4f}" if st else "--"

    @render.text
    def vb_disp_regime() -> str:
        st = stats_calc()
        return str(st["dispersion_regime"]) if st else ""

    @render.text
    def vb_med_mode() -> str:
        st = stats_calc()
        return f"Med={st['median']} | Mode={st['mode']}" if st else "--"

    @render.text
    def vb_hazard_badge() -> str:
        st = stats_calc()
        return str(st["hazard_shape"]) if st else ""

    @render.plot
    def plot_pmf():
        p = valid_params()
        fig, ax = plt.subplots(figsize=(6, 4))
        if p is None:
            ax.text(0.5, 0.5, "Enter valid parameters (sigma > 0, beta > 0)", ha="center", va="center")
            ax.set_axis_off()
            return fig
        sigma, beta = p
        k_max = int(input.k_max())
        ks = np.arange(0, k_max + 1)
        pmf_vals = pmf(ks, sigma, beta)

        ax.bar(ks, pmf_vals, width=0.55, alpha=0.75, color="#2563eb", label=f"DGHN({sigma:.3g}, {beta:.3g})")
        if input.show_poisson():
            st = stats_calc()
            pois_vals = stats.poisson.pmf(ks, mu=st["mean"])
            ax.plot(ks, pois_vals, "o--", color="#dc2626", lw=1.6, ms=4, label=f"Poisson(mu={st['mean']:.2f})")
        if input.show_mc():
            seed = int(input.rng_seed()) if input.rng_seed() is not None else 2026
            samp = rvs_continuous_floor(5000, sigma, beta, rng=seed)
            counts = np.array([np.mean(samp == k) for k in ks])
            ax.scatter(ks, counts, color="#059669", marker="D", s=28, zorder=5, label="Monte Carlo (N=5,000)")

        ax.set_xlabel("k")
        ax.set_ylabel("P(X = k)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        return fig

    @render.plot
    def plot_cdf():
        p = valid_params()
        fig, ax = plt.subplots(figsize=(6, 4))
        if p is None:
            ax.text(0.5, 0.5, "Enter valid parameters (sigma > 0, beta > 0)", ha="center", va="center")
            ax.set_axis_off()
            return fig
        sigma, beta = p
        k_max = int(input.k_max())
        ks = np.arange(0, k_max + 1)
        cdf_vals = cdf(ks, sigma, beta)

        ax.step(ks, cdf_vals, where="post", color="#1d4ed8", lw=2.0, label="DGHN CDF F(k)")
        ax.scatter(ks, cdf_vals, color="#1d4ed8", s=22, zorder=4)
        ax.axhline(0.5, color="gray", linestyle=":", lw=1.1, label="Median threshold (0.5)")
        ax.set_xlabel("k")
        ax.set_ylabel("F(k) = P(X <= k)")
        ax.set_ylim(-0.02, 1.04)
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        return fig

    @render.data_frame
    def tbl_pmf_cdf():
        p = valid_params()
        if p is None:
            return pd.DataFrame()
        sigma, beta = p
        k_show = min(int(input.k_max()), 20)
        ks = np.arange(0, k_show + 1)
        df = pd.DataFrame(
            {
                "k": ks,
                "PMF p(k)": np.round(pmf(ks, sigma, beta), 6),
                "CDF F(k)": np.round(cdf(ks, sigma, beta), 6),
                "Survival S(k)": np.round(sf(ks, sigma, beta), 6),
                "Hazard h(k)": np.round(hazard(ks, sigma, beta), 6),
            }
        )
        return render.DataGrid(df, width="100%")

    @render.plot
    def plot_sf():
        p = valid_params()
        fig, ax = plt.subplots(figsize=(6, 3.8))
        if p is None:
            ax.set_axis_off()
            return fig
        sigma, beta = p
        ks = np.arange(0, int(input.k_max()) + 1)
        ax.step(ks, sf(ks, sigma, beta), where="post", color="#0f766e", lw=2.0)
        ax.scatter(ks, sf(ks, sigma, beta), color="#0f766e", s=20)
        ax.set_xlabel("k")
        ax.set_ylabel("S(k) = P(X > k)")
        ax.set_ylim(-0.02, 1.04)
        ax.grid(alpha=0.25, linestyle="--")
        fig.tight_layout()
        return fig

    @render.plot
    def plot_hazard():
        p = valid_params()
        fig, ax = plt.subplots(figsize=(6, 3.8))
        if p is None:
            ax.set_axis_off()
            return fig
        sigma, beta = p
        ks = np.arange(0, int(input.k_max()) + 1)
        h_vals = hazard(ks, sigma, beta)
        g_vals = generalized_hazard(ks, sigma, beta)

        ax.plot(ks, h_vals, "o-", color="#dc2626", lw=1.6, ms=4, label="Failure rate h(k)")
        ax2 = ax.twinx()
        ax2.plot(ks, g_vals, "s--", color="#7c3aed", lw=1.3, ms=3.5, alpha=0.8, label="Generalized k*h(k)")

        lim = hazard_asymptotic_limit(sigma, beta)
        if np.isfinite(lim):
            ax.axhline(lim, color="gray", linestyle=":", lw=1.2, label=f"Prop. 2 limit = {lim:.4f}")

        ax.set_xlabel("k")
        ax.set_ylabel("h(k)", color="#dc2626")
        ax2.set_ylabel("k * h(k)", color="#7c3aed")
        ax.grid(alpha=0.25, linestyle="--")
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=8, loc="best")
        fig.tight_layout()
        return fig

    @render.ui
    def reliability_summary() -> ui.TagChild:
        p = valid_params()
        if p is None:
            return ui.p("Enter valid parameters.")
        sigma, beta = p
        shape_str = classify_hazard_shape(sigma, beta)
        lim = hazard_asymptotic_limit(sigma, beta)
        lim_str = "infinity (diverges)" if np.isinf(lim) else f"{lim:.6f}"
        beta1_note = (
            "Exact match with Gómez-Déniz et al. (2014) discrete half-normal (beta = 1)."
            if np.isclose(beta, 1.0)
            else f"Current beta = {beta:.3g} (set beta = 1.0 for the Gómez-Déniz et al., 2014 special case)."
        )
        prop1_note = (
            "0 < beta < 1: PMF is strictly decreasing with unique mode at k = 0."
            if beta < 1.0
            else "beta >= 1: PMF is log-concave and unimodal; distribution is IFR & IGFR (Corollary 2)."
        )
        return ui.markdown(
            f"- **Failure Rate Shape:** `{shape_str}`\n"
            f"- **Asymptotic Limit (Proposition 2):** lim<sub>k→∞</sub> h(k) = `{lim_str}`\n"
            f"- **Unimodality / Log-Concavity (Proposition 1):** {prop1_note}\n"
            f"- **Special Case Check:** {beta1_note}"
        )

    @render.ui
    def calc_results() -> ui.TagChild:
        p = valid_params()
        if p is None:
            return ui.p("Enter valid model parameters in the sidebar.")
        sigma, beta = p
        try:
            k_val = int(input.calc_k())
            u_val = float(input.calc_u())
            a_val = int(input.calc_a())
            b_val = int(input.calc_b())
        except (TypeError, ValueError):
            return ui.div("All calculator inputs must be valid numbers.", class_="alert alert-danger")

        if k_val < 0 or a_val < 0 or b_val < 0:
            return ui.div("Support values k, a, b must be non-negative integers.", class_="alert alert-danger")
        if a_val > b_val:
            return ui.div("Interval constraint violated: require a <= b.", class_="alert alert-warning")
        if not (0.0 < u_val < 1.0):
            return ui.div("Quantile probability u must lie strictly in (0, 1).", class_="alert alert-danger")

        pk = pmf(k_val, sigma, beta)
        fk = cdf(k_val, sigma, beta)
        sk = sf(k_val, sigma, beta)
        p_int = prob_interval(a_val, b_val, sigma, beta)
        qu = quantile(u_val, sigma, beta)
        q50_cont = median_continuous_proxy(sigma, beta)

        return ui.markdown(
            f"- **Point Mass** P(X = {k_val}): `{pk:.6f}`\n"
            f"- **CDF** P(X ≤ {k_val}): `{fk:.6f}`\n"
            f"- **Survival** P(X > {k_val}): `{sk:.6f}`\n"
            f"- **Interval Probability** P({a_val} ≤ X ≤ {b_val}): `{p_int:.6f}`\n"
            f"- **Exact Discrete Quantile** Q({u_val:.3f}): `{qu}` (since F({qu}) = `{cdf(qu, sigma, beta):.6f}`)\n"
            f"- **Continuous Median Proxy (Eq. 4)** Q<sub>0.5,cont</sub>: `{q50_cont:.4f}`"
        )

    @reactive.calc
    def sim_sample() -> np.ndarray | None:
        input.btn_resample()
        p = valid_params()
        if p is None:
            return None
        sigma, beta = p
        try:
            n_sim = int(input.sim_n())
        except (TypeError, ValueError):
            return None
        if not (10 <= n_sim <= 200_000):
            return None
        seed = int(input.rng_seed()) if input.rng_seed() is not None else 2026
        if input.sim_method() == "floor":
            return rvs_continuous_floor(n_sim, sigma, beta, rng=seed)
        return rvs_inverse_cdf(n_sim, sigma, beta, rng=seed)

    @render.ui
    def sim_summary() -> ui.TagChild:
        samp = sim_sample()
        p = valid_params()
        if samp is None or p is None:
            return ui.div("Choose valid parameters and sample size N in [10, 200,000].", class_="alert alert-warning")
        sigma, beta = p
        th = summary_stats(sigma, beta)

        max_bin = max(1, int(quantile(0.99, sigma, beta)))
        bins = np.arange(0, max_bin + 1)
        exp_probs = np.append(pmf(bins, sigma, beta), sf(max_bin, sigma, beta))
        obs_counts = np.bincount(np.minimum(samp, max_bin + 1), minlength=max_bin + 2)
        exp_counts = len(samp) * exp_probs
        # Pool rare tail cells so expected >= 5 when possible
        mask = exp_counts >= 5.0
        if np.sum(mask) >= 2 and not np.all(mask):
            obs_pooled = np.append(obs_counts[mask], np.sum(obs_counts[~mask]))
            exp_pooled = np.append(exp_counts[mask], np.sum(exp_counts[~mask]))
            chi2_stat, p_val = stats.chisquare(obs_pooled, f_exp=exp_pooled)
        elif np.all(mask):
            chi2_stat, p_val = stats.chisquare(obs_counts, f_exp=exp_counts)
        else:
            chi2_stat, p_val = np.nan, np.nan

        chi2_txt = f"chi2 = {chi2_stat:.2f}, p = {p_val:.4f}" if np.isfinite(p_val) else "N too small for chi2 pooling"
        return ui.markdown(
            f"- **Sample Mean / Variance:** `{np.mean(samp):.4f}` / `{np.var(samp, ddof=1):.4f}` "
            f"(Theoretical: `{th['mean']:.4f}` / `{th['variance']:.4f}`)\n"
            f"- **Goodness-of-Fit vs. Exact PMF:** `{chi2_txt}`"
        )

    @render.plot
    def plot_sim():
        samp = sim_sample()
        p = valid_params()
        fig, ax = plt.subplots(figsize=(6, 3.2))
        if samp is None or p is None:
            ax.set_axis_off()
            return fig
        sigma, beta = p
        k_max = int(input.k_max())
        ks = np.arange(0, k_max + 1)
        emp = np.array([np.mean(samp == k) for k in ks])
        theo = pmf(ks, sigma, beta)

        w = 0.38
        ax.bar(ks - w / 2, emp, width=w, alpha=0.8, color="#059669", label="Simulated Empirical")
        ax.bar(ks + w / 2, theo, width=w, alpha=0.8, color="#2563eb", label="Theoretical PMF")
        ax.set_xlabel("k")
        ax.set_ylabel("Probability")
        ax.legend(frameon=False, fontsize=9)
        ax.grid(alpha=0.25, linestyle="--")
        fig.tight_layout()
        return fig

    @render.download_button(filename="dghn_simulated_sample.csv")
    def dl_sample_csv():
        samp = sim_sample()
        buf = io.StringIO()
        if samp is not None:
            pd.DataFrame({"x": samp}).to_csv(buf, index=False)
        yield buf.getvalue()

    @reactive.calc
    def parsed_mle_data() -> tuple[np.ndarray | None, str | None]:
        if input.data_source() == "weevil":
            return WEEVIL_EGGS_SAMPLE, None
        raw = (input.custom_counts() or "").replace(",", " ").split()
        if not raw:
            return None, "Please enter at least 3 non-negative integer counts."
        try:
            vals = np.array([int(tok) for tok in raw], dtype=np.int64)
        except ValueError:
            return None, "Custom data must contain integers only (e.g., 0, 1, 2, 3)."
        if np.any(vals < 0):
            return None, "All count values must be non-negative (>= 0)."
        if vals.size < 3:
            return None, "Please provide at least 3 observations for 2-parameter MLE."
        if np.all(vals == vals[0]):
            return None, "Observations are constant; need at least two distinct count values."
        return vals, None

    @reactive.calc
    def mle_result() -> tuple[DGHNFitResult | None, np.ndarray | None, str | None]:
        data, err = parsed_mle_data()
        if err is not None or data is None:
            return None, None, err
        fit = fit_mle(data)
        return fit, data, None

    @reactive.effect
    @reactive.event(input.btn_apply_mle)
    def _apply_mle_to_explorer() -> None:
        fit, _, err = mle_result()
        if fit is not None and err is None:
            ui.update_select("preset", selected="Custom (edit sigma & beta below)")
            ui.update_numeric("sigma", value=round(fit.sigma, 4))
            ui.update_numeric("beta", value=round(fit.beta, 4))

    @render.ui
    def mle_summary() -> ui.TagChild:
        fit, data, err = mle_result()
        if err is not None or fit is None or data is None:
            return ui.div(err or "Unable to fit model.", class_="alert alert-danger")
        is_weevil = input.data_source() == "weevil"
        ref_note = (
            "\n\n*Paper Table 3 benchmark (Gallardo et al., 2020):* "
            "`sigma_hat = 2.6519`, `beta_hat = 2.8873`, `L = -218.7891`, `AIC = 441.5782`."
            if is_weevil
            else ""
        )
        return ui.markdown(
            f"- **Sample size n:** `{fit.n}` (mean = `{np.mean(data):.4f}`, var = `{np.var(data, ddof=1):.4f}`)\n"
            f"- **Initial guess (Method of Frequencies):** σ̃ = `{fit.initial_sigma:.4f}`, β̃ = `{fit.initial_beta:.4f}`\n"
            f"- **MLE σ̂ (SE):** `{fit.sigma:.4f}` (`{fit.se_sigma:.4f}`)\n"
            f"- **MLE β̂ (SE):** `{fit.beta:.4f}` (`{fit.se_beta:.4f}`)\n"
            f"- **Maximized Log-Likelihood L:** `{fit.log_likelihood:.4f}`\n"
            f"- **AIC:** `{fit.aic:.4f}` (converged = `{fit.converged}`)"
            + ref_note
        )

    @render.plot
    def plot_mle_fit():
        fit, data, err = mle_result()
        fig, ax = plt.subplots(figsize=(6, 3.4))
        if err is not None or fit is None or data is None:
            ax.set_axis_off()
            return fig
        k_max = max(int(np.max(data)), 3)
        ks = np.arange(0, k_max + 1)
        emp = np.array([np.mean(data == k) for k in ks])
        fitted = pmf(ks, fit.sigma, fit.beta)

        w = 0.38
        ax.bar(ks - w / 2, emp, width=w, alpha=0.8, color="#64748b", label="Observed Empirical")
        ax.bar(ks + w / 2, fitted, width=w, alpha=0.85, color="#2563eb", label="Fitted DGHN")
        ax.set_xticks(ks)
        ax.set_xlabel("Count k")
        ax.set_ylabel("Relative Frequency / Probability")
        ax.legend(frameon=False, fontsize=9)
        ax.grid(alpha=0.25, linestyle="--")
        fig.tight_layout()
        return fig

    @render.data_frame
    def tbl_mle_ci():
        fit, data, err = mle_result()
        if err is not None or fit is None or data is None:
            return pd.DataFrame()
        max_k = min(max(int(np.max(data)), 3), 10)
        rows = event_probabilities_with_ci(fit, max_k=max_k)
        obs_probs = [float(np.mean(data == k)) for k in range(max_k + 1)] + [
            float(np.mean(data >= max_k + 1))
        ]
        df = pd.DataFrame(
            {
                "Event": [r["event"] for r in rows],
                "Observed": np.round(obs_probs, 4),
                "DGHN Est.": np.round([r["estimate"] for r in rows], 4),
                "95% CI Low": np.round([r["ci_low"] for r in rows], 4),
                "95% CI High": np.round([r["ci_high"] for r in rows], 4),
            }
        )
        return render.DataGrid(df, width="100%")


app = App(app_ui, server)
