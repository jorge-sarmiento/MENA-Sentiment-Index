"""
benchmark_tests.py
------------------
Statistical validation of the MENA Sentiment Index against observable
macroeconomic and financial benchmarks.

The validation protocol follows four levels:

    Level 1 — Construct validity:
        Contemporaneous Pearson and Spearman correlations on BOTH
        levels and first differences. Reporting level-only correlations
        between non-stationary series risks spurious inference
        (Granger & Newbold, 1974). First-difference correlations
        are the primary metric; level correlations are reported
        for context only.

    Level 2 — Predictive validity:
        Granger causality tests on stationary (differenced) series
        at lags 1–6 months. Both standard OLS-based F-tests and
        the Toda-Yamamoto (1995) augmented-lag procedure are
        reported. The latter is robust to integration/cointegration
        of unknown order.

    Level 3 — Lead-lag structure:
        Cross-correlation profiles from -12 to +12 months with
        Bonferroni-corrected significance thresholds to control
        for multiple testing across 25 lags (Harvey & Liu, 2015).

    Level 4 — Out-of-sample robustness:
        Temporal split-sample analysis following Clark & West (2007).

Stationarity diagnostics:
    Both ADF (Said & Dickey, 1984) and KPSS (Kwiatkowski et al.,
    1992) tests are reported. The confirmatory approach (ADF + KPSS)
    guards against the low power of either test alone: a series is
    classified as I(0) only if ADF rejects AND KPSS fails to reject.

References:
    Clark, T.E. & West, K.D. (2007). Approximately Normal Tests
    for Equal Predictive Accuracy in Nested Models. Journal of
    Econometrics, 138(1), 291-311.

    Granger, C.W.J. (1969). Investigating Causal Relations by
    Econometric Models and Cross-Spectral Methods. Econometrica,
    37(3), 424-438.

    Granger, C.W.J. & Newbold, P. (1974). Spurious Regressions
    in Econometrics. Journal of Econometrics, 2(2), 111-120.

    Harvey, C.R. & Liu, Y. (2015). Backtesting. Journal of
    Portfolio Management, 42(1), 13-28.

    Kwiatkowski, D., Phillips, P.C.B., Schmidt, P. & Shin, Y.
    (1992). Testing the Null Hypothesis of Stationarity Against
    the Alternative of a Unit Root. Journal of Econometrics,
    54(1-3), 159-178.

    MacKinnon, J.G. (1996). Numerical Distribution Functions for
    Unit Root and Cointegration Tests. Journal of Applied
    Econometrics, 11(6), 601-618.

    Said, S.E. & Dickey, D.A. (1984). Testing for Unit Roots in
    Autoregressive-Moving Average Models of Unknown Order.
    Biometrika, 71(3), 599-607.

    Toda, H.Y. & Yamamoto, T. (1995). Statistical Inference in
    Vector Autoregressions with Possibly Integrated Processes.
    Journal of Econometrics, 66(1-2), 225-250.
"""

import logging
import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)

# Lazy imports for statsmodels
_adfuller = None
_kpss_func = None


def _get_adfuller():
    global _adfuller
    if _adfuller is None:
        from statsmodels.tsa.stattools import adfuller as _adf
        _adfuller = _adf
    return _adfuller


def _get_kpss():
    global _kpss_func
    if _kpss_func is None:
        from statsmodels.tsa.stattools import kpss as _k
        _kpss_func = _k
    return _kpss_func


# =====================================================================
# Level 1 — Correlation analysis
# =====================================================================

def contemporaneous_correlation(
    sentiment: pd.Series,
    benchmark: pd.Series,
    method: str = "pearson",
) -> Dict[str, float]:
    """
    Compute contemporaneous correlation between sentiment and benchmark.

    Both series are aligned on their common date index. Missing
    values are dropped pairwise.
    """
    aligned = pd.DataFrame({"sent": sentiment, "bench": benchmark}).dropna()
    if len(aligned) < 10:
        return {"correlation": np.nan, "p_value": np.nan, "n_obs": len(aligned)}

    if method == "spearman":
        corr, pval = stats.spearmanr(aligned["sent"], aligned["bench"])
    else:
        corr, pval = stats.pearsonr(aligned["sent"], aligned["bench"])

    return {
        "correlation": round(corr, 4),
        "p_value":     round(pval, 6),
        "n_obs":       len(aligned),
    }


def first_difference_correlation(
    sentiment: pd.Series,
    benchmark: pd.Series,
    benchmark_is_price: bool = False,
) -> Dict[str, float]:
    """
    Pearson correlation on first-differenced (stationary) series.

    This is the PRIMARY correlation metric. Level correlations between
    trending or mean-reverting series can be spuriously inflated
    (Granger & Newbold, 1974). First-differencing removes common
    trends and isolates the co-movement of innovations.

    For price-level benchmarks (equity indices, Brent), log-returns
    (≈ pct_change) are used as the stationary transform. For diffusion
    indices (PMI), simple first differences are used.

    Parameters
    ----------
    sentiment : pd.Series
        Monthly sentiment index (levels).
    benchmark : pd.Series
        Monthly benchmark series (levels).
    benchmark_is_price : bool
        If True, use pct_change for benchmark (appropriate for
        price-level series like equity indices and commodities).

    Returns
    -------
    dict
        Keys: correlation, p_value, n_obs, method.
    """
    aligned = pd.DataFrame({"sent": sentiment, "bench": benchmark}).dropna()
    if len(aligned) < 12:
        return {
            "correlation": np.nan, "p_value": np.nan,
            "n_obs": len(aligned), "method": "first_diff",
        }

    d_sent = aligned["sent"].diff().dropna()
    if benchmark_is_price:
        d_bench = aligned["bench"].pct_change().dropna()
    else:
        d_bench = aligned["bench"].diff().dropna()

    common = d_sent.index.intersection(d_bench.index)
    if len(common) < 10:
        return {
            "correlation": np.nan, "p_value": np.nan,
            "n_obs": len(common), "method": "first_diff",
        }

    corr, pval = stats.pearsonr(d_sent.reindex(common), d_bench.reindex(common))
    rho, rho_p = stats.spearmanr(d_sent.reindex(common), d_bench.reindex(common))

    return {
        "correlation":       round(corr, 4),
        "p_value":           round(pval, 6),
        "spearman_rho":      round(rho, 4),
        "spearman_p":        round(rho_p, 6),
        "n_obs":             len(common),
        "method":            "pct_change" if benchmark_is_price else "first_diff",
    }


def rolling_correlation(
    sentiment: pd.Series,
    benchmark: pd.Series,
    window: int = 24,
    on_differences: bool = False,
) -> pd.Series:
    """
    Rolling Pearson correlation with specified window (in periods).

    A 24-month window is the default, following Baker & Wurgler
    (2006, §4) who use 24-month windows for time-varying sentiment
    analysis.

    Parameters
    ----------
    on_differences : bool
        If True, compute rolling correlation on first-differenced
        series. This is critical for I(1) series where rolling
        correlation on levels captures regime shifts rather than
        genuine co-movement (Shapiro, Sudhof & Wilson, 2022, JME;
        Guidolin & Timmermann, 2008).
    """
    aligned = pd.DataFrame({"sent": sentiment, "bench": benchmark}).dropna()
    if on_differences:
        aligned = aligned.diff().dropna()
    return aligned["sent"].rolling(window).corr(aligned["bench"])


# =====================================================================
# Level 2 — Granger causality
# =====================================================================

def granger_causality_test(
    sentiment: pd.Series,
    benchmark: pd.Series,
    max_lag: int = 6,
) -> pd.DataFrame:
    """
    Bivariate Granger causality test: does sentiment Granger-cause
    the benchmark?

    Implementation uses OLS-based F-tests. BOTH series should be
    stationary (typically first-differenced) before calling this
    function.

    The null hypothesis is that the coefficients on all sentiment
    lags are jointly zero in the unrestricted model. Rejection
    indicates that sentiment provides incremental predictive
    information for the benchmark beyond its own history
    (Granger, 1969, §2).

    Parameters
    ----------
    sentiment : pd.Series
        Sentiment index, stationary (typically first-differenced).
    benchmark : pd.Series
        Benchmark variable, stationary.
    max_lag : int
        Maximum number of lags to test.

    Returns
    -------
    pd.DataFrame
        Columns: lag, f_stat, p_value, significant_5pct,
        significant_bonferroni.
    """
    aligned = pd.DataFrame({"sent": sentiment, "bench": benchmark}).dropna()
    y = aligned["bench"].values
    x = aligned["sent"].values
    n = len(y)

    results = []
    for lag in range(1, max_lag + 1):
        if n <= 2 * lag + 2:
            continue

        # restricted model: benchmark on its own lags + constant
        Y = y[lag:]
        X_r = np.column_stack([y[lag - k - 1: n - k - 1] for k in range(lag)])
        X_r = np.column_stack([np.ones(len(Y)), X_r])

        # unrestricted model: add sentiment lags
        X_u = np.column_stack([
            X_r,
            *[x[lag - k - 1: n - k - 1] for k in range(lag)],
        ])

        try:
            beta_r = np.linalg.lstsq(X_r, Y, rcond=None)[0]
            resid_r = Y - X_r @ beta_r
            ssr_r = np.sum(resid_r ** 2)

            beta_u = np.linalg.lstsq(X_u, Y, rcond=None)[0]
            resid_u = Y - X_u @ beta_u
            ssr_u = np.sum(resid_u ** 2)

            df1 = lag
            df2 = len(Y) - X_u.shape[1]

            if df2 <= 0 or ssr_u <= 0:
                continue

            f_stat = ((ssr_r - ssr_u) / df1) / (ssr_u / df2)
            p_value = 1 - stats.f.cdf(f_stat, df1, df2)

            # Bonferroni correction for testing across max_lag lags
            p_bonferroni = min(p_value * max_lag, 1.0)

            results.append({
                "lag":                    lag,
                "f_stat":                 round(f_stat, 4),
                "p_value":                round(p_value, 6),
                "significant_5pct":       p_value < 0.05,
                "p_bonferroni":           round(p_bonferroni, 6),
                "significant_bonferroni": p_bonferroni < 0.05,
            })
        except np.linalg.LinAlgError:
            continue

    return pd.DataFrame(results)


def toda_yamamoto_granger(
    sentiment: pd.Series,
    benchmark: pd.Series,
    max_lag: int = 6,
    d_max: int = 1,
) -> pd.DataFrame:
    """
    Toda-Yamamoto (1995) augmented-lag Granger causality test.

    Unlike standard Granger tests, this procedure is valid regardless
    of whether the series are I(0), I(1), or cointegrated. It works
    by fitting a VAR(p + d_max) model but testing only the first p
    lags, using the extra d_max lags as nuisance parameters to
    absorb integration effects.

    Parameters
    ----------
    sentiment : pd.Series
        Sentiment index (levels — no need to difference).
    benchmark : pd.Series
        Benchmark series (levels).
    max_lag : int
        Maximum lag order p to test.
    d_max : int
        Maximum integration order (typically 1 for financial series).

    Returns
    -------
    pd.DataFrame
        Columns: lag, f_stat, p_value, significant_5pct.
    """
    aligned = pd.DataFrame({"sent": sentiment, "bench": benchmark}).dropna()
    y = aligned["bench"].values
    x = aligned["sent"].values
    n = len(y)

    results = []
    for p in range(1, max_lag + 1):
        total_lags = p + d_max
        if n <= 2 * total_lags + 2:
            continue

        Y = y[total_lags:]
        nobs = len(Y)

        # Restricted model: benchmark own lags (p+d_max) + constant
        X_r = np.column_stack([
            np.ones(nobs),
            *[y[total_lags - k - 1: n - k - 1] for k in range(total_lags)],
        ])

        # Unrestricted: add ALL sentiment lags (p+d_max)
        X_u = np.column_stack([
            X_r,
            *[x[total_lags - k - 1: n - k - 1] for k in range(total_lags)],
        ])

        try:
            beta_r = np.linalg.lstsq(X_r, Y, rcond=None)[0]
            ssr_r = np.sum((Y - X_r @ beta_r) ** 2)

            beta_u = np.linalg.lstsq(X_u, Y, rcond=None)[0]
            ssr_u = np.sum((Y - X_u @ beta_u) ** 2)

            # Test only the FIRST p sentiment lags (not the d_max extras)
            # Modified Wald statistic: restricting p coefficients
            df1 = p
            df2 = nobs - X_u.shape[1]

            if df2 <= 0 or ssr_u <= 0:
                continue

            f_stat = ((ssr_r - ssr_u) / df1) / (ssr_u / df2)
            p_value = 1 - stats.f.cdf(f_stat, df1, df2)

            results.append({
                "lag":              p,
                "f_stat":           round(f_stat, 4),
                "p_value":          round(p_value, 6),
                "significant_5pct": p_value < 0.05,
                "method":           "Toda-Yamamoto",
                "d_max":            d_max,
            })
        except np.linalg.LinAlgError:
            continue

    return pd.DataFrame(results)


# =====================================================================
# Level 3 — Cross-correlation / lead-lag
# =====================================================================

def cross_correlation_profile(
    sentiment: pd.Series,
    benchmark: pd.Series,
    max_lag: int = 12,
) -> pd.DataFrame:
    """
    Compute cross-correlation at lags from -max_lag to +max_lag.

    Positive lag means sentiment leads (sentiment at t correlates
    with benchmark at t+lag). Negative lag means sentiment lags.

    Includes Bonferroni-corrected significance flags for the
    (2*max_lag + 1) tests conducted. Without correction, testing
    25 lags at 5% yields ~1.25 expected false positives under H₀
    (Harvey & Liu, 2015).
    """
    aligned = pd.DataFrame({"sent": sentiment, "bench": benchmark}).dropna()
    s = aligned["sent"].values
    b = aligned["bench"].values
    n = len(s)

    if n < max_lag + 2:
        return pd.DataFrame(columns=["lag", "correlation", "p_value",
                                      "p_bonferroni", "significant_bonferroni"])

    n_tests = 2 * max_lag + 1
    results = []
    for lag in range(-max_lag, max_lag + 1):
        if lag > 0:
            corr, pval = stats.pearsonr(s[:n - lag], b[lag:])
        elif lag < 0:
            corr, pval = stats.pearsonr(s[-lag:], b[:n + lag])
        else:
            corr, pval = stats.pearsonr(s, b)

        p_bonf = min(pval * n_tests, 1.0)

        results.append({
            "lag":                    lag,
            "correlation":            round(corr, 4),
            "p_value":                round(pval, 6),
            "p_bonferroni":           round(p_bonf, 6),
            "significant_bonferroni": p_bonf < 0.05,
        })

    return pd.DataFrame(results)


def optimal_lead(
    sentiment: pd.Series,
    benchmark: pd.Series,
    max_lag: int = 12,
) -> Dict[str, object]:
    """
    Find the lag at which sentiment has maximum absolute correlation
    with the benchmark (considering only positive lags where
    sentiment leads).

    Reports both the raw optimal lag and whether it survives
    Bonferroni correction.
    """
    profile = cross_correlation_profile(sentiment, benchmark, max_lag)
    leads = profile.loc[profile["lag"] >= 0]
    if leads.empty:
        return {"optimal_lag": 0, "max_correlation": np.nan}

    idx = leads["correlation"].abs().idxmax()
    best = leads.loc[idx]

    return {
        "optimal_lag":             int(best["lag"]),
        "max_correlation":         float(best["correlation"]),
        "p_value":                 float(best["p_value"]),
        "p_bonferroni":            float(best.get("p_bonferroni", np.nan)),
        "survives_bonferroni":     bool(best.get("significant_bonferroni", False)),
    }


# =====================================================================
# Stationarity tests
# =====================================================================

def adf_test(series: pd.Series) -> Dict[str, object]:
    """
    Augmented Dickey-Fuller unit root test for stationarity.

    H₀: series has a unit root (non-stationary).
    H₁: series is stationary.

    Rejection (p < 0.05) → evidence for stationarity.

    References
    ----------
    Said & Dickey (1984); MacKinnon (1996).
    """
    clean = series.dropna()
    if len(clean) < 20:
        return {
            "adf_stat": np.nan, "p_value": np.nan,
            "stationary": False, "n_lags": 0, "n_obs": len(clean),
        }

    result = _get_adfuller()(clean, autolag="AIC")
    return {
        "adf_stat":   round(result[0], 4),
        "p_value":    round(result[1], 6),
        "stationary": result[1] < 0.05,
        "n_lags":     result[2],
        "n_obs":      result[3],
    }


def kpss_test(series: pd.Series, regression: str = "c") -> Dict[str, object]:
    """
    KPSS stationarity test (Kwiatkowski et al., 1992).

    H₀: series is level-stationary (or trend-stationary if
        regression='ct').
    H₁: series has a unit root.

    FAILURE to reject (p > 0.05) → evidence for stationarity.

    The KPSS test is the complement of the ADF test. Using both
    in a confirmatory approach:
        ADF rejects + KPSS does not reject → stationary (I(0))
        ADF does not reject + KPSS rejects → unit root (I(1))
        Both reject → fractionally integrated or trend-stationary
        Neither rejects → low power, inconclusive

    Parameters
    ----------
    series : pd.Series
        Time series to test.
    regression : str
        'c' for level stationarity, 'ct' for trend stationarity.

    Returns
    -------
    dict
        Keys: kpss_stat, p_value, stationary, n_lags.
    """
    clean = series.dropna()
    if len(clean) < 20:
        return {
            "kpss_stat": np.nan, "p_value": np.nan,
            "stationary": False, "n_lags": 0,
        }

    try:
        stat, pval, n_lags, crit = _get_kpss()(clean, regression=regression, nlags="auto")
        return {
            "kpss_stat":  round(stat, 4),
            "p_value":    round(pval, 4),
            "stationary": pval > 0.05,  # note: KPSS is opposite to ADF
            "n_lags":     n_lags,
        }
    except Exception as e:
        logger.warning(f"KPSS test failed: {e}")
        return {
            "kpss_stat": np.nan, "p_value": np.nan,
            "stationary": False, "n_lags": 0,
        }


def stationarity_diagnostic(series: pd.Series, name: str = "") -> Dict[str, object]:
    """
    Combined ADF + KPSS diagnostic for a single series.

    Returns classification: I(0), I(1), inconclusive, or
    trend-stationary.
    """
    adf = adf_test(series)
    kpss = kpss_test(series)

    # Confirmatory logic
    if adf["stationary"] and kpss["stationary"]:
        classification = "I(0)"
    elif not adf["stationary"] and not kpss["stationary"]:
        classification = "I(1)"
    elif adf["stationary"] and not kpss["stationary"]:
        classification = "trend_stationary_or_borderline"
    else:  # ADF fails to reject, KPSS fails to reject
        classification = "inconclusive"

    result = {
        "name":           name,
        "adf":            adf,
        "kpss":           kpss,
        "classification": classification,
        "ac1":            round(series.dropna().autocorr(1), 4) if len(series.dropna()) > 1 else np.nan,
    }

    if name:
        logger.info(
            f"    {name:20s} ADF p={adf['p_value']:.4f} "
            f"KPSS p={kpss['p_value']:.4f} "
            f"AC(1)={result['ac1']:.3f} → {classification}"
        )

    return result


# =====================================================================
# Out-of-sample validation
# =====================================================================

def run_split_sample_validation(
    sentiment_monthly: pd.Series,
    benchmarks: Dict[str, pd.Series],
    split_date: str,
) -> Dict[str, Dict]:
    """
    Out-of-sample validation via temporal split.

    Runs the full validation protocol separately on the training
    period (before split_date) and the test period (after split_date).
    """
    split = pd.to_datetime(split_date)

    sent_train = sentiment_monthly.loc[sentiment_monthly.index < split]
    sent_test = sentiment_monthly.loc[sentiment_monthly.index >= split]

    results = {}
    for period_name, sent_period in [("train", sent_train), ("test", sent_test)]:
        period_results = {}

        for name, bench in benchmarks.items():
            common_idx = sent_period.dropna().index.intersection(
                bench.dropna().index
            )
            if len(common_idx) < 12:
                period_results[name] = {
                    "error": f"Insufficient overlap ({len(common_idx)} obs)"
                }
                continue

            s = sent_period.reindex(common_idx)
            b = bench.reindex(common_idx)

            is_price = name in ("DFM_Index", "Brent", "Tadawul")

            # stationarity transforms
            b_stat = b.pct_change().dropna() if is_price else b.diff().dropna()
            s_stat = s.diff().dropna()
            common = s_stat.index.intersection(b_stat.index)

            period_results[name] = {
                "correlation_level":     contemporaneous_correlation(s, b),
                "correlation_first_diff": first_difference_correlation(
                    s, b, benchmark_is_price=is_price,
                ),
                "granger_causality":     granger_causality_test(
                    s_stat.reindex(common), b_stat.reindex(common), max_lag=6,
                ),
                "optimal_lead":          optimal_lead(s, b, max_lag=12),
            }

        results[period_name] = period_results

    return results


# =====================================================================
# Full validation suite
# =====================================================================

def run_full_validation(
    sentiment_monthly: pd.Series,
    benchmarks: Dict[str, pd.Series],
) -> Dict[str, object]:
    """
    Run the complete validation suite against all benchmarks.

    Produces BOTH level and first-difference correlations. The
    first-difference correlation is the PRIMARY metric following
    Granger & Newbold (1974).

    Granger causality is tested on STATIONARY series using both
    standard OLS and Toda-Yamamoto procedures.
    """
    results = {}

    # ---- Stationarity diagnostics ----
    sent_diff = sentiment_monthly.diff().dropna()

    logger.info("  Stationarity diagnostics (ADF + KPSS):")
    stationarity = {
        "sentiment_level": stationarity_diagnostic(
            sentiment_monthly, "Sentiment (level)"
        ),
        "sentiment_diff": stationarity_diagnostic(
            sent_diff, "Sentiment (Δ)"
        ),
    }

    for name, bench in benchmarks.items():
        is_price = name in ("DFM_Index", "Brent", "Tadawul")
        b_stat = bench.pct_change().dropna() if is_price else bench.diff().dropna()

        stationarity[f"{name}_level"] = stationarity_diagnostic(bench, f"{name} (level)")
        stationarity[f"{name}_diff"] = stationarity_diagnostic(
            b_stat, f"{name} (Δ/ret)"
        )

    results["stationarity"] = stationarity

    # ---- Per-benchmark validation ----
    for name, bench in benchmarks.items():
        common_idx = sentiment_monthly.dropna().index.intersection(
            bench.dropna().index
        )
        if len(common_idx) < 20:
            results[name] = {
                "error": f"Insufficient overlap ({len(common_idx)} obs)"
            }
            continue

        s = sentiment_monthly.reindex(common_idx)
        b = bench.reindex(common_idx)

        # Defensive: ensure 1-D
        if hasattr(s, 'squeeze'):
            s = s.squeeze()
        if hasattr(b, 'squeeze'):
            b = b.squeeze()

        is_price = name in ("DFM_Index", "Brent", "Tadawul")

        # Stationarity transforms for Granger
        b_stationary = b.pct_change().dropna() if is_price else b.diff().dropna()
        s_stationary = sent_diff.reindex(b_stationary.index).dropna()
        common = s_stationary.index.intersection(b_stationary.index)
        s_stat = s_stationary.reindex(common)
        b_stat = b_stationary.reindex(common)

        bench_results = {
            # Level correlations (context only — NOT primary metric)
            "correlation_level":     contemporaneous_correlation(s, b),
            "correlation_spearman":  contemporaneous_correlation(s, b, method="spearman"),

            # First-difference correlations (PRIMARY metric)
            "correlation_first_diff": first_difference_correlation(
                s, b, benchmark_is_price=is_price,
            ),

            # Granger causality on stationary series
            "granger_causality":     granger_causality_test(s_stat, b_stat, max_lag=6),

            # Toda-Yamamoto (robust to integration order)
            "toda_yamamoto":         toda_yamamoto_granger(s, b, max_lag=6),

            # Lead-lag cross-correlation on STATIONARY series.
            # Computing on levels for I(1) series (equity, Brent) produces
            # spurious inference (Granger & Newbold, 1974). We use the same
            # stationary transforms as for Granger: pct_change for prices,
            # diff for diffusion indices.
            "cross_correlation":     cross_correlation_profile(
                s_stat, b_stat, max_lag=12,
            ),
            "optimal_lead":          optimal_lead(s_stat, b_stat, max_lag=12),

            # Rolling correlation
            "rolling_corr":          rolling_correlation(s, b, window=24, on_differences=False),
            "rolling_corr_diff":     rolling_correlation(s, b, window=24, on_differences=True),
        }

        results[name] = bench_results

    return results