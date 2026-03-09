"""
model_comparison.py
-------------------
Formal comparison of FinBERT vs Loughran-McDonald dictionary
for the MENA Sentiment Index.

Implements a controlled comparison where both scoring methods
are applied to the same article corpus, and the resulting indices
are evaluated against the same benchmarks using identical
validation protocols. This isolates the contribution of the NLP
model from other pipeline components.

The comparison follows the methodology of Huang, Wang & Yang
(2023, §4), who compare FinBERT against dictionary methods on
matched samples of financial text. Our adaptation applies this
framework to the specific domain of GCC financial media.

Reported metrics:
    - First-difference Pearson correlation of both indices with each
      benchmark (primary metric; Granger & Newbold, 1974).
    - Granger causality results (number of significant lags).
    - Optimal lead (months) for each index-benchmark pair.
    - Cohen's kappa (Cohen, 1960) for classification agreement
      between the two methods.

References:
    Cohen, J. (1960). A Coefficient of Agreement for Nominal
    Scales. Educational and Psychological Measurement, 20(1), 37-46.

    Granger, C.W.J. & Newbold, P. (1974). Spurious Regressions
    in Econometrics. Journal of Econometrics, 2(2), 111-120.

    Huang, A.H., Wang, H., & Yang, Y. (2023). FinBERT: A Large
    Language Model for Extracting Information from Financial Text.
    Contemporary Accounting Research, 40(2), 806-841.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, Optional

from src.validation.benchmark_tests import (
    contemporaneous_correlation,
    first_difference_correlation,
    granger_causality_test,
    optimal_lead,
)

logger = logging.getLogger(__name__)


def classification_agreement(
    labels_a: pd.Series,
    labels_b: pd.Series,
) -> Dict[str, float]:
    """
    Compute classification agreement between two labelling methods.

    Reports raw agreement rate and Cohen's kappa, which adjusts
    for chance agreement (Cohen, 1960).

    Parameters
    ----------
    labels_a : pd.Series
        Labels from method A (e.g., FinBERT).
    labels_b : pd.Series
        Labels from method B (e.g., LM dictionary).

    Returns
    -------
    dict
        Keys: agreement_rate, cohens_kappa, n_obs.
    """
    aligned = pd.DataFrame({"a": labels_a, "b": labels_b}).dropna()
    n = len(aligned)
    if n == 0:
        return {"agreement_rate": np.nan, "cohens_kappa": np.nan, "n_obs": 0}

    agree = (aligned["a"] == aligned["b"]).sum()
    p_o = agree / n

    categories = set(aligned["a"].unique()) | set(aligned["b"].unique())
    p_e = sum(
        (aligned["a"] == c).mean() * (aligned["b"] == c).mean()
        for c in categories
    )

    kappa = 1.0 if p_e == 1.0 else (p_o - p_e) / (1 - p_e)

    return {
        "agreement_rate": round(p_o, 4),
        "cohens_kappa":   round(kappa, 4),
        "n_obs":          n,
    }


def compare_scoring_methods(
    articles: pd.DataFrame,
    benchmarks: Dict[str, pd.Series],
    sentiment_monthly_finbert: pd.Series,
    sentiment_monthly_lm: pd.Series,
) -> Dict[str, object]:
    """
    Full comparison of FinBERT vs Loughran-McDonald indices.

    Parameters
    ----------
    articles : pd.DataFrame
        Article-level data with both 'label' (FinBERT) and
        'lm_label' (LM dictionary) columns.
    benchmarks : dict
        Benchmark series for validation.
    sentiment_monthly_finbert : pd.Series
        Monthly sentiment index built from FinBERT scores.
    sentiment_monthly_lm : pd.Series
        Monthly sentiment index built from LM dictionary scores.

    Returns
    -------
    dict
        Nested comparison results.
    """
    results = {}

    # 1. Article-level classification agreement
    if "label" in articles.columns and "lm_label" in articles.columns:
        results["classification_agreement"] = classification_agreement(
            articles["label"], articles["lm_label"]
        )
        logger.info(
            f"  Classification agreement: "
            f"{results['classification_agreement']['agreement_rate']:.1%} "
            f"(kappa={results['classification_agreement']['cohens_kappa']:.3f})"
        )

    # 2. Tone correlation between methods
    if "tone" in articles.columns and "lm_tone" in articles.columns:
        tone_corr = articles[["tone", "lm_tone"]].dropna()
        if len(tone_corr) > 10:
            from scipy import stats
            r, p = stats.pearsonr(tone_corr["tone"], tone_corr["lm_tone"])
            results["tone_correlation"] = {
                "pearson_r": round(r, 4),
                "p_value":   round(p, 6),
                "n_obs":     len(tone_corr),
            }

    # 3. Benchmark validation comparison.
    # PRIMARY metric: first-difference correlation (Granger & Newbold, 1974).
    # Level correlations are susceptible to spurious inference for I(1) series
    # (equity indices, Brent crude). Using first differences for the winner
    # determination is consistent with the main validation protocol.
    benchmark_comparison = {}
    for name, bench in benchmarks.items():
        entry = {}

        is_price = name in ("DFM_Index", "Brent", "Tadawul")
        b_stat   = bench.pct_change().dropna() if is_price else bench.diff().dropna()
        fb_diff  = sentiment_monthly_finbert.diff().dropna()
        common_fb = fb_diff.index.intersection(b_stat.index)

        # FinBERT index vs benchmark
        fb_corr = first_difference_correlation(
            sentiment_monthly_finbert, bench, benchmark_is_price=is_price,
        )
        fb_lead = optimal_lead(
            fb_diff.reindex(common_fb), b_stat.reindex(common_fb), max_lag=12,
        )
        fb_granger = granger_causality_test(
            fb_diff.reindex(common_fb),
            b_stat.reindex(common_fb),
            max_lag=6,
        )

        # LM index vs benchmark (same protocol).
        # Guard: LM index may be empty/constant if GDELT pseudo-articles
        # have no title text for dictionary scoring.
        if sentiment_monthly_lm.empty or len(sentiment_monthly_lm.dropna()) < 10:
            lm_corr    = {"correlation": np.nan, "p_value": np.nan, "n_obs": 0}
            lm_lead    = {"optimal_lag": 0, "max_correlation": np.nan}
            lm_granger = pd.DataFrame()
        else:
            lm_corr = first_difference_correlation(
                sentiment_monthly_lm, bench, benchmark_is_price=is_price,
            )
            lm_diff   = sentiment_monthly_lm.diff().dropna()
            common_lm = lm_diff.index.intersection(b_stat.index)
            lm_lead   = optimal_lead(
                lm_diff.reindex(common_lm), b_stat.reindex(common_lm), max_lag=12,
            )
            lm_granger = granger_causality_test(
                lm_diff.reindex(common_lm),
                b_stat.reindex(common_lm),
                max_lag=6,
            )

        entry["finbert"] = {
            "correlation":  fb_corr,
            "optimal_lead": fb_lead,
            "granger_sig":  fb_granger["significant_5pct"].sum() if not fb_granger.empty else 0,
        }
        entry["lm_dictionary"] = {
            "correlation":  lm_corr,
            "optimal_lead": lm_lead,
            "granger_sig":  lm_granger["significant_5pct"].sum() if not lm_granger.empty else 0,
        }

        benchmark_comparison[name] = entry

    results["benchmark_comparison"] = benchmark_comparison
    return results


def format_comparison_table(comparison_results: Dict) -> pd.DataFrame:
    """
    Format comparison results into a presentation-ready table.

    Returns
    -------
    pd.DataFrame
        Columns: Benchmark, FinBERT_r, FinBERT_p, LM_r, LM_p,
        FinBERT_lead, LM_lead, FinBERT_Granger, LM_Granger, Winner.

    Notes
    -----
    Winner is determined by absolute first-difference Pearson r,
    consistent with the primary validation metric (Granger & Newbold, 1974).
    """
    rows = []
    bench_comp = comparison_results.get("benchmark_comparison", {})

    for name, entry in bench_comp.items():
        fb = entry.get("finbert", {})
        lm = entry.get("lm_dictionary", {})

        fb_r  = fb.get("correlation", {}).get("correlation", np.nan)
        fb_p  = fb.get("correlation", {}).get("p_value", np.nan)
        lm_r  = lm.get("correlation", {}).get("correlation", np.nan)
        lm_p  = lm.get("correlation", {}).get("p_value", np.nan)

        fb_lead = fb.get("optimal_lead", {}).get("optimal_lag", np.nan)
        lm_lead = lm.get("optimal_lead", {}).get("optimal_lag", np.nan)

        fb_gc = fb.get("granger_sig", 0)
        lm_gc = lm.get("granger_sig", 0)

        # Winner by absolute first-difference correlation
        if np.isnan(lm_r) and not np.isnan(fb_r):
            winner = "FinBERT"
        elif np.isnan(fb_r) and not np.isnan(lm_r):
            winner = "LM Dict"
        elif np.isnan(fb_r) and np.isnan(lm_r):
            winner = "N/A"
        else:
            winner = "FinBERT" if abs(fb_r) >= abs(lm_r) else "LM Dict"

        rows.append({
            "Benchmark":       name,
            "FinBERT_r":       fb_r,
            "FinBERT_p":       fb_p,
            "LM_r":            lm_r,
            "LM_p":            lm_p,
            "FinBERT_lead":    fb_lead,
            "LM_lead":         lm_lead,
            "FinBERT_Granger": f"{fb_gc}/6",
            "LM_Granger":      f"{lm_gc}/6",
            "Winner":          winner,
        })

    return pd.DataFrame(rows)
