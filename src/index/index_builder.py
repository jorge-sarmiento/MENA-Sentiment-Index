"""
index_builder.py
----------------
Constructs the MENA Sentiment Index from article-level scores.

The aggregation follows a three-step procedure motivated by the
index construction methodology of Baker & Wurgler (2006) and
adapted for the characteristics of GCC media data:

    1. Daily cross-section:
       For each trading day, compute a confidence-weighted mean
       of article tones within each sector, discarding articles
       below the confidence floor. Confidence weighting follows
       Garcia (2013, §2), who weights newspaper column sentiment
       by the strength of the classification signal.

    2. Sector aggregation:
       Combine sector-level daily scores using fixed weights that
       reflect the GCC market-cap composition (MSCI GCC Countries
       Index, 2024). Fixed weights are preferred over estimated
       weights to avoid introducing estimation error in small
       cross-sections (DeMiguel, Garlappi & Uppal, 2009, §2).

    3. Temporal smoothing:
       Apply an exponentially weighted moving average (EWM) with
       a 14-day half-life to suppress day-to-day noise while
       preserving regime shifts. The half-life parameter follows
       Garcia (2013, §3). A simple rolling mean (21-day) is also
       computed as a robustness check.

The final index is rescaled to a 0-100 diffusion index centred
at 50 (neutral), following the PMI convention where one standard
deviation equals 15 index points. Index values are clipped to
[0, 100] to enforce declared bounds.

Normalization methods:
    - "expanding_zscore" (default): expanding-window z-score mapped
      to the 0-100 scale. Avoids look-ahead bias but cannot
      guarantee bounds in real-time for extreme observations.
      Post-hoc clipping enforces bounds.
    - "logistic": bounded sigmoid transform 100 / (1 + exp(-k*z))
      that guarantees (0, 100) bounds by construction. The
      steepness parameter k controls how sensitive the index is
      to deviations from the expanding mean.

References:
    Baker, M. & Wurgler, J. (2006). Investor Sentiment and the
    Cross-Section of Stock Returns. Journal of Finance, 61(4).

    DeMiguel, V., Garlappi, L., & Uppal, R. (2009). Optimal Versus
    Naive Diversification: How Inefficient is the 1/N Portfolio
    Strategy? Review of Financial Studies, 22(5), 1915-1953.

    Garcia, D. (2013). Sentiment During Recessions. Journal of
    Finance, 68(3), 1267-1300.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, Optional

from src.config import (
    SECTOR_WEIGHTS, CONFIDENCE_FLOOR,
    ROLLING_WINDOW_DAYS, EWM_HALFLIFE_DAYS,
    INDEX_CENTER, INDEX_SCALE,
    MIN_ARTICLES_PER_DAY,
)

logger = logging.getLogger(__name__)


def compute_daily_sector_scores(
    articles: pd.DataFrame,
    confidence_floor: float = CONFIDENCE_FLOOR,
) -> pd.DataFrame:
    """
    Aggregate article-level scores to daily sector means.

    Parameters
    ----------
    articles : pd.DataFrame
        Must contain columns: date, sector, tone, confidence.
    confidence_floor : float
        Minimum model confidence to include an article.

    Returns
    -------
    pd.DataFrame
        Pivot table with date index and sector columns, values
        are confidence-weighted daily mean tone.
    """
    filtered = articles.loc[articles["confidence"] >= confidence_floor].copy()

    # confidence-weighted tone (Garcia, 2013, §2)
    filtered["weighted_tone"] = filtered["tone"] * filtered["confidence"]

    grouped = filtered.groupby(["date", "sector"]).agg(
        tone_sum=("weighted_tone", "sum"),
        conf_sum=("confidence", "sum"),
        n_articles=("tone", "count"),
    ).reset_index()

    grouped["sector_score"] = grouped["tone_sum"] / grouped["conf_sum"]

    pivot = grouped.pivot_table(
        index="date", columns="sector", values="sector_score",
    )
    pivot = pivot.reindex(columns=list(SECTOR_WEIGHTS.keys()))
    return pivot


def compute_article_volume(
    articles: pd.DataFrame,
    confidence_floor: float = CONFIDENCE_FLOOR,
) -> pd.Series:
    """Daily article count after confidence filtering."""
    filtered = articles.loc[articles["confidence"] >= confidence_floor]
    return filtered.groupby("date").size().rename("article_volume")


def _rescale_expanding_zscore(s: pd.Series) -> pd.Series:
    """
    Rescale via expanding z-score → linear map to [0, 100].

    Uses expanding window (min 60 periods ≈ 3 months) to avoid
    look-ahead bias. The z-score is mapped linearly so that the
    expanding mean → 50 and one standard deviation → 15 index
    points.

    Post-hoc clipping to [0, 100] enforces declared bounds. This
    is necessary because the expanding window cannot anticipate
    future tail events (e.g., COVID-19 March 2020 produced z < -3
    before the expanding std had seen enough extreme observations).
    """
    mu = s.expanding(min_periods=60).mean()
    std = s.expanding(min_periods=60).std()
    std = std.replace(0, np.nan)
    z = (s - mu) / std
    raw_index = INDEX_CENTER + INDEX_SCALE * z
    return np.clip(raw_index, 0, 100)


def _rescale_logistic(s: pd.Series, steepness: float = 1.0) -> pd.Series:
    """
    Rescale via logistic (sigmoid) transform: bounded (0, 100).

    index = 100 / (1 + exp(-k * z))

    where z is the expanding z-score and k controls steepness.
    k=1.0 maps ±2σ to approximately [12, 88].
    k=0.7 maps ±2σ to approximately [20, 80] (recommended).

    This guarantees bounds by construction without clipping.
    """
    mu = s.expanding(min_periods=60).mean()
    std = s.expanding(min_periods=60).std()
    std = std.replace(0, np.nan)
    z = (s - mu) / std
    return 100.0 / (1.0 + np.exp(-steepness * z))


def build_composite_index(
    sector_scores: pd.DataFrame,
    article_volume: pd.Series,
    min_articles: int = MIN_ARTICLES_PER_DAY,
    normalization: str = "expanding_zscore",
) -> pd.DataFrame:
    """
    Build the composite sentiment index from sector scores.

    Equal-weight mean across sectors with available data on each day.
    Sector weights are not applied: since GDELT provides no sector tags,
    ~99% of observations land in 'unclassified'. Equal weighting avoids
    presenting nominal market-cap weights that never activate in practice.

    Parameters
    ----------
    sector_scores : pd.DataFrame
        Daily sector-level sentiment.
    article_volume : pd.Series
        Daily article count for quality filtering.
    min_articles : int
        Days with fewer articles are marked NaN.
    normalization : str
        "expanding_zscore" (default, with clipping) or "logistic".

    Returns
    -------
    pd.DataFrame
        Columns: raw_score, ema_score, sma_score, index_level,
        index_level_sma, index_level_smooth, article_volume.
    """
    # Equal-weight mean across sectors that have data on each day
    raw = sector_scores.mean(axis=1)
    raw.name = "raw_score"

    # mask low-volume days
    valid = article_volume.reindex(raw.index).fillna(0)
    raw = raw.where(valid >= min_articles)

    # temporal smoothing
    ema = raw.ewm(halflife=EWM_HALFLIFE_DAYS, min_periods=5).mean()
    ema.name = "ema_score"

    sma = raw.rolling(window=ROLLING_WINDOW_DAYS, min_periods=7).mean()
    sma.name = "sma_score"

    # rescale to 0-100 diffusion index
    if normalization == "logistic":
        rescale = lambda s: _rescale_logistic(s, steepness=0.7)
    else:
        rescale = _rescale_expanding_zscore

    index_fast = rescale(ema)      # EWM 14-day — reactive signal
    index_sma  = rescale(sma)      # SMA 21-day — medium-term signal

    # 90-day trailing mean of the normalized fast index.
    # Equivalent to a ~3-month smoothing of the daily series,
    # consistent with BBVA Research Economic Watch convention
    # of using a 3-month trailing average to reduce spurious
    # volatility while preserving the business-cycle signal.
    # Applied post-normalization so the 0-100 scale is preserved.
    index_smooth = index_fast.rolling(window=90, min_periods=30).mean()

    result = pd.DataFrame({
        "raw_score":          raw,
        "ema_score":          ema,
        "sma_score":          sma,
        "index_level":        index_fast,
        "index_level_sma":    index_sma,
        "index_level_smooth": index_smooth,
        "article_volume":     valid,
    })

    # Log bounds enforcement stats
    if normalization == "expanding_zscore":
        n_clipped_low = (result["index_level"] == 0).sum()
        n_clipped_high = (result["index_level"] == 100).sum()
        if n_clipped_low + n_clipped_high > 0:
            logger.info(
                f"  Bounds enforcement: {n_clipped_low} clipped to 0, "
                f"{n_clipped_high} clipped to 100"
            )

    return result


def build_composite_index_from_tone(
    articles: pd.DataFrame,
    tone_column: str = "tone",
    confidence_column: str = "confidence",
    normalization: str = "expanding_zscore",
) -> pd.DataFrame:
    """
    Build a composite index from a specified tone column.

    This is used for the LM dictionary comparison: pass
    tone_column='lm_tone' and confidence_column='lm_confidence'
    to build an index from dictionary-based scores.
    """
    df = articles.copy()
    df["tone"] = df[tone_column]
    df["confidence"] = df[confidence_column]

    sector_daily = compute_daily_sector_scores(df)
    volume = compute_article_volume(df)
    return build_composite_index(sector_daily, volume, normalization=normalization)


def compute_sector_decomposition(articles: pd.DataFrame) -> pd.DataFrame:
    """
    Monthly sector-level sentiment for decomposition charts.

    Uses confidence-weighted mean tone (Garcia, 2013, §2) for methodological
    consistency with compute_daily_sector_scores. Simple unweighted means
    give equal influence to ambiguous articles (low confidence) and clear
    signals (high confidence), which is inconsistent with the primary index.
    """
    filtered = articles.loc[articles["confidence"] >= CONFIDENCE_FLOOR].copy()
    filtered["month"] = filtered["date"].dt.to_period("M").dt.to_timestamp()
    filtered["weighted_tone"] = filtered["tone"] * filtered["confidence"]

    agg = filtered.groupby(["month", "sector"]).agg(
        tone_sum=("weighted_tone", "sum"),
        conf_sum=("confidence", "sum"),
    )
    agg["sector_score"] = agg["tone_sum"] / agg["conf_sum"].replace(0, np.nan)
    monthly = agg["sector_score"].unstack()
    return monthly.reindex(columns=list(SECTOR_WEIGHTS.keys()))


def compute_country_scores(articles: pd.DataFrame) -> pd.DataFrame:
    """
    Monthly sentiment by GCC country.

    Uses confidence-weighted mean tone (Garcia, 2013, §2), consistent
    with the primary index aggregation methodology.
    """
    filtered = articles.loc[articles["confidence"] >= CONFIDENCE_FLOOR].copy()
    filtered["month"] = filtered["date"].dt.to_period("M").dt.to_timestamp()
    filtered["weighted_tone"] = filtered["tone"] * filtered["confidence"]

    agg = filtered.groupby(["month", "country"]).agg(
        tone_sum=("weighted_tone", "sum"),
        conf_sum=("confidence", "sum"),
    )
    agg["country_score"] = agg["tone_sum"] / agg["conf_sum"].replace(0, np.nan)
    return agg["country_score"].unstack()


def compute_variable_importance(
    articles: pd.DataFrame,
    index_df: pd.DataFrame,
    sector_monthly: pd.DataFrame = None,
    country_scores: pd.DataFrame = None,
) -> dict:
    """
    Compute nominal and effective variable importance for the composite index.

    Returns
    -------
    dict with keys:
        nominal_sector_weights   : design weights from config (SECTOR_WEIGHTS)
        effective_sector_obs     : empirical share of observations per sector
        country_correlations     : Pearson r and p-value per GCC country
        sector_correlations      : Pearson r and p-value per sector

    Methodology:
        Effective observation weight follows the spirit of Lindeman,
        Merenda & Gold (1980) on dominance analysis: a variable's
        realized influence equals its share of the data it supplies,
        not the nominal weight assigned to it at design time.

        Country contributions use Pearson r as a normalized covariance
        decomposition: corr(x_c, y) ∝ cov(x_c, y) / σ(y) (Grömping,
        2007, §2 on relative importance metrics).

    Reference:
        Grömping, U. (2007). Estimators of Relative Importance in Linear
        Regression Based on Variance Decomposition. The American
        Statistician, 61(2), 139-147.
    """
    from scipy import stats as _scipy_stats

    sent_monthly = index_df["index_level"].resample("MS").mean().dropna()

    result = {
        "effective_sector_obs": {},
        "country_correlations": {},
        "sector_correlations": {},
    }

    # --- Effective observation share per sector ---
    filtered = articles.loc[articles["confidence"] >= CONFIDENCE_FLOOR]
    if len(filtered) > 0:
        obs_counts = filtered.groupby("sector").size()
        total = obs_counts.sum()
        for sector, n in obs_counts.items():
            result["effective_sector_obs"][sector] = float(n / total) if total > 0 else 0.0

    # --- Country correlations with composite index ---
    if country_scores is not None and not country_scores.empty:
        for col in country_scores.columns:
            series = country_scores[col].dropna()
            common = series.index.intersection(sent_monthly.index)
            if len(common) >= 12:
                r, p = _scipy_stats.pearsonr(
                    series.reindex(common),
                    sent_monthly.reindex(common),
                )
                result["country_correlations"][col] = {
                    "r": float(r),
                    "p": float(p),
                    "n": int(len(common)),
                }

    # --- Sector correlations with composite index ---
    if sector_monthly is not None and not sector_monthly.empty:
        for col in sector_monthly.columns:
            series = sector_monthly[col].dropna()
            common = series.index.intersection(sent_monthly.index)
            if len(common) >= 12:
                r, p = _scipy_stats.pearsonr(
                    series.reindex(common),
                    sent_monthly.reindex(common),
                )
                result["sector_correlations"][col] = {
                    "r": float(r),
                    "p": float(p),
                    "n": int(len(common)),
                }

    return result
