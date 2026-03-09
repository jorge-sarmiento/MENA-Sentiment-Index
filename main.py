"""
main.py
-------
Orchestration pipeline for the MENA Sentiment Index.

Executes the full pipeline in eight steps:
    1. Data ingestion (GDELT historical + RSS current)
    2. NLP scoring (FinBERT for RSS) + LM dictionary baseline
    3. Composite index construction with EWM smoothing
    4. Benchmark loading (PMI + equity + commodity)
    5. Statistical validation (correlation, Granger, lead-lag,
       out-of-sample split, model comparison)
    6. Regime detection (Gaussian HMM)
    7. Institutional-quality visualisation (9 chart types)
    8. Series export to CSV

Methodology note:
    The historical backbone of this index (2017–present) is the
    GDELT DOC API timelinetone, which returns a GDELT-computed
    daily average tone score per query. This is NOT FinBERT
    output — GDELT tone is computed by GDELT's own internal
    NLP pipeline from the full article text. FinBERT is applied
    only to RSS articles collected in real-time, which represent
    the forward-looking component of the index.

    This two-source architecture is intentional: GDELT provides
    a stable, high-coverage historical backbone with ~3,000+
    daily observations per country since 2017, while FinBERT
    provides higher-quality sentiment scoring for the real-time
    overlay. Both layers contribute to the composite index.

Usage:
    python main.py

Author: Jorge Sarmiento Laya
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
from datetime import datetime

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-22s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M",
)
logger = logging.getLogger("mena_sentiment")


# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
from src.config import (
    START_DATE, END_DATE, SECTOR_WEIGHTS, BENCHMARK_TICKERS,
    FINBERT_MODEL_ID, COLORS, OOS_SPLIT_DATE,
    GDELT_TONE_NORMALIZATION, SECTOR_KEYWORDS,
)
from src.data.gdelt_collector import backfill_gdelt
from src.data.rss_collector import collect_rss
from src.data.market_data import fetch_all_benchmarks
from src.nlp.sentiment_engine import score_articles, classify_sector
from src.nlp.lm_dictionary import score_articles_lm
from src.index.index_builder import (
    compute_daily_sector_scores,
    compute_article_volume,
    build_composite_index,
    build_composite_index_from_tone,
    compute_sector_decomposition,
    compute_country_scores,
    compute_variable_importance,
)
from src.validation.benchmark_tests import (
    run_full_validation,
    run_split_sample_validation,
)
from src.validation.model_comparison import (
    compare_scoring_methods,
    format_comparison_table,
)
from src.analysis.regime_detector import fit_regime_model
from src.visualization.plots import (
    plot_dashboard,
    plot_sector_heatmap,
    plot_cross_correlation,
    plot_granger_results,
    plot_country_breakdown,
    plot_rolling_correlation,
    plot_regime_overlay,
    plot_model_comparison,
    plot_validation_summary,
    plot_crisis_timeline,
    plot_variable_importance,
    plot_bbva_style,
)


# ---------------------------------------------------------------------------
# Output directories
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR  = os.path.join(BASE_DIR, "outputs")
FIG_DIR  = os.path.join(OUT_DIR, "figures")
SER_DIR  = os.path.join(OUT_DIR, "series")
VAL_DIR  = os.path.join(OUT_DIR, "validation")

for d in [FIG_DIR, SER_DIR, VAL_DIR]:
    os.makedirs(d, exist_ok=True)


# =========================================================================
# Pipeline steps
# =========================================================================

def _classify_gdelt_sector(country: str, tone: float) -> str:
    """
    Assign a sector to a GDELT observation via country-sector priors.

    Since GDELT timelinetone provides aggregated daily tone (not
    individual article text), we cannot perform keyword-based sector
    classification. Instead, each country-day observation is assigned
    to the 'unclassified' sector, which carries the unclassified
    sector weight in the composite index.

    This is methodologically honest: GDELT tone reflects the aggregate
    media tone about each country's economy, without sector
    decomposition. Sector decomposition is only meaningful for
    article-level data (RSS feed articles scored with FinBERT).

    Returns
    -------
    str
        Always 'unclassified' for GDELT observations.
    """
    return "unclassified"


def step_1_load_data() -> tuple:
    """
    Ingest article-level data from GDELT and RSS feeds.

    Architecture:
        GDELT (historical backbone): Daily average tone from the
        GDELT DOC API timelinetone mode. Returns one aggregated
        tone value per country per day, computed by GDELT's
        internal NLP over all articles matching the query. These
        are NOT FinBERT scores — they are GDELT native tone values
        on an unbounded scale (empirically [-8, +10]).

        RSS (real-time overlay): Individual article titles collected
        from MENAFN, Reuters, and Google News feeds. These ARE
        scored by FinBERT and classified by sector.

    Returns
    -------
    tuple
        (articles_df, gdelt_raw_df)
    """
    logger.info("=" * 60)
    logger.info("STEP 1: DATA INGESTION")
    logger.info("=" * 60)

    # 1. Historical backbone from GDELT Timeline API
    logger.info("")
    logger.info("  [1/3] GDELT historical tone timelines...")
    logger.info("        Source: GDELT DOC API v2, timelinetone mode")
    logger.info("        Note: These are GDELT-computed aggregate tone values,")
    logger.info("              not FinBERT scores. One value per country per day.")
    gdelt_df = backfill_gdelt(
        start_date=START_DATE,
        end_date=END_DATE,
        sleep_seconds=30.0,
    )

    # 2. Current articles from RSS feeds
    logger.info("")
    logger.info("  [2/3] RSS feed collection (current articles)...")
    try:
        rss_df = collect_rss(sleep_seconds=2.0)
    except ImportError as e:
        logger.warning(f"  RSS skipped: {e}")
        rss_df = pd.DataFrame()

    # 3. NLP scoring of RSS articles
    rss_articles = pd.DataFrame()
    if not rss_df.empty:
        logger.info("")
        logger.info("  [3/3] NLP scoring (FinBERT — applied to RSS articles only)...")
        rss_articles = score_articles(rss_df)
    else:
        logger.info("  [3/3] No RSS articles collected, skipping FinBERT scoring")

    # ---- Convert GDELT timeline to article-compatible format ----
    # GDELT timelinetone returns daily average tone per country
    # (pre-aggregated by GDELT). Each country-day observation
    # becomes a single pseudo-article in the 'unclassified' sector.
    #
    # IMPORTANT: Unlike earlier versions, we do NOT broadcast each
    # tone value across all sectors. This was creating a spurious
    # sector decomposition where all sectors showed identical values.
    # Instead, GDELT observations enter the composite index through
    # the 'unclassified' sector weight only.
    gdelt_articles = pd.DataFrame()
    if not gdelt_df.empty:
        # ---- Normalisation ----
        method = GDELT_TONE_NORMALIZATION
        logger.info(f"  GDELT tone normalisation: {method}")

        gdelt_df["gdelt_tone"] = 0.0

        for country in gdelt_df["country"].unique():
            mask = gdelt_df["country"] == country
            raw = gdelt_df.loc[mask, "gdelt_tone_raw"]

            if method == "minmax":
                lo, hi = raw.min(), raw.max()
                spread = hi - lo
                if spread > 0:
                    gdelt_df.loc[mask, "gdelt_tone"] = (
                        2.0 * (raw - lo) / spread - 1.0
                    )
                logger.info(
                    f"    {country}: raw [{lo:.2f}, {hi:.2f}] → "
                    f"minmax [-1.00, 1.00]"
                )

            elif method == "zscore":
                mu, sigma = raw.mean(), raw.std()
                if sigma > 0:
                    gdelt_df.loc[mask, "gdelt_tone"] = (raw - mu) / sigma
                norm = gdelt_df.loc[mask, "gdelt_tone"]
                logger.info(
                    f"    {country}: raw μ={mu:.2f}, σ={sigma:.2f} → "
                    f"z [{norm.min():.2f}, {norm.max():.2f}]"
                )

            else:
                raise ValueError(
                    f"Unknown normalisation method: {method}. "
                    f"Use 'minmax' or 'zscore'."
                )

        # ---- Create one pseudo-article per country-day ----
        # Each enters the 'unclassified' sector only.
        rows = []
        for _, row in gdelt_df.iterrows():
            tone = row["gdelt_tone"]
            rows.append({
                "date":        row["date"],
                "title":       "",          # no article text available
                "tone":        tone,
                "confidence":  1.0,         # GDELT tone is deterministic
                "sector":      "unclassified",
                "country":     row["country"],
                "source_lang": "en",
                "language":    "en",
                "source":      "GDELT",
                "label":       "positive" if tone > 0 else (
                               "negative" if tone < 0 else "neutral"),
            })
        gdelt_articles = pd.DataFrame(rows)

        n_unique_days = gdelt_df.groupby("country")["date"].nunique()
        logger.info(f"  GDELT → {len(gdelt_articles):,} observations "
                    f"({len(gdelt_df['country'].unique())} countries × "
                    f"~{int(n_unique_days.mean())} days each)")
        logger.info(f"  Note: GDELT observations enter index via "
                    f"'unclassified' sector weight ({SECTOR_WEIGHTS.get('unclassified', 0.1):.0%})")

    # combine
    parts = [p for p in [gdelt_articles, rss_articles] if not p.empty]
    if parts:
        articles = pd.concat(parts, ignore_index=True)
        articles["date"] = pd.to_datetime(articles["date"])
    else:
        logger.error("  No data from GDELT or RSS. Cannot proceed.")
        raise SystemExit(1)

    n_total = len(articles)
    n_gdelt = len(gdelt_articles) if not gdelt_articles.empty else 0
    n_rss = len(rss_articles) if not rss_articles.empty else 0
    logger.info(f"  Articles loaded: {n_total:,} "
                f"(GDELT: {n_gdelt:,}, RSS/FinBERT: {n_rss:,})")
    logger.info(f"  Date range: {articles['date'].min()} to {articles['date'].max()}")

    return articles, gdelt_df


def step_2_score_lm(articles: pd.DataFrame) -> pd.DataFrame:
    """
    Add Loughran-McDonald baseline scores for model comparison.

    NOTE: LM dictionary scoring requires article text (title).
    GDELT pseudo-articles have empty titles, so LM scores will
    be zero for the historical backbone. The LM comparison is
    therefore valid only for the RSS article subset.
    """
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 2: LOUGHRAN-MCDONALD BASELINE SCORING")
    logger.info("=" * 60)

    n_with_title = (articles["title"].fillna("").str.len() > 0).sum()
    n_empty = len(articles) - n_with_title
    logger.info(f"  Articles with text: {n_with_title:,}")
    logger.info(f"  Articles without text (GDELT): {n_empty:,}")
    if n_empty > 0:
        logger.info(f"  Note: LM scores will be 0.0 for GDELT observations "
                    f"(no article text available). LM comparison is valid "
                    f"only for the {n_with_title:,} RSS articles.")

    articles = score_articles_lm(articles)
    return articles


def step_3_build_index(articles: pd.DataFrame) -> dict:
    """
    Construct composite index and decompositions.
    """
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 3: INDEX CONSTRUCTION")
    logger.info("=" * 60)

    # FinBERT-based index (primary)
    sector_daily = compute_daily_sector_scores(articles)
    volume = compute_article_volume(articles)
    index_df = build_composite_index(sector_daily, volume)
    logger.info(f"  Composite index: {len(index_df)} trading days")

    # LM dictionary-based index (baseline — RSS articles only)
    index_lm = build_composite_index_from_tone(
        articles, tone_column="lm_tone", confidence_column="lm_confidence",
    )
    logger.info(f"  LM dictionary index: {len(index_lm)} trading days")

    # decompositions
    sector_monthly = compute_sector_decomposition(articles)
    country_scores = compute_country_scores(articles)

    # Log sector decomposition quality
    if not sector_monthly.empty:
        n_uniform = 0
        for _, row in sector_monthly.iterrows():
            vals = row.dropna().unique()
            if len(vals) <= 1:
                n_uniform += 1
        if n_uniform > 0:
            logger.warning(
                f"  Sector decomposition: {n_uniform}/{len(sector_monthly)} "
                f"months have uniform values across sectors. "
                f"This is expected when GDELT (single tone per country) "
                f"dominates the article pool."
            )

    last_valid = index_df["index_level"].dropna()
    if len(last_valid) > 0:
        logger.info(f"  Latest index level: {last_valid.iloc[-1]:.1f}")
        logger.info(f"  Historical mean:    {last_valid.mean():.1f}")
        logger.info(f"  Index range:        [{last_valid.min():.1f}, {last_valid.max():.1f}]")

    return {
        "index_df":        index_df,
        "index_lm":        index_lm,
        "sector_monthly":  sector_monthly,
        "country_scores":  country_scores,
    }


def step_4_load_benchmarks() -> dict:
    """
    Load all benchmark series (PMI + market data).
    """
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 4: BENCHMARK LOADING")
    logger.info("=" * 60)

    benchmarks = fetch_all_benchmarks(start=START_DATE, end=END_DATE)
    return benchmarks


def step_5_validate(
    index_df: pd.DataFrame,
    index_lm: pd.DataFrame,
    articles: pd.DataFrame,
    benchmarks: dict,
    gdelt_raw: pd.DataFrame = None,
) -> dict:
    """
    Run full validation suite including:
    - Level AND first-difference correlations (Granger & Newbold, 1974)
    - ADF + KPSS stationarity diagnostics
    - Granger causality (standard + Toda-Yamamoto)
    - Lead-lag with Bonferroni correction
    - Out-of-sample split-sample
    - FinBERT vs LM model comparison
    - Normalization robustness check
    """
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 5: VALIDATION")
    logger.info("=" * 60)

    # resample to monthly
    sent_monthly = index_df["index_level"].resample("MS").mean().dropna()
    sent_monthly_lm = index_lm["index_level"].resample("MS").mean().dropna()

    # 5a. Full-sample validation (now includes first-diff correlations)
    logger.info("  [5a] Full-sample validation...")
    logger.info("        Primary metric: first-difference correlations")
    logger.info("        (Granger & Newbold, 1974)")
    val_results = run_full_validation(sent_monthly, benchmarks)

    # Log key results
    logger.info("")
    logger.info("  Correlation summary (level vs first-difference):")
    for name, res in val_results.items():
        if name == "stationarity" or "error" in res:
            continue
        r_level = res.get("correlation_level", {}).get("correlation", np.nan)
        fd = res.get("correlation_first_diff", {})
        r_diff = fd.get("correlation", np.nan)
        p_diff = fd.get("p_value", np.nan)
        rho = fd.get("spearman_rho", np.nan)
        sig = "***" if p_diff < 0.001 else "**" if p_diff < 0.01 else "*" if p_diff < 0.05 else ""
        logger.info(
            f"    {name:15s}  level r={r_level:+.3f}  "
            f"Δ r={r_diff:+.3f}{sig}  "
            f"Δ ρ={rho:+.3f}"
        )

    # 5b. Out-of-sample validation
    logger.info("")
    logger.info(f"  [5b] Out-of-sample split at {OOS_SPLIT_DATE}...")
    oos_results = run_split_sample_validation(
        sent_monthly, benchmarks, split_date=OOS_SPLIT_DATE,
    )

    # 5c. Model comparison (FinBERT vs LM)
    logger.info("")
    logger.info("  [5c] Model comparison: FinBERT/GDELT tone vs LM dictionary...")
    model_comp = compare_scoring_methods(
        articles, benchmarks, sent_monthly, sent_monthly_lm,
    )
    comp_table = format_comparison_table(model_comp)
    logger.info("\n  Model comparison summary:")
    for _, row in comp_table.iterrows():
        fb_r = row['FinBERT_r']
        lm_r = row['LM_r']
        fb_str = f"{fb_r:+.3f}" if not np.isnan(fb_r) else "  N/A"
        lm_str = f"{lm_r:+.3f}" if not np.isnan(lm_r) else "  N/A"
        logger.info(f"    {row['Benchmark']:15s}  "
                    f"Primary r={fb_str}  "
                    f"LM r={lm_str}  "
                    f"Winner={row['Winner']}")

    # ------------------------------------------------------------------
    # 5d. Normalization robustness: daily-z vs monthly-z
    # ------------------------------------------------------------------
    norm_comparison = {}
    if gdelt_raw is not None and not gdelt_raw.empty:
        logger.info("")
        logger.info("  [5d] Normalization robustness: daily-z vs monthly-z...")

        from scipy import stats as scipy_stats

        # Build Method B: monthly-z index
        tone_col = "gdelt_tone_raw" if "gdelt_tone_raw" in gdelt_raw.columns else "gdelt_tone"
        raw = gdelt_raw[["date", "country", tone_col]].copy()
        raw["month"] = raw["date"].dt.to_period("M").dt.to_timestamp()

        monthly_country = raw.groupby(["month", "country"])[tone_col].mean().unstack()
        monthly_z = (monthly_country - monthly_country.mean()) / monthly_country.std()
        monthly_index_b = monthly_z.mean(axis=1).dropna()

        mu_exp = monthly_index_b.expanding(min_periods=6).mean()
        std_exp = monthly_index_b.expanding(min_periods=6).std().replace(0, np.nan)
        from src.config import INDEX_CENTER, INDEX_SCALE
        method_b_rescaled = INDEX_CENTER + INDEX_SCALE * (monthly_index_b - mu_exp) / std_exp
        method_b_rescaled = method_b_rescaled.dropna()
        method_b_rescaled.name = "monthly_z_index"

        logger.info(f"    Method A (daily-z → monthly): {len(sent_monthly)} obs")
        logger.info(f"    Method B (monthly-z):          {len(method_b_rescaled)} obs")

        norm_rows = []
        for bname, bench in benchmarks.items():
            common_a = sent_monthly.index.intersection(bench.index)
            if len(common_a) >= 10:
                r_a, p_a = scipy_stats.pearsonr(
                    sent_monthly.reindex(common_a),
                    bench.reindex(common_a),
                )
            else:
                r_a, p_a = np.nan, np.nan

            common_b = method_b_rescaled.index.intersection(bench.index)
            if len(common_b) >= 10:
                r_b, p_b = scipy_stats.pearsonr(
                    method_b_rescaled.reindex(common_b),
                    bench.reindex(common_b),
                )
            else:
                r_b, p_b = np.nan, np.nan

            norm_rows.append({
                "Benchmark":       bname,
                "r_daily_z":       round(r_a, 4),
                "p_daily_z":       round(p_a, 4),
                "n_daily_z":       len(common_a),
                "r_monthly_z":     round(r_b, 4),
                "p_monthly_z":     round(p_b, 4),
                "n_monthly_z":     len(common_b),
                "delta_r":         round(r_b - r_a, 4) if not (np.isnan(r_a) or np.isnan(r_b)) else np.nan,
            })

            if not (np.isnan(r_a) or np.isnan(r_b)):
                logger.info(
                    f"    {bname:15s}  "
                    f"daily-z r={r_a:+.3f}  monthly-z r={r_b:+.3f}  "
                    f"Δ={r_b - r_a:+.4f}"
                )
            else:
                logger.info(f"    {bname:15s}  insufficient data for comparison")

        norm_comparison = {
            "table":              pd.DataFrame(norm_rows),
            "method_b_monthly":   method_b_rescaled,
        }

        norm_csv = os.path.join(VAL_DIR, "normalization_comparison.csv")
        pd.DataFrame(norm_rows).to_csv(norm_csv, index=False)
        logger.info(f"    Saved → {norm_csv}")

    # ---- Summary table ----
    # Reports BOTH level and first-difference correlations
    summary_rows = []
    for name, res in val_results.items():
        if name == "stationarity":
            continue
        if isinstance(res, dict) and "error" in res:
            continue

        corr_level = res.get("correlation_level", {})
        corr_diff  = res.get("correlation_first_diff", {})
        lead_info  = res.get("optimal_lead", {})
        granger    = res.get("granger_causality", pd.DataFrame())
        ty_granger = res.get("toda_yamamoto", pd.DataFrame())

        n_sig = granger["significant_5pct"].sum() if not granger.empty else 0
        n_sig_bonf = granger["significant_bonferroni"].sum() if (
            not granger.empty and "significant_bonferroni" in granger.columns
        ) else 0
        n_ty_sig = ty_granger["significant_5pct"].sum() if not ty_granger.empty else 0

        summary_rows.append({
            "Benchmark":             name,
            # Level correlations (for context)
            "Pearson_r_level":       corr_level.get("correlation", np.nan),
            "p_value_level":         corr_level.get("p_value", np.nan),
            # First-difference correlations (PRIMARY)
            "Pearson_r_diff":        corr_diff.get("correlation", np.nan),
            "p_value_diff":          corr_diff.get("p_value", np.nan),
            "Spearman_rho_diff":     corr_diff.get("spearman_rho", np.nan),
            # Lead-lag
            "Optimal_Lead_m":        lead_info.get("optimal_lag", np.nan),
            "Lead_r":                lead_info.get("max_correlation", np.nan),
            "Lead_survives_Bonf":    lead_info.get("survives_bonferroni", False),
            # Granger (standard)
            "Granger_sig":           f"{n_sig}/{len(granger)}",
            "Granger_sig_Bonf":      f"{n_sig_bonf}/{len(granger)}",
            # Toda-Yamamoto
            "TY_Granger_sig":        f"{n_ty_sig}/{len(ty_granger)}",
            # LEGACY: keep Pearson_r for backward compatibility
            "Pearson_r":             corr_level.get("correlation", np.nan),
        })

    summary_df = pd.DataFrame(summary_rows)

    # ---- Export stationarity diagnostics ----
    station = val_results.get("stationarity", {})
    station_rows = []
    for key, diag in station.items():
        if isinstance(diag, dict) and "adf" in diag:
            station_rows.append({
                "Series":           diag.get("name", key),
                "ADF_stat":         diag["adf"]["adf_stat"],
                "ADF_p":            diag["adf"]["p_value"],
                "KPSS_stat":        diag["kpss"]["kpss_stat"],
                "KPSS_p":           diag["kpss"]["p_value"],
                "AC(1)":            diag.get("ac1", np.nan),
                "Classification":   diag["classification"],
            })
    if station_rows:
        station_df = pd.DataFrame(station_rows)
        station_df.to_csv(os.path.join(VAL_DIR, "stationarity_diagnostics.csv"), index=False)
        logger.info(f"  Stationarity diagnostics saved")

    return {
        "full_results":     val_results,
        "oos_results":      oos_results,
        "model_comparison": model_comp,
        "comp_table":       comp_table,
        "norm_comparison":  norm_comparison,
        "summary":          summary_df,
    }


def step_6_regimes(index_df: pd.DataFrame) -> dict:
    """
    Detect sentiment regimes via Gaussian HMM.
    """
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 6: REGIME DETECTION (Hamilton, 1989)")
    logger.info("=" * 60)

    sent_monthly = index_df["index_level"].resample("MS").mean().dropna()
    regime_results = fit_regime_model(sent_monthly, n_states=2)

    return regime_results


def step_7_visualise(
    index_df: pd.DataFrame,
    index_lm: pd.DataFrame,
    benchmarks: dict,
    val_results: dict,
    sector_monthly: pd.DataFrame,
    country_scores: pd.DataFrame,
    regime_results: dict,
    articles: pd.DataFrame = None,
    importance_data: dict = None,
):
    """
    Generate all publication-quality charts.
    """
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 7: VISUALISATION")
    logger.info("=" * 60)

    # 1. Dashboard
    path = plot_dashboard(index_df, benchmarks, os.path.join(FIG_DIR, "01_Dashboard.png"))
    logger.info(f"  [1/9] Dashboard:           {os.path.basename(path)}")

    # 2. Data source composition (replaces single-row sector heatmap)
    path = plot_sector_heatmap(
        sector_monthly, os.path.join(FIG_DIR, "02_Sector_Heatmap.png"),
        articles=articles,
    )
    logger.info(f"  [2/9] Data Source Comp:    {os.path.basename(path)}")

    # 3. Cross-correlation
    full = val_results.get("full_results", {})
    cc_profiles = {
        name: full[name]["cross_correlation"]
        for name in full
        if name != "stationarity" and "cross_correlation" in full.get(name, {})
    }
    if cc_profiles:
        path = plot_cross_correlation(cc_profiles, os.path.join(FIG_DIR, "03_Cross_Correlation.png"))
        logger.info(f"  [3/9] Cross-Correlation:   {os.path.basename(path)}")

    # 4. Granger causality
    granger_tables = {
        name: full[name]["granger_causality"]
        for name in full
        if name != "stationarity"
        and isinstance(full.get(name, {}).get("granger_causality"), pd.DataFrame)
        and not full[name]["granger_causality"].empty
    }
    if granger_tables:
        path = plot_granger_results(granger_tables, os.path.join(FIG_DIR, "04_Granger_Causality.png"))
        logger.info(f"  [4/9] Granger Causality:   {os.path.basename(path)}")

    # 5. Country breakdown
    path = plot_country_breakdown(country_scores, os.path.join(FIG_DIR, "05_Country_Breakdown.png"))
    logger.info(f"  [5/9] Country Breakdown:   {os.path.basename(path)}")

    # 6. Rolling correlation (on first-differences — Shapiro et al., 2022)
    rolling_corrs = {}
    for name in full:
        if name == "stationarity":
            continue
        res = full.get(name, {})
        # Prefer first-difference rolling corr; fall back to levels
        rc_diff = res.get("rolling_corr_diff")
        rc_level = res.get("rolling_corr")
        rc = rc_diff if (rc_diff is not None and not rc_diff.empty) else rc_level
        if rc is not None and not rc.empty:
            rolling_corrs[name] = rc

    if rolling_corrs:
        path = plot_rolling_correlation(
            rolling_corrs, os.path.join(FIG_DIR, "06_Rolling_Correlation.png"),
            title="Rolling 24-Month Correlation (Δ): Sentiment vs Benchmarks",
        )
        logger.info(f"  [6/9] Rolling Corr (Δ):   {os.path.basename(path)}")

    # 7. Regime overlay
    if regime_results is not None:
        sent_monthly_df = index_df["index_level"].resample("MS").mean().to_frame()
        sent_monthly_df.columns = ["index_level"]
        path = plot_regime_overlay(
            sent_monthly_df, regime_results,
            os.path.join(FIG_DIR, "07_Regime_Detection.png"),
        )
        logger.info(f"  [7/9] Regime Detection:    {os.path.basename(path)}")

    # 8. Model comparison
    path = plot_model_comparison(index_df, index_lm, os.path.join(FIG_DIR, "08_Model_Comparison.png"))
    logger.info(f"  [8/9] Model Comparison:    {os.path.basename(path)}")

    # 9. Bloomberg-style validation summary
    path = plot_validation_summary(
        val_results.get("summary"),
        val_results.get("norm_comparison", {}),
        index_df,
        os.path.join(FIG_DIR, "09_Validation_Summary.png"),
    )
    logger.info(f"  [9/11] Validation Summary: {os.path.basename(path)}")

    # 10. Crisis timeline deep-dive
    path = plot_crisis_timeline(
        index_df, benchmarks,
        os.path.join(FIG_DIR, "10_Crisis_Timeline.png"),
    )
    logger.info(f"  [10/11] Crisis Timeline:   {os.path.basename(path)}")

    # 11. Variable importance
    if importance_data is not None:
        path = plot_variable_importance(
            importance_data,
            os.path.join(FIG_DIR, "11_Variable_Importance.png"),
        )
        logger.info(f"  [11/12] Variable Importance: {os.path.basename(path)}")

    # 12. BBVA Research-style smoothed dashboard
    path = plot_bbva_style(
        index_df, benchmarks,
        os.path.join(FIG_DIR, "12_BBVA_Smooth_Dashboard.png"),
    )
    logger.info(f"  [12/12] BBVA Smooth Dashboard: {os.path.basename(path)}")


def step_8_export(
    articles: pd.DataFrame,
    index_df: pd.DataFrame,
    index_lm: pd.DataFrame,
    benchmarks: dict,
    val_output: dict,
    sector_monthly: pd.DataFrame,
    country_scores: pd.DataFrame,
    regime_results: dict,
    importance_data: dict = None,
):
    """
    Export all series and validation tables to CSV.
    """
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 8: SERIES EXPORT")
    logger.info("=" * 60)

    # 1. Main index (daily)
    export_cols = ["raw_score", "ema_score", "index_level",
                   "index_level_sma", "article_volume"]
    if "index_level_smooth" in index_df.columns:
        export_cols.insert(-1, "index_level_smooth")
    idx_export = index_df[export_cols].copy()
    idx_export.index.name = "date"
    idx_export.to_csv(os.path.join(SER_DIR, "mena_sentiment_index_daily.csv"))
    logger.info(f"  Daily index:    {len(idx_export)} rows")

    # 2. Monthly index
    monthly = index_df[["index_level", "article_volume"]].resample("MS").agg({
        "index_level": "mean", "article_volume": "sum",
    })
    monthly.index.name = "date"
    monthly.to_csv(os.path.join(SER_DIR, "mena_sentiment_index_monthly.csv"))

    # 3. Sector decomposition
    sector_monthly.index.name = "date"
    sector_monthly.to_csv(os.path.join(SER_DIR, "sector_decomposition_monthly.csv"))

    # 4. Country scores
    country_scores.index.name = "date"
    country_scores.to_csv(os.path.join(SER_DIR, "country_scores_monthly.csv"))

    # 5. Benchmarks
    bench_df = pd.DataFrame(benchmarks)
    bench_df.index.name = "date"
    bench_df.to_csv(os.path.join(SER_DIR, "benchmarks.csv"))

    # 6. Validation summary
    val_output["summary"].to_csv(os.path.join(VAL_DIR, "validation_summary.csv"), index=False)

    # 7. Model comparison
    val_output["comp_table"].to_csv(os.path.join(VAL_DIR, "model_comparison.csv"), index=False)

    # 8. Regime states
    if regime_results is not None and "states" in regime_results:
        regime_results["states"].to_csv(os.path.join(SER_DIR, "regime_states_monthly.csv"))

    # 9. Article sample (RSS articles with text, not GDELT pseudo-articles)
    rss_articles = articles[articles["title"].fillna("").str.len() > 0]
    if len(rss_articles) > 0:
        sample = rss_articles.head(1000)
    else:
        sample = articles.head(1000)
    sample.to_csv(os.path.join(SER_DIR, "article_sample.csv"), index=False)

    # 10. Data source summary
    source_summary = {
        "total_observations":     len(articles),
        "gdelt_observations":     (articles.get("source", "") == "GDELT").sum(),
        "rss_observations":       (articles.get("source", "") != "GDELT").sum(),
        "date_range_start":       str(articles["date"].min()),
        "date_range_end":         str(articles["date"].max()),
        "countries":              sorted(articles["country"].unique().tolist()),
        "gdelt_tone_source":      "GDELT DOC API v2 timelinetone (aggregate daily tone)",
        "rss_scoring_method":     "FinBERT (ProsusAI/finbert)",
    }
    pd.DataFrame([source_summary]).to_csv(
        os.path.join(VAL_DIR, "data_source_summary.csv"), index=False,
    )

    # 11. Variable importance tables
    if importance_data is not None:
        rows_importance = []
        nom = importance_data.get("nominal_sector_weights", {})
        eff = importance_data.get("effective_sector_obs", {})
        sect_corr = importance_data.get("sector_correlations", {})
        for s in nom:
            rows_importance.append({
                "sector":             s,
                "nominal_weight":     nom.get(s, np.nan),
                "effective_obs_share": eff.get(s, np.nan),
                "corr_r":             sect_corr.get(s, {}).get("r", np.nan),
                "corr_p":             sect_corr.get(s, {}).get("p", np.nan),
            })
        pd.DataFrame(rows_importance).to_csv(
            os.path.join(VAL_DIR, "sector_importance.csv"), index=False,
        )

        ctry_rows = []
        for c, vals in importance_data.get("country_correlations", {}).items():
            ctry_rows.append({"country": c, **vals})
        if ctry_rows:
            pd.DataFrame(ctry_rows).to_csv(
                os.path.join(VAL_DIR, "country_importance.csv"), index=False,
            )

    logger.info("  Export complete")


# =========================================================================
# Main
# =========================================================================

def main():
    logger.info("")
    logger.info("=" * 60)
    logger.info("  MENA SENTIMENT INDEX")
    logger.info("  NLP-Based Economic Sentiment for GCC Markets")
    logger.info("=" * 60)
    logger.info(f"  Pipeline started at {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    logger.info(f"  Period: {START_DATE} to {END_DATE}")
    logger.info(f"  Historical backbone: GDELT DOC API v2 (timelinetone)")
    logger.info(f"  Real-time overlay:   FinBERT ({FINBERT_MODEL_ID})")
    logger.info("")

    # Step 1: Ingest data
    articles, gdelt_raw = step_1_load_data()

    # Step 2: LM dictionary baseline
    articles = step_2_score_lm(articles)

    # Step 3: Build indices
    index_output = step_3_build_index(articles)
    index_df       = index_output["index_df"]
    index_lm       = index_output["index_lm"]
    sector_monthly = index_output["sector_monthly"]
    country_scores = index_output["country_scores"]

    # Step 4: Load benchmarks
    benchmarks = step_4_load_benchmarks()

    # Step 5: Validate
    val_output = step_5_validate(index_df, index_lm, articles, benchmarks, gdelt_raw)

    # Step 6: Regime detection
    regime_results = step_6_regimes(index_df)

    # Variable importance (computed once, used in step 7 + step 8)
    importance_data = compute_variable_importance(
        articles, index_df, sector_monthly, country_scores,
    )

    # Step 7: Visualise
    step_7_visualise(
        index_df, index_lm, benchmarks, val_output,
        sector_monthly, country_scores, regime_results,
        articles=articles, importance_data=importance_data,
    )

    # Step 8: Export
    step_8_export(
        articles, index_df, index_lm, benchmarks, val_output,
        sector_monthly, country_scores, regime_results,
        importance_data=importance_data,
    )

    # Final summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("  PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info(f"  Figures:    {FIG_DIR}")
    logger.info(f"  Series:     {SER_DIR}")
    logger.info(f"  Validation: {VAL_DIR}")
    logger.info("")
    logger.info("  Validation Summary (first-difference correlations):")
    for _, row in val_output["summary"].iterrows():
        r_diff = row.get('Pearson_r_diff', np.nan)
        r_level = row.get('Pearson_r_level', np.nan)
        r_str = f"Δr={r_diff:+.3f}" if not np.isnan(r_diff) else "Δr=  N/A"
        l_str = f"(level r={r_level:+.3f})" if not np.isnan(r_level) else ""
        logger.info(f"    {row['Benchmark']:15s}  {r_str}  {l_str}  "
                    f"lead={row['Optimal_Lead_m']}m  Granger={row['Granger_sig']}")
    logger.info("")
    logger.info(f"  Pipeline completed at {datetime.now().strftime('%Y-%m-%d %H:%M')}")


if __name__ == "__main__":
    main()