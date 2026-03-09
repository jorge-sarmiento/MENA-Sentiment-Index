"""
plots.py
--------
Bloomberg terminal-style visualisation for the MENA Sentiment Index.

All charts follow a dark-background institutional aesthetic modelled on
the Bloomberg Terminal: near-black figure background, orange accent for
primary series, green/red for directional signals, monospace typography.

The module produces eleven chart types:
    1.  Dashboard with event annotations
    2.  Data source composition (GDELT vs RSS)
    3.  Cross-correlation profiles
    4.  Granger causality F-statistics
    5.  Country breakdown
    6.  Rolling correlation
    7.  Regime detection overlay
    8.  Model comparison (FinBERT vs LM dictionary)
    9.  Validation summary scoreboard
    10. Crisis timeline deep-dive (COVID, Ukraine, oil shocks)
    11. Variable importance (nominal vs effective weights)

References:
    Tufte, E.R. (2001). The Visual Display of Quantitative
    Information. 2nd edition, Graphics Press.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from typing import Dict, Optional
import os

from src.config import (
    COLORS, PLOT_RC, GCC_EVENTS, INDEX_SCALE,
    BBG_BG, BBG_AXES, BBG_GRID, BBG_TEXT, BBG_SUBTEXT,
    BBG_ORANGE, BBG_GREEN, BBG_RED, BBG_BLUE, BBG_PURPLE, BBG_TEAL, BBG_YELLOW,
)


def _apply_style():
    """Set Bloomberg dark-terminal matplotlib rcParams."""
    plt.rcParams.update(PLOT_RC)


def _add_watermark(ax, text="MENA Sentiment Index"):
    """Subtle bottom-right watermark."""
    ax.text(
        0.99, 0.01, text,
        transform=ax.transAxes, fontsize=7, color="#555555",
        ha="right", va="bottom", style="italic",
    )


def _format_date_axis(ax, minor=True):
    """Standard date formatting for time series axes."""
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    if minor:
        ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[1, 7]))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=0, ha="center")


def _add_event_lines(ax, date_range=None):
    """
    Annotate GCC macro events as vertical lines.

    Uses ax.get_xaxis_transform() so the label y-position is specified
    in axes coordinates [0, 1], which is valid regardless of when this
    function is called relative to data plotting (avoids the stale
    ax.get_ylim() bug that fires before data is drawn).

    Event study methodology reference:
        MacKinlay, A.C. (1997). Event Studies in Economics and
        Finance. Journal of Economic Literature, 35(1), 13-39.
    """
    for date_str, label in GCC_EVENTS.items():
        date = pd.to_datetime(date_str)
        if date_range is not None:
            if date < date_range[0] or date > date_range[1]:
                continue

        ax.axvline(
            x=date, color=COLORS["event_line"],
            linewidth=0.6, linestyle=":", alpha=0.5, zorder=1,
        )
        # x in data coordinates, y in axes [0, 1] — independent of ylim
        ax.text(
            date, 0.97, label,
            transform=ax.get_xaxis_transform(),
            rotation=90, fontsize=6, color=COLORS["event_line"],
            ha="right", va="top", alpha=0.8, clip_on=True,
        )


def _autoscale_sentiment(ax, series, pad_frac: float = 0.12) -> None:
    """
    Set y-limits from actual data with symmetric padding.

    Replaces hard-coded set_ylim(20, 80) across all sentiment panels.
    Uses the P5–P95 range of non-null values so that extreme outliers
    do not collapse the visible range, while keeping the axis tight
    enough to show meaningful variation. Hard floor at 0, hard ceiling
    at 100 (declared index bounds).
    """
    if series is None:
        return
    clean = series.dropna()
    if len(clean) < 5:
        return
    lo = float(np.percentile(clean, 5))
    hi = float(np.percentile(clean, 95))
    pad = max((hi - lo) * pad_frac, 5.0)   # at least 5 index points of padding
    ax.set_ylim(max(0.0, lo - pad), min(100.0, hi + pad))


# =====================================================================
# 1. Dashboard — hero chart with event overlays
# =====================================================================

def plot_dashboard(
    index_df: pd.DataFrame,
    benchmarks: Dict[str, pd.Series],
    output_path: str,
    title: str = "MENA Sentiment Index — GCC Aggregate",
    show_events: bool = True,
):
    """
    Three-panel dashboard:
        Top:    Sentiment index (EMA + confidence band) with PMI overlay.
        Middle: Sentiment vs DFM returns (dual axis).
        Bottom: Daily article volume.
    """
    _apply_style()
    fig, axes = plt.subplots(
        3, 1, figsize=(14, 10), height_ratios=[3, 2, 1], sharex=True,
    )
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.98,
                 color=BBG_ORANGE, fontfamily="monospace")

    # --- Panel 1: Index + PMI ---
    ax1 = axes[0]
    idx = index_df.index

    # confidence band
    if "index_level" in index_df.columns:
        upper = index_df["index_level"] + 0.5 * INDEX_SCALE
        lower = index_df["index_level"] - 0.5 * INDEX_SCALE
        ax1.fill_between(
            idx, lower, upper, alpha=0.15,
            color=COLORS["confidence_band"], label="_nolegend_",
        )

    ax1.plot(
        idx, index_df["index_level"], color=COLORS["sentiment_ema"],
        linewidth=1.0, alpha=0.55, label="Sentiment EWM-14d (fast)", zorder=3,
    )
    if "index_level_smooth" in index_df.columns:
        ax1.plot(
            idx, index_df["index_level_smooth"], color=BBG_ORANGE,
            linewidth=2.0, label="Sentiment 3m smooth (slow)", zorder=4,
        )
    ax1.axhline(
        y=50, color=COLORS["zero_line"], linewidth=0.8,
        linestyle="--", alpha=0.6,
    )

    # PMI overlay on secondary axis
    overlay_key = None
    for key in ["PMI_UAE", "PMI_KSA"]:
        if key in benchmarks:
            overlay_key = key
            break

    if overlay_key:
        ax1b = ax1.twinx()
        ax1b.set_facecolor(BBG_AXES)
        overlay = benchmarks[overlay_key]
        ax1b.plot(
            overlay.index, overlay.values, color=COLORS["benchmark_pmi"],
            linewidth=1.2, linestyle="-.", alpha=0.8,
            label=f"{overlay_key.replace('_', ' ')}",
        )
        ax1b.set_ylabel(overlay_key.replace("_", " "), color=COLORS["benchmark_pmi"], fontsize=9)
        ax1b.tick_params(axis="y", labelcolor=COLORS["benchmark_pmi"], colors=BBG_SUBTEXT)
        ax1b.spines["right"].set_color(BBG_GRID)
        ax1b.spines["top"].set_visible(False)
        ax1b.axhline(y=50, color=COLORS["benchmark_pmi"], linewidth=0.5, linestyle=":", alpha=0.3)

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax1b.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", framealpha=0.85)
    else:
        ax1.legend(loc="upper left")

    ax1.set_ylabel("Sentiment Index (0-100)", fontsize=9)
    _autoscale_sentiment(ax1, index_df.get("index_level_smooth", index_df.get("index_level")))

    if show_events:
        _add_event_lines(ax1)

    _add_watermark(ax1)

    # --- Panel 2: Sentiment vs DFM ---
    ax2 = axes[1]
    ax2.plot(
        idx, index_df["index_level"], color=COLORS["sentiment_ema"],
        linewidth=1.2, label="Sentiment Index",
    )

    if "DFM_Index" in benchmarks:
        ax2b = ax2.twinx()
        ax2b.set_facecolor(BBG_AXES)
        dfm = benchmarks["DFM_Index"]
        ax2b.plot(
            dfm.index, dfm.values, color=COLORS["benchmark_dfm"],
            linewidth=1.1, alpha=0.7, label="DFM General Index",
        )
        ax2b.set_ylabel("DFM Index", color=COLORS["benchmark_dfm"], fontsize=9)
        ax2b.tick_params(axis="y", labelcolor=COLORS["benchmark_dfm"], colors=BBG_SUBTEXT)
        ax2b.spines["right"].set_color(BBG_GRID)
        ax2b.spines["top"].set_visible(False)

        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2b.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    ax2.set_ylabel("Sentiment", fontsize=9)
    _autoscale_sentiment(ax2, index_df["index_level"])

    # --- Panel 3: Article volume ---
    ax3 = axes[2]
    vol = index_df["article_volume"].resample("W").mean()
    ax3.fill_between(
        vol.index, 0, vol.values, alpha=0.4,
        color=COLORS["sentiment"], label="Weekly avg. articles",
    )
    ax3.set_ylabel("Articles/day", fontsize=9)
    ax3.set_ylim(0, max(vol.max() * 1.3, 1))
    ax3.legend(loc="upper left", fontsize=8)
    _format_date_axis(ax3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=BBG_BG, edgecolor="none")
    plt.close(fig)
    return output_path


# =====================================================================
# 2. Sector heatmap / Data source composition
# =====================================================================

def plot_sector_heatmap(
    sector_monthly: pd.DataFrame,
    output_path: str,
    title: str = "Data Source Composition (Monthly)",
    articles: pd.DataFrame = None,
):
    """
    Data source composition chart — GDELT historical backbone vs
    RSS real-time overlay. Falls back to sector_monthly if no articles.
    """
    _apply_style()
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), height_ratios=[3, 1])
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98,
                 color=BBG_ORANGE, fontfamily="monospace")

    ax1 = axes[0]
    ax2 = axes[1]

    if articles is not None and "title" in articles.columns:
        df = articles.copy()
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date")
        elif not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)

        df["is_rss"] = df["title"].notna() & (df["title"].str.strip() != "")
        monthly = df.resample("MS").agg(
            gdelt_count=("is_rss", lambda x: (~x).sum()),
            rss_count=("is_rss", lambda x: x.sum()),
            total=("is_rss", "count"),
        )

        ax1.fill_between(
            monthly.index, 0, monthly["gdelt_count"],
            alpha=0.6, color=BBG_BLUE, label="GDELT Historical Backbone",
        )
        ax1.fill_between(
            monthly.index, monthly["gdelt_count"],
            monthly["gdelt_count"] + monthly["rss_count"],
            alpha=0.7, color=BBG_ORANGE, label="RSS Real-Time Overlay",
        )
        ax1.set_ylabel("Articles / month", fontsize=10)
        ax1.legend(loc="upper left", fontsize=9)
        _format_date_axis(ax1)

        gdelt_pct = monthly["gdelt_count"].sum() / max(monthly["total"].sum(), 1) * 100
        ax1.text(
            0.98, 0.95,
            f"GDELT backbone: {gdelt_pct:.0f}% of observations\n"
            f"Provides GDELT-computed tone (not FinBERT)\n"
            f"~1 observation per country per day",
            transform=ax1.transAxes, fontsize=8, color=BBG_SUBTEXT,
            ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=BBG_AXES,
                      edgecolor=BBG_GRID, alpha=0.9),
        )

        coverage = monthly["rss_count"] / monthly["total"].replace(0, np.nan) * 100
        ax2.fill_between(
            coverage.index, 0, coverage.values,
            alpha=0.4, color=BBG_ORANGE,
        )
        ax2.set_ylabel("RSS share (%)", fontsize=9)
        ax2.set_ylim(0, 100)
        ax2.axhline(y=50, color="#555555", linewidth=0.5, linestyle=":", alpha=0.5)
        _format_date_axis(ax2)

    else:
        data = sector_monthly.T if sector_monthly is not None else pd.DataFrame()
        if not data.empty:
            non_zero = data.loc[(data != 0).any(axis=1)]
            if not non_zero.empty:
                for row_name in non_zero.index:
                    ax1.plot(
                        range(len(non_zero.columns)), non_zero.loc[row_name],
                        label=row_name.replace("_", " ").title(), linewidth=1.2,
                    )
                ax1.legend(loc="upper left", fontsize=9)
                ax1.set_ylabel("Mean Tone", fontsize=10)

        ax1.set_title("Sector data limited — only 'Unclassified' populated",
                      fontsize=10, color=BBG_SUBTEXT)
        ax2.text(
            0.5, 0.5,
            "GDELT DOC API provides aggregate tone without sector tags.\n"
            "Sector decomposition requires article-level RSS data.",
            ha="center", va="center", fontsize=10, color=BBG_SUBTEXT,
            transform=ax2.transAxes,
        )
        ax2.axis("off")

    _add_watermark(ax1)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=BBG_BG, edgecolor="none")
    plt.close(fig)
    return output_path


# =====================================================================
# 3. Cross-correlation profile
# =====================================================================

def plot_cross_correlation(
    profiles: Dict[str, pd.DataFrame],
    output_path: str,
    title: str = "Lead-Lag Structure: Sentiment vs Benchmarks",
):
    """Bar chart of cross-correlation at each lag for multiple benchmarks."""
    _apply_style()
    n_bench = len(profiles)
    # Cap width: avoid excessively wide charts with many benchmarks
    fig_w = min(4.5 * n_bench, 20)
    fig, axes = plt.subplots(1, n_bench, figsize=(fig_w, 4.5), sharey=True)
    if n_bench == 1:
        axes = [axes]

    bench_colors = {
        "PMI_UAE":   COLORS["benchmark_pmi"],
        "PMI_KSA":   COLORS["benchmark_pmi"],
        "DFM_Index": COLORS["benchmark_dfm"],
        "Brent":     COLORS["benchmark_brent"],
        "Tadawul":   COLORS["sector_tourism"],
    }

    for ax, (name, profile) in zip(axes, profiles.items()):
        color = bench_colors.get(name, COLORS["sentiment"])
        pos_mask = profile["lag"] >= 0

        ax.bar(profile.loc[pos_mask, "lag"], profile.loc[pos_mask, "correlation"],
               color=color, alpha=0.8, width=0.8)
        ax.bar(profile.loc[~pos_mask, "lag"], profile.loc[~pos_mask, "correlation"],
               color=color, alpha=0.35, width=0.8)

        # significance threshold (Bartlett, 1946)
        n_obs = max(len(profile), 50)
        threshold = 1.96 / np.sqrt(n_obs)
        ax.axhline(y=threshold, color="#555555", linewidth=0.7, linestyle="--", alpha=0.6)
        ax.axhline(y=-threshold, color="#555555", linewidth=0.7, linestyle="--", alpha=0.6)
        ax.axhline(y=0, color=COLORS["zero_line"], linewidth=0.5)
        ax.axvline(x=0, color=COLORS["zero_line"], linewidth=0.5, linestyle=":")

        # mark optimal lead
        pos_profile = profile.loc[pos_mask]
        if not pos_profile.empty:
            best_idx = pos_profile["correlation"].abs().idxmax()
            best_lag = profile.loc[best_idx, "lag"]
            best_corr = profile.loc[best_idx, "correlation"]
            ax.annotate(
                f"Lead = {int(best_lag)}m\nr = {best_corr:.3f}",
                xy=(best_lag, best_corr),
                xytext=(best_lag + 2, best_corr + 0.05 * np.sign(best_corr)),
                fontsize=8, color=BBG_ORANGE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=BBG_ORANGE, lw=0.8),
            )

        ax.set_xlabel("Lag (months)\n(+) = sentiment leads", fontsize=9)
        ax.set_title(name.replace("_", " "), fontsize=11, fontweight="bold",
                     color=BBG_ORANGE, fontfamily="monospace")

    axes[0].set_ylabel("Correlation", fontsize=9)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02,
                 color=BBG_ORANGE, fontfamily="monospace")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=BBG_BG, edgecolor="none")
    plt.close(fig)
    return output_path


# =====================================================================
# 4. Granger causality summary
# =====================================================================

def plot_granger_results(
    granger_tables: Dict[str, pd.DataFrame],
    output_path: str,
    title: str = "Granger Causality: Sentiment → Benchmark",
):
    """Bar chart of F-statistics with significance markers."""
    _apply_style()
    n = len(granger_tables)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.5), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, (name, table) in zip(axes, granger_tables.items()):
        if table.empty:
            ax.set_title(f"{name}: insufficient data", fontsize=10, color=BBG_SUBTEXT)
            continue

        colors = [
            COLORS["positive"] if sig else COLORS["neutral"]
            for sig in table["significant_5pct"]
        ]
        ax.bar(table["lag"], table["f_stat"], color=colors, alpha=0.85, width=0.6)

        for _, row in table.iterrows():
            if row["significant_5pct"]:
                ax.text(
                    row["lag"], row["f_stat"] + 0.1, "*",
                    ha="center", va="bottom", fontsize=12,
                    fontweight="bold", color=COLORS["positive"],
                )

        ax.set_xlabel("Lag (months)", fontsize=9)
        ax.set_ylabel("F-statistic", fontsize=9)
        ax.set_title(name.replace("_", " "), fontsize=11, fontweight="bold",
                     color=BBG_ORANGE, fontfamily="monospace")
        ax.set_xticks(table["lag"])

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02,
                 color=BBG_ORANGE, fontfamily="monospace")
    fig.text(0.5, -0.02,
             f"Green = significant at 5%  |  * = p < 0.05",
             ha="center", fontsize=8, color=BBG_SUBTEXT, fontfamily="monospace")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=BBG_BG, edgecolor="none")
    plt.close(fig)
    return output_path


# =====================================================================
# 5. Country breakdown
# =====================================================================

def plot_country_breakdown(
    country_df: pd.DataFrame,
    output_path: str,
    title: str = "Sentiment by GCC Country",
):
    """Line chart of monthly sentiment for each GCC country."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(14, 5))

    country_colors = {
        "UAE": COLORS["sentiment_ema"],
        "KSA": COLORS["benchmark_dfm"],
        "QAT": COLORS["sector_tourism"],
        "KWT": COLORS["sector_oil"],
        "BHR": COLORS["sector_tech"],
        "OMN": COLORS["neutral"],
    }

    for col in country_df.columns:
        smooth = country_df[col].ewm(span=3).mean()
        ax.plot(
            country_df.index, smooth, linewidth=1.2,
            color=country_colors.get(col, "#888888"),
            label=col, alpha=0.85,
        )

    ax.axhline(y=0, color=COLORS["zero_line"], linewidth=0.8, linestyle="--")
    ax.set_ylabel("Mean Sentiment Tone", fontsize=10)
    ax.set_title(title, fontsize=13, fontweight="bold",
                 color=BBG_ORANGE, fontfamily="monospace")
    ax.legend(loc="lower left", ncol=3)
    _format_date_axis(ax)
    _add_watermark(ax)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=BBG_BG, edgecolor="none")
    plt.close(fig)
    return output_path


# =====================================================================
# 6. Rolling correlation
# =====================================================================

def plot_rolling_correlation(
    rolling_corrs: Dict[str, pd.Series],
    output_path: str,
    title: str = "Rolling 24-Month Correlation: Sentiment vs Benchmarks",
):
    """Time-varying correlation chart."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(14, 5))

    bench_colors = {
        "PMI_UAE":   COLORS["benchmark_pmi"],
        "PMI_KSA":   COLORS["benchmark_pmi"],
        "DFM_Index": COLORS["benchmark_dfm"],
        "Brent":     COLORS["benchmark_brent"],
        "Tadawul":   COLORS["sector_tourism"],
    }

    for name, rc in rolling_corrs.items():
        color = bench_colors.get(name, "#888888")
        ax.plot(
            rc.index, rc.values, linewidth=1.2, color=color,
            label=name.replace("_", " "), alpha=0.85,
        )

    ax.axhline(y=0, color=COLORS["zero_line"], linewidth=0.8)
    ax.axhline(y=0.3, color="#555555", linewidth=0.5, linestyle=":", alpha=0.6)
    ax.axhline(y=-0.3, color="#555555", linewidth=0.5, linestyle=":", alpha=0.6)
    ax.set_ylabel("Pearson Correlation", fontsize=10)
    if rolling_corrs:
        all_vals = pd.concat(list(rolling_corrs.values())).dropna()
        if len(all_vals) > 0:
            lo = float(all_vals.quantile(0.02)) - 0.1
            hi = float(all_vals.quantile(0.98)) + 0.1
            ax.set_ylim(max(-1.0, lo), min(1.0, hi))
    ax.set_title(title, fontsize=13, fontweight="bold",
                 color=BBG_ORANGE, fontfamily="monospace")
    ax.legend(loc="lower left")
    _format_date_axis(ax)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=BBG_BG, edgecolor="none")
    plt.close(fig)
    return output_path


# =====================================================================
# 7. Regime detection overlay
# =====================================================================

def plot_regime_overlay(
    index_df: pd.DataFrame,
    regime_results: Dict,
    output_path: str,
    title: str = "Sentiment Index with Detected Regimes (Hamilton, 1989)",
):
    """
    Sentiment index with regime probability shading.

    Risk-on periods are shaded green; risk-off periods red.
    This follows the visualisation convention of Guidolin &
    Timmermann (2007, Figure 3).
    """
    _apply_style()
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), height_ratios=[3, 1], sharex=True)

    # --- Panel 1: Index with regime shading ---
    ax1 = axes[0]
    idx = index_df.index

    ax1.plot(
        idx, index_df["index_level"], color=COLORS["sentiment_ema"],
        linewidth=1.5, label="Sentiment Index (EMA)", zorder=3,
    )
    ax1.axhline(y=50, color=COLORS["zero_line"], linewidth=0.8, linestyle="--", alpha=0.6)

    # regime shading
    states = regime_results.get("states")
    if states is not None:
        for i in range(len(states) - 1):
            date = states.index[i]
            next_date = states.index[i + 1]
            color = (
                COLORS["regime_risk_on"] if states.iloc[i] == "risk_on"
                else COLORS["regime_risk_off"]
            )
            ax1.axvspan(date, next_date, alpha=0.08, color=color, zorder=0)

    ax1.set_ylabel("Sentiment Index (0-100)", fontsize=10)
    _autoscale_sentiment(ax1, index_df.get("index_level"))
    ax1.legend(loc="upper left")
    ax1.set_title(title, fontsize=13, fontweight="bold",
                  color=BBG_ORANGE, fontfamily="monospace")
    _add_watermark(ax1)

    # --- Panel 2: Regime probability ---
    ax2 = axes[1]
    probs = regime_results.get("probabilities")
    if probs is not None and "prob_risk_off" in probs.columns:
        ax2.fill_between(
            probs.index, 0, probs["prob_risk_off"],
            alpha=0.5, color=COLORS["regime_risk_off"], label="P(Risk-Off)",
        )
        ax2.fill_between(
            probs.index, probs["prob_risk_off"], 1,
            alpha=0.5, color=COLORS["regime_risk_on"], label="P(Risk-On)",
        )
        ax2.set_ylabel("Regime Probability", fontsize=10)
        ax2.set_ylim(0, 1)
        ax2.legend(loc="upper left", fontsize=8)

    _format_date_axis(ax2)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=BBG_BG, edgecolor="none")
    plt.close(fig)
    return output_path


# =====================================================================
# 8. Model comparison (FinBERT vs LM dictionary)
# =====================================================================

def plot_model_comparison(
    index_finbert: pd.DataFrame,
    index_lm: pd.DataFrame,
    output_path: str,
    title: str = "FinBERT vs Loughran-McDonald Dictionary",
):
    """
    Side-by-side comparison of sentiment indices from both methods.

    Reference:
        Huang, Wang & Yang (2023, §4) for the comparison
        methodology of transformer vs dictionary models.
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(14, 5))

    if "index_level" in index_finbert.columns:
        ax.plot(
            index_finbert.index, index_finbert["index_level"],
            color=COLORS["sentiment_ema"], linewidth=1.5,
            label="FinBERT (Araci, 2019)",
        )

    if "index_level" in index_lm.columns:
        lm_data = index_lm["index_level"].dropna()
        lm_is_constant = lm_data.std() < 0.01 if len(lm_data) > 0 else True

        if not lm_is_constant:
            ax.plot(
                index_lm.index, index_lm["index_level"],
                color=COLORS["sector_oil"], linewidth=1.3, linestyle="--",
                label="LM Dictionary (Loughran & McDonald, 2011)",
            )
        else:
            ax.text(
                0.50, 0.15,
                "LM baseline not shown: GDELT historical backbone provides\n"
                "aggregate tone values without article text for dictionary scoring.\n"
                "LM requires raw text for word-level classification.",
                transform=ax.transAxes, fontsize=9, color=BBG_SUBTEXT,
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.4", facecolor=BBG_AXES,
                          edgecolor=BBG_GRID, alpha=0.9),
            )
            ax.plot([], [], color=COLORS["sector_oil"], linewidth=1.3,
                    linestyle="--", alpha=0.3,
                    label="LM Dictionary — N/A (no article text)")
    else:
        ax.text(
            0.50, 0.15,
            "LM baseline unavailable: no index data computed.",
            transform=ax.transAxes, fontsize=9, color=BBG_SUBTEXT,
            ha="center", va="center",
        )

    ax.axhline(y=50, color=COLORS["zero_line"], linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_ylabel("Sentiment Index (0-100)", fontsize=10)
    _autoscale_sentiment(ax, index_finbert.get("index_level"))
    ax.set_title(title, fontsize=13, fontweight="bold",
                 color=BBG_ORANGE, fontfamily="monospace")
    ax.legend(loc="upper left")
    _format_date_axis(ax)
    _add_watermark(ax, "FinBERT vs LM Dictionary")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=BBG_BG, edgecolor="none")
    plt.close(fig)
    return output_path


# =====================================================================
# 9. Bloomberg-style Validation Summary
# =====================================================================

def plot_validation_summary(
    val_summary: pd.DataFrame,
    norm_comparison: dict,
    index_df: pd.DataFrame,
    output_path: str,
):
    """
    Bloomberg-terminal-style validation summary panel.

    Four quadrants:
      Top-left:     Benchmark correlation bar chart (sorted)
      Top-right:    Key metrics scoreboard
      Bottom-left:  Normalization robustness comparison
      Bottom-right: Index snapshot (last 24 months mini-chart)

    Design follows the Bloomberg PORT analytics aesthetic:
    dark background, high-contrast data, monospace metrics.
    """
    PANEL_BG  = BBG_AXES
    TEXT      = BBG_TEXT
    TEXT_DIM  = BBG_SUBTEXT
    ACCENT    = BBG_ORANGE
    GREEN     = BBG_GREEN
    RED       = BBG_RED
    BLUE      = BBG_BLUE
    PURPLE    = BBG_PURPLE
    GRID      = BBG_GRID

    fig = plt.figure(figsize=(18, 11), facecolor=BBG_BG)

    # Title bar
    fig.text(
        0.02, 0.97, "MENA SENTIMENT INDEX",
        fontsize=20, fontweight="bold", color=ACCENT,
        fontfamily="monospace", va="top",
    )
    fig.text(
        0.02, 0.935, "GCC Aggregate  |  GDELT Tone + FinBERT (Araci, 2019)  |  2017-2025",
        fontsize=10, color=TEXT_DIM, fontfamily="monospace", va="top",
    )
    fig.text(
        0.98, 0.97, "VALIDATION SUMMARY",
        fontsize=14, fontweight="bold", color=TEXT,
        fontfamily="monospace", va="top", ha="right",
    )

    # ---- PANEL 1: Benchmark correlations (top-left) ----
    ax1 = fig.add_axes([0.04, 0.50, 0.42, 0.40], facecolor=PANEL_BG)

    if val_summary is not None and not val_summary.empty:
        has_diff = "Pearson_r_diff" in val_summary.columns
        has_level = "Pearson_r_level" in val_summary.columns or "Pearson_r" in val_summary.columns

        if has_diff:
            primary_col = "Pearson_r_diff"
            level_col = "Pearson_r_level" if "Pearson_r_level" in val_summary.columns else "Pearson_r"
        else:
            primary_col = "Pearson_r"
            level_col = None

        sorted_df = val_summary.sort_values(primary_col, ascending=True, key=abs)
        names = sorted_df["Benchmark"].values
        corrs_primary = sorted_df[primary_col].values
        y_pos = range(len(names))

        # Gray reference bars for LEVEL correlations
        if level_col and level_col in sorted_df.columns:
            corrs_level = sorted_df[level_col].values
            ax1.barh(
                y_pos, corrs_level, height=0.7,
                color="#555555", edgecolor="none", alpha=0.3,
                label="Level (spurious)",
            )

        # Primary colored bars for FIRST-DIFFERENCE correlations
        p_col = "p_value_diff" if "p_value_diff" in sorted_df.columns else "p_value"
        bar_colors = []
        for i in range(len(sorted_df)):
            p = sorted_df[p_col].iloc[i] if p_col in sorted_df.columns else 0.06
            bar_colors.append(GREEN if p < 0.05 else "#555555")

        bars = ax1.barh(
            y_pos, corrs_primary, height=0.45,
            color=bar_colors, edgecolor="none", alpha=0.95,
            label="Δ First-diff (primary)",
        )

        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(names, fontsize=11, fontfamily="monospace", color=TEXT)
        ax1.set_xlabel("Pearson r (first-differences)", fontsize=10, color=TEXT_DIM, fontfamily="monospace")
        all_corrs = np.concatenate([corrs_primary,
                       sorted_df[level_col].values if level_col and level_col in sorted_df.columns
                       else np.array([])])
        valid_c = all_corrs[~np.isnan(all_corrs)]
        if len(valid_c):
            ax1.set_xlim(min(float(valid_c.min()) - 0.12, -0.05),
                         max(float(valid_c.max()) + 0.12,  0.05))
        ax1.axvline(x=0, color=TEXT_DIM, linewidth=0.5, alpha=0.5)

        for bar, corr in zip(bars, corrs_primary):
            x_pos_label = max(bar.get_width(), 0) + 0.015
            ax1.text(
                x_pos_label, bar.get_y() + bar.get_height() / 2,
                f"{corr:+.3f}", fontsize=11, fontweight="bold",
                color=TEXT, fontfamily="monospace", va="center",
            )

        ax1.legend(
            loc="lower right", fontsize=8, facecolor=PANEL_BG,
            edgecolor=GRID, labelcolor=TEXT,
        )

    ax1.set_title("BENCHMARK CORRELATIONS (Δ)", fontsize=12, fontweight="bold",
                   color=ACCENT, fontfamily="monospace", loc="left", pad=10)
    ax1.tick_params(colors=TEXT_DIM, which="both")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["bottom"].set_color(GRID)
    ax1.spines["left"].set_color(GRID)
    ax1.set_facecolor(PANEL_BG)
    ax1.grid(axis="x", color=GRID, linewidth=0.5, alpha=0.5)

    # ---- PANEL 2: Key metrics scoreboard (top-right) ----
    ax2 = fig.add_axes([0.52, 0.50, 0.45, 0.40], facecolor=PANEL_BG)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")

    ax2.text(0.3, 9.5, "KEY METRICS", fontsize=12, fontweight="bold",
             color=ACCENT, fontfamily="monospace")

    metrics = []
    if val_summary is not None and not val_summary.empty:
        has_diff = "Pearson_r_diff" in val_summary.columns
        primary_col = "Pearson_r_diff" if has_diff else "Pearson_r"
        p_col = "p_value_diff" if "p_value_diff" in val_summary.columns else "p_value"

        best = val_summary.loc[val_summary[primary_col].abs().idxmax()]
        best_p = best.get(p_col, 1.0) if p_col in val_summary.columns else 1.0
        metric_label = "Correlation (Δ)" if has_diff else "Correlation"
        metrics = [
            ("Best Benchmark",  f"{best['Benchmark']}", BLUE),
            (metric_label,      f"r = {best[primary_col]:+.3f}", GREEN if best_p < 0.05 else TEXT_DIM),
            ("Lead Structure",  f"{best['Optimal_Lead_m']:.0f}m lead", TEXT),
        ]

        if p_col in val_summary.columns:
            n_sig = (val_summary[p_col] < 0.05).sum()
            metrics.append(("Sig. at 5% (Δ)", f"{n_sig} / {len(val_summary)}", GREEN if n_sig > 0 else TEXT_DIM))
        else:
            n_sig = (val_summary[primary_col].abs() > 0.2).sum()
            metrics.append(("Sig. Benchmarks", f"{n_sig} / {len(val_summary)} (|r| > 0.2)", TEXT))

        if has_diff and "Pearson_r_level" in val_summary.columns:
            best_level = val_summary.loc[val_summary["Pearson_r_level"].abs().idxmax()]
            metrics.append(("Level r (ref)", f"{best_level['Benchmark']}: {best_level['Pearson_r_level']:+.3f}", TEXT_DIM))

        granger_df = val_summary[val_summary["Granger_sig"].str.startswith(("1", "2", "3", "4", "5", "6"))]
        if not granger_df.empty:
            gc_row = granger_df.iloc[0]
            metrics.append(("Granger Leader", f"{gc_row['Benchmark']} ({gc_row['Granger_sig']})", GREEN))
        else:
            metrics.append(("Granger Leader", "None at 5%", TEXT_DIM))

        if "TY_Granger_sig" in val_summary.columns:
            ty_df = val_summary[val_summary["TY_Granger_sig"].str.startswith(("1", "2", "3", "4", "5", "6"))]
            if not ty_df.empty:
                ty_row = ty_df.iloc[0]
                metrics.append(("T-Y Granger", f"{ty_row['Benchmark']} ({ty_row['TY_Granger_sig']})", GREEN))
            else:
                metrics.append(("T-Y Granger", "None at 5%", TEXT_DIM))

        if "index_level" in index_df.columns:
            idx = index_df["index_level"].dropna()
            metrics.append(("Index Latest", f"{idx.iloc[-1]:.1f}", ACCENT))
            metrics.append(("Index Mean", f"{idx.mean():.1f}", TEXT_DIM))

    for i, (label, value, color) in enumerate(metrics):
        y = 8.2 - i * 1.0
        ax2.text(0.3, y, label, fontsize=11, color=TEXT_DIM, fontfamily="monospace")
        ax2.text(6.0, y, value, fontsize=12, fontweight="bold", color=color, fontfamily="monospace")

    for i in range(len(metrics)):
        y = 7.7 - i * 1.0
        ax2.plot([0.2, 9.8], [y, y], color=GRID, linewidth=0.5, alpha=0.5)

    # ---- PANEL 3: Normalization robustness (bottom-left) ----
    ax3 = fig.add_axes([0.04, 0.06, 0.42, 0.36], facecolor=PANEL_BG)

    norm_table = norm_comparison.get("table") if norm_comparison else None
    if norm_table is not None and not norm_table.empty:
        names = norm_table["Benchmark"].values
        r_daily = norm_table["r_daily_z"].values
        r_monthly = norm_table["r_monthly_z"].values
        x_pos = np.arange(len(names))
        w = 0.35

        bars1 = ax3.bar(x_pos - w/2, r_daily, w, label="Daily z-score",
                         color=BLUE, alpha=0.85, edgecolor="none")
        bars2 = ax3.bar(x_pos + w/2, r_monthly, w, label="Monthly z-score",
                         color=PURPLE, alpha=0.85, edgecolor="none")

        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(names, fontsize=9, fontfamily="monospace", color=TEXT, rotation=15)
        ax3.set_ylabel("Pearson r", fontsize=10, color=TEXT_DIM, fontfamily="monospace")
        all_r = np.concatenate([r_daily, r_monthly])
        valid_r = all_r[~np.isnan(all_r)]
        r_hi = float(np.max(valid_r)) + 0.1 if len(valid_r) > 0 else 0.8
        ax3.set_ylim(0, min(1.0, r_hi))
        ax3.legend(loc="upper left", fontsize=9, facecolor=PANEL_BG,
                   edgecolor=GRID, labelcolor=TEXT)

        for i, (rd, rm) in enumerate(zip(r_daily, r_monthly)):
            if not (np.isnan(rd) or np.isnan(rm)):
                delta = rm - rd
                color = GREEN if abs(delta) < 0.05 else RED
                ax3.text(
                    x_pos[i], max(rd, rm) + 0.02,
                    f"Δ={delta:+.3f}",
                    fontsize=8, fontweight="bold", color=color,
                    fontfamily="monospace", ha="center",
                )

    ax3.set_title("NORMALIZATION ROBUSTNESS", fontsize=12, fontweight="bold",
                   color=ACCENT, fontfamily="monospace", loc="left", pad=10)
    ax3.tick_params(colors=TEXT_DIM, which="both")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["bottom"].set_color(GRID)
    ax3.spines["left"].set_color(GRID)
    ax3.grid(axis="y", color=GRID, linewidth=0.5, alpha=0.5)

    # ---- PANEL 4: Mini-chart last 24 months (bottom-right) ----
    ax4 = fig.add_axes([0.52, 0.06, 0.45, 0.36], facecolor=PANEL_BG)

    if "index_level" in index_df.columns:
        idx = index_df["index_level"].dropna()
        cutoff = idx.index.max() - pd.DateOffset(months=24)
        recent = idx[idx.index >= cutoff]

        ax4.fill_between(
            recent.index, 50, recent.values,
            where=recent.values >= 50, alpha=0.3, color=GREEN,
            interpolate=True,
        )
        ax4.fill_between(
            recent.index, 50, recent.values,
            where=recent.values < 50, alpha=0.3, color=RED,
            interpolate=True,
        )
        ax4.plot(recent.index, recent.values, color=TEXT, linewidth=1.2)
        ax4.axhline(y=50, color=ACCENT, linewidth=0.8, linestyle="--", alpha=0.6)

        ax4.text(
            recent.index[-1], recent.values[-1],
            f"  {recent.values[-1]:.1f}",
            fontsize=12, fontweight="bold", color=ACCENT,
            fontfamily="monospace", va="center",
        )

        ax4.set_ylabel("Index Level", fontsize=10, color=TEXT_DIM, fontfamily="monospace")
        _autoscale_sentiment(ax4, recent)
        ax4.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
        ax4.xaxis.set_major_locator(mdates.MonthLocator(interval=4))

    ax4.set_title("INDEX — LAST 24 MONTHS", fontsize=12, fontweight="bold",
                   color=ACCENT, fontfamily="monospace", loc="left", pad=10)
    ax4.tick_params(colors=TEXT_DIM, which="both")
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.spines["bottom"].set_color(GRID)
    ax4.spines["left"].set_color(GRID)
    ax4.grid(axis="y", color=GRID, linewidth=0.5, alpha=0.5)

    # Footer
    n_obs = len(index_df.dropna()) if "index_level" in index_df.columns else 0
    obs_str = f"{n_obs:,}" if n_obs > 0 else "N/A"
    _has_diff = val_summary is not None and "Pearson_r_diff" in val_summary.columns
    method_note = "Correlations on Δ (Granger & Newbold, 1974)" if _has_diff else "PMI: S&P Global | Equity: Yahoo Finance"
    fig.text(
        0.02, 0.01,
        f"Source: GDELT DOC API v2 ({obs_str} daily obs) | GDELT Tone + FinBERT (Araci, 2019) | {method_note}",
        fontsize=8, color=TEXT_DIM, fontfamily="monospace",
    )
    fig.text(
        0.98, 0.01,
        "MENA Sentiment Index  ·  Universidad Loyola Andalucía",
        fontsize=8, color=TEXT_DIM, fontfamily="monospace", ha="right",
    )

    fig.savefig(output_path, dpi=180, bbox_inches="tight",
                facecolor=BBG_BG, edgecolor="none")
    plt.close(fig)
    return output_path


# =====================================================================
# 10. Crisis timeline — deep-dive on key GCC shocks
# =====================================================================

# Crisis windows: date ranges where background shading + zoom panels
# are applied. Colours are lighter variants of the BBG palette to
# preserve readability against the dark background.
_CRISIS_WINDOWS = [
    {
        "label":  "Qatar Blockade",
        "start":  "2017-06-05",
        "end":    "2021-01-05",
        "color":  BBG_YELLOW,
        "alpha":  0.05,
    },
    {
        "label":  "COVID-19 / Oil Price War",
        "start":  "2020-02-15",
        "end":    "2020-07-31",
        "color":  BBG_RED,
        "alpha":  0.18,
    },
    {
        "label":  "Russia-Ukraine War",
        "start":  "2022-02-24",
        "end":    "2022-08-31",
        "color":  BBG_PURPLE,
        "alpha":  0.18,
    },
]


def plot_crisis_timeline(
    index_df: pd.DataFrame,
    benchmarks: Dict[str, pd.Series],
    output_path: str,
    title: str = "GCC Sentiment — Crisis Episodes Deep-Dive",
):
    """
    Multi-panel crisis analysis chart.

    Layout:
        Top (full width): Full 2017-present series with Brent overlay,
            crisis shading, and GCC event annotations.
        Bottom-left:      COVID-19 zoom (Aug 2019 – Dec 2020).
        Bottom-right:     Russia-Ukraine shock zoom (Oct 2021 – Dec 2022).

    The zoom panels use the same y-scale as the top panel so regime
    shifts are directly comparable across episodes.

    Event study methodology follows:
        MacKinlay, A.C. (1997). Event Studies in Economics and
        Finance. Journal of Economic Literature, 35(1), 13-39.

    Oil-price linkage motivation:
        Kilian, L. (2009). Not All Oil Price Shocks Are Alike:
        Disentangling Demand and Supply Shocks in the Crude Oil
        Market. American Economic Review, 99(3), 1053-1069.
    """
    _apply_style()

    fig = plt.figure(figsize=(16, 10), facecolor=BBG_BG)
    fig.suptitle(
        title, fontsize=15, fontweight="bold", y=0.98,
        color=BBG_ORANGE, fontfamily="monospace",
    )

    # GridSpec: 2 rows, 2 cols. Top row spans both columns.
    from matplotlib.gridspec import GridSpec
    gs = GridSpec(2, 2, figure=fig, height_ratios=[3, 2], hspace=0.35, wspace=0.18)

    ax_top   = fig.add_subplot(gs[0, :])
    ax_covid = fig.add_subplot(gs[1, 0])
    ax_ukr   = fig.add_subplot(gs[1, 1])

    # ── helper: draw sentiment + Brent on one axes ──
    def _draw_panel(ax, sent, brent, xlim=None, show_events=False,
                    show_legend=True, annotate_events_only=None):
        ax.set_facecolor(BBG_AXES)

        # sentiment line
        ax.plot(
            sent.index, sent.values,
            color=BBG_ORANGE, linewidth=1.6, label="Sentiment Index", zorder=4,
        )
        ax.fill_between(
            sent.index, 50, sent.values,
            where=sent.values >= 50, alpha=0.12, color=BBG_GREEN, interpolate=True,
        )
        ax.fill_between(
            sent.index, 50, sent.values,
            where=sent.values < 50, alpha=0.12, color=BBG_RED, interpolate=True,
        )
        ax.axhline(y=50, color=COLORS["zero_line"], linewidth=0.8,
                   linestyle="--", alpha=0.6)
        ax.set_ylabel("Sentiment (0-100)", fontsize=9, color=BBG_SUBTEXT)
        _autoscale_sentiment(ax, sent)

        # Brent overlay
        if brent is not None and not brent.empty:
            ax2 = ax.twinx()
            ax2.set_facecolor(BBG_AXES)
            brent_plot = brent
            if xlim:
                brent_plot = brent[
                    (brent.index >= pd.to_datetime(xlim[0])) &
                    (brent.index <= pd.to_datetime(xlim[1]))
                ]
            ax2.plot(
                brent_plot.index, brent_plot.values,
                color=BBG_TEAL, linewidth=1.0, alpha=0.65,
                linestyle="-.", label="Brent (USD/bbl)",
            )
            ax2.set_ylabel("Brent $/bbl", color=BBG_TEAL, fontsize=9)
            ax2.tick_params(axis="y", labelcolor=BBG_TEAL)
            ax2.spines["right"].set_color(BBG_GRID)
            ax2.spines["top"].set_visible(False)
            if show_legend:
                lines1, lbls1 = ax.get_legend_handles_labels()
                lines2, lbls2 = ax2.get_legend_handles_labels()
                ax.legend(lines1 + lines2, lbls1 + lbls2,
                          loc="upper left", fontsize=8, framealpha=0.85)
        elif show_legend:
            ax.legend(loc="upper left", fontsize=8)

        # crisis shading
        for cw in _CRISIS_WINDOWS:
            cs = pd.to_datetime(cw["start"])
            ce = pd.to_datetime(cw["end"])
            if xlim:
                cs = max(cs, pd.to_datetime(xlim[0]))
                ce = min(ce, pd.to_datetime(xlim[1]))
            if cs < ce:
                ax.axvspan(cs, ce, alpha=cw["alpha"], color=cw["color"], zorder=0)

        if xlim:
            ax.set_xlim(pd.to_datetime(xlim[0]), pd.to_datetime(xlim[1]))

        if show_events:
            _add_event_lines(ax)

    # ── pull monthly index ──
    sent_monthly = index_df["index_level"].resample("MS").mean().dropna()
    brent        = benchmarks.get("Brent")

    # Panel 1: full series
    _draw_panel(ax_top, sent_monthly, brent, show_events=True, show_legend=True)
    ax_top.set_title(
        "Full Series 2017-2025  |  Orange = Sentiment  |  Teal = Brent crude",
        fontsize=10, color=BBG_SUBTEXT, loc="left", pad=4,
    )
    _add_watermark(ax_top)
    _format_date_axis(ax_top)

    # crisis legend patch in top panel
    from matplotlib.patches import Patch
    crisis_patches = [
        Patch(facecolor=cw["color"], alpha=cw["alpha"] * 4,
              label=cw["label"])
        for cw in _CRISIS_WINDOWS
    ]
    ax_top.legend(
        handles=crisis_patches + ax_top.get_legend_handles_labels()[0],
        labels=[cw["label"] for cw in _CRISIS_WINDOWS] +
                ax_top.get_legend_handles_labels()[1],
        loc="upper right", fontsize=7, framealpha=0.85, ncol=2,
    )

    # Panel 2: COVID zoom
    covid_xlim = ("2019-07-01", "2020-12-31")
    _draw_panel(ax_covid, sent_monthly, brent, xlim=covid_xlim,
                show_events=False, show_legend=False)
    ax_covid.set_title("COVID-19 + Oil Price War  (Jul 2019 – Dec 2020)",
                       fontsize=9, color=BBG_RED, loc="left", pad=4)

    # mark COVID date
    ax_covid.axvline(
        pd.to_datetime("2020-03-09"), color=BBG_RED,
        linewidth=1.0, linestyle="--", alpha=0.8,
    )
    ax_covid.text(
        pd.to_datetime("2020-03-09"), 0.97, "COVID\n9 Mar",
        transform=ax_covid.get_xaxis_transform(),
        fontsize=7, color=BBG_RED, ha="right", va="top",
        rotation=90, clip_on=True,
    )
    ax_covid.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax_covid.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))

    # Panel 3: Ukraine zoom
    ukr_xlim = ("2021-10-01", "2023-01-31")
    _draw_panel(ax_ukr, sent_monthly, brent, xlim=ukr_xlim,
                show_events=False, show_legend=False)
    ax_ukr.set_title("Russia-Ukraine War  (Oct 2021 – Jan 2023)",
                     fontsize=9, color=BBG_PURPLE, loc="left", pad=4)
    ax_ukr.axvline(
        pd.to_datetime("2022-02-24"), color=BBG_PURPLE,
        linewidth=1.0, linestyle="--", alpha=0.8,
    )
    ax_ukr.text(
        pd.to_datetime("2022-02-24"), 0.97, "Ukraine\n24 Feb",
        transform=ax_ukr.get_xaxis_transform(),
        fontsize=7, color=BBG_PURPLE, ha="right", va="top",
        rotation=90, clip_on=True,
    )
    ax_ukr.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax_ukr.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))

    fig.text(
        0.02, 0.01,
        "Source: GDELT DOC API v2 + FinBERT  |  Brent: Yahoo Finance  "
        "|  Shaded regions: crisis windows",
        fontsize=8, color=BBG_SUBTEXT, fontfamily="monospace",
    )

    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=BBG_BG, edgecolor="none")
    plt.close(fig)
    return output_path


# =====================================================================
# 11. Variable importance — nominal vs effective weights
# =====================================================================

def plot_variable_importance(
    importance_data: dict,
    output_path: str,
    title: str = "Variable Importance: Data Composition & Country Contributions",
):
    """
    Three-panel variable importance chart.

    Panels:
        Left:   Effective observation share per sector (data-driven).
        Centre: Country contributions — Pearson r with composite index.
        Right:  Sector contributions — Pearson r with composite index.

    Sector weights are not shown — the composite index uses an equal-weight
    mean across sectors with data, since GDELT provides no sector tags and
    ~99% of observations land in 'unclassified'.

    Reference for dominance analysis:
        Grömping, U. (2007). Estimators of Relative Importance in Linear
        Regression Based on Variance Decomposition. The American
        Statistician, 61(2), 139-147.
    """
    _apply_style()

    # colour map for sectors — consistent with config COLORS
    SECTOR_COLORS = {
        "oil_gas":       BBG_TEAL,
        "banking":       BBG_GREEN,
        "real_estate":   BBG_ORANGE,
        "tourism":       BBG_PURPLE,
        "technology":    BBG_BLUE,
        "unclassified":  "#888888",
    }
    COUNTRY_COLORS = {
        "UAE": BBG_ORANGE,
        "KSA": BBG_GREEN,
        "QAT": BBG_BLUE,
        "KWT": BBG_TEAL,
        "BHR": BBG_PURPLE,
        "OMN": "#888888",
    }

    fig, (ax_eff, ax_ctry, ax_sect) = plt.subplots(1, 3, figsize=(16, 6), facecolor=BBG_BG)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01,
                 color=BBG_ORANGE, fontfamily="monospace")

    effective = importance_data.get("effective_sector_obs", {})
    country_corr = importance_data.get("country_correlations", {})
    sector_corr = importance_data.get("sector_correlations", {})

    sectors_ordered = sorted(effective.keys(), key=lambda s: effective.get(s, 0))

    # ── Panel 1: Effective observation share ──
    ax_eff.set_facecolor(BBG_AXES)
    eff_vals = [effective.get(s, 0) * 100 for s in sectors_ordered]
    colors_eff = [SECTOR_COLORS.get(s, "#888888") for s in sectors_ordered]
    bars_eff = ax_eff.barh(
        sectors_ordered, eff_vals,
        color=colors_eff, alpha=0.85, edgecolor="none",
    )
    max_eff = max(eff_vals) if eff_vals else 100
    for bar, v in zip(bars_eff, eff_vals):
        ax_eff.text(
            v + max_eff * 0.01, bar.get_y() + bar.get_height() / 2,
            f"{v:.1f}%", va="center", fontsize=9,
            color=BBG_TEXT, fontfamily="monospace",
        )
    ax_eff.set_xlabel("Share of Observations (%)", fontsize=9, color=BBG_SUBTEXT)
    ax_eff.set_title("OBSERVATION SHARE\n(After confidence filter)",
                     fontsize=10, color=BBG_ORANGE, fontfamily="monospace", loc="left")
    ax_eff.set_xlim(0, max_eff * 1.2)
    ax_eff.tick_params(colors=BBG_SUBTEXT)
    ax_eff.spines["top"].set_visible(False)
    ax_eff.spines["right"].set_visible(False)
    ax_eff.spines["bottom"].set_color(BBG_GRID)
    ax_eff.spines["left"].set_color(BBG_GRID)
    ax_eff.grid(axis="x", color=BBG_GRID, linewidth=0.5, alpha=0.5)

    # ── Panel 3: Country contributions (Pearson r) ──
    ax_ctry.set_facecolor(BBG_AXES)
    if country_corr:
        ctry_names = list(country_corr.keys())
        ctry_r = [country_corr[c]["r"] for c in ctry_names]
        ctry_p = [country_corr[c]["p"] for c in ctry_names]
        ctry_n = [country_corr[c]["n"] for c in ctry_names]
        ctry_colors = [COUNTRY_COLORS.get(c, "#888888") for c in ctry_names]

        # sort by abs(r)
        order = np.argsort(np.abs(ctry_r))
        ctry_names = [ctry_names[i] for i in order]
        ctry_r = [ctry_r[i] for i in order]
        ctry_p = [ctry_p[i] for i in order]
        ctry_n = [ctry_n[i] for i in order]
        ctry_colors = [ctry_colors[i] for i in order]

        bars_c = ax_ctry.barh(
            ctry_names, ctry_r,
            color=ctry_colors, alpha=0.85, edgecolor="none",
        )
        for bar, r_val, p_val, n_val in zip(bars_c, ctry_r, ctry_p, ctry_n):
            sig_star = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
            ax_ctry.text(
                r_val + (0.01 if r_val >= 0 else -0.01),
                bar.get_y() + bar.get_height() / 2,
                f"{r_val:+.3f}{sig_star}  (n={n_val})",
                va="center", ha="left" if r_val >= 0 else "right",
                fontsize=9, color=BBG_TEXT, fontfamily="monospace",
            )
        ax_ctry.axvline(x=0, color=BBG_SUBTEXT, linewidth=0.6)
        abs_max = max(abs(r) for r in ctry_r) if ctry_r else 0.5
        ax_ctry.set_xlim(-abs_max - 0.15, abs_max + 0.15)
    else:
        ax_ctry.text(0.5, 0.5, "No country scores available",
                     ha="center", va="center", color=BBG_SUBTEXT,
                     transform=ax_ctry.transAxes)

    ax_ctry.set_xlabel("Pearson r  vs  Composite Index", fontsize=9, color=BBG_SUBTEXT)
    ax_ctry.set_title(
        "COUNTRY CONTRIBUTIONS\n(Correlation with composite index, * p<0.05)",
        fontsize=10, color=BBG_ORANGE, fontfamily="monospace", loc="left",
    )
    ax_ctry.tick_params(colors=BBG_SUBTEXT)
    ax_ctry.spines["top"].set_visible(False)
    ax_ctry.spines["right"].set_visible(False)
    ax_ctry.spines["bottom"].set_color(BBG_GRID)
    ax_ctry.spines["left"].set_color(BBG_GRID)
    ax_ctry.grid(axis="x", color=BBG_GRID, linewidth=0.5, alpha=0.5)

    # ── Panel 4: Sector correlations ──
    ax_sect.set_facecolor(BBG_AXES)
    if sector_corr:
        sect_names = list(sector_corr.keys())
        sect_r = [sector_corr[s]["r"] for s in sect_names]
        sect_p = [sector_corr[s]["p"] for s in sect_names]
        sect_n = [sector_corr[s]["n"] for s in sect_names]
        sect_colors = [SECTOR_COLORS.get(s, "#888888") for s in sect_names]

        order_s = np.argsort(np.abs(sect_r))
        sect_names = [sect_names[i] for i in order_s]
        sect_r = [sect_r[i] for i in order_s]
        sect_p = [sect_p[i] for i in order_s]
        sect_n = [sect_n[i] for i in order_s]
        sect_colors = [sect_colors[i] for i in order_s]

        bars_s = ax_sect.barh(
            sect_names, sect_r,
            color=sect_colors, alpha=0.85, edgecolor="none",
        )
        for bar, r_val, p_val, n_val in zip(bars_s, sect_r, sect_p, sect_n):
            sig_star = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
            ax_sect.text(
                r_val + (0.01 if r_val >= 0 else -0.01),
                bar.get_y() + bar.get_height() / 2,
                f"{r_val:+.3f}{sig_star}  (n={n_val})",
                va="center", ha="left" if r_val >= 0 else "right",
                fontsize=9, color=BBG_TEXT, fontfamily="monospace",
            )
        ax_sect.axvline(x=0, color=BBG_SUBTEXT, linewidth=0.6)
        abs_max_s = max(abs(r) for r in sect_r) if sect_r else 0.5
        ax_sect.set_xlim(-abs_max_s - 0.15, abs_max_s + 0.15)
    else:
        ax_sect.text(0.5, 0.5, "Insufficient sector variation\n(GDELT dominates — unclassified only)",
                     ha="center", va="center", color=BBG_SUBTEXT,
                     transform=ax_sect.transAxes, fontsize=9)

    ax_sect.set_xlabel("Pearson r  vs  Composite Index", fontsize=9, color=BBG_SUBTEXT)
    ax_sect.set_title(
        "SECTOR CONTRIBUTIONS\n(Correlation with composite index, * p<0.05)",
        fontsize=10, color=BBG_ORANGE, fontfamily="monospace", loc="left",
    )
    ax_sect.tick_params(colors=BBG_SUBTEXT)
    ax_sect.spines["top"].set_visible(False)
    ax_sect.spines["right"].set_visible(False)
    ax_sect.spines["bottom"].set_color(BBG_GRID)
    ax_sect.spines["left"].set_color(BBG_GRID)
    ax_sect.grid(axis="x", color=BBG_GRID, linewidth=0.5, alpha=0.5)

    fig.text(
        0.02, 0.01,
        "Note: Observation share = actual article count per sector after confidence filter.  "
        "Composite index uses equal-weight mean (no market-cap weights applied).  "
        "Reference: Grömping (2007).",
        fontsize=8, color=BBG_SUBTEXT, fontfamily="monospace",
    )

    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=BBG_BG, edgecolor="none")
    plt.close(fig)
    return output_path


# =====================================================================
# 12. BBVA Research-style smoothed dashboard
# =====================================================================

def plot_bbva_style(
    index_df: pd.DataFrame,
    benchmarks: Dict[str, pd.Series],
    output_path: str,
    title: str = "MENA Sentiment Index — Smoothed Overview",
):
    """
    Clean two-panel chart inspired by BBVA Research Economic Watch format.

    Design principles:
      - Primary series is the 3-month (90-day) smoothed index; the
        fast EWM-14d is shown as a faint background to indicate
        short-term volatility without dominating the chart.
      - ±1σ rolling confidence band around the 3-month smooth gives
        a sense of estimation uncertainty.
      - PMI panel uses bar charts coloured by expansion/contraction
        regime (PMI ≥ 50 → green; PMI < 50 → red) following the
        convention of BBVA Research GCC Economic Watch reports.
      - All y-axes auto-scale from actual data.
      - Neutral 50 line annotated on both axes.
      - GCC macro event annotations on both panels.

    Dual smoothing rationale:
        The fast EWM-14d captures regime shifts within weeks.
        The 3-month smooth tracks the underlying economic cycle,
        comparable to the GDP-growth filter used by BBVA Research
        in their Nowcasting publications (Camacho & Perez-Quiros,
        2010; BBVA Research Working Paper 11/07).

    References:
        BBVA Research (2023). UAE Economic Outlook.
        Camacho, M. & Perez-Quiros, G. (2010). Introducing the
        Euro-STING: Short Term INdicator of euro area Growth.
        Journal of Applied Econometrics, 25(4), 663-694.
    """
    _apply_style()

    fig, axes = plt.subplots(
        2, 1, figsize=(14, 9), height_ratios=[3, 2], sharex=False,
    )
    fig.suptitle(
        title, fontsize=15, fontweight="bold", y=0.99,
        color=BBG_ORANGE, fontfamily="monospace",
    )

    # ── shared data ──
    sent_fast   = index_df["index_level"].resample("MS").mean().dropna()
    sent_smooth = (
        index_df["index_level_smooth"].resample("MS").mean().dropna()
        if "index_level_smooth" in index_df.columns
        else sent_fast.rolling(3).mean().dropna()
    )

    # ── Panel 1: Dual-smoothed sentiment ──
    ax1 = axes[0]
    ax1.set_facecolor(BBG_AXES)

    # Fast signal (faint background)
    ax1.plot(
        sent_fast.index, sent_fast.values,
        color=BBG_ORANGE, linewidth=0.8, alpha=0.35,
        label="EWM 14-day (fast signal)", zorder=2,
    )

    # 3-month smooth — primary series
    ax1.plot(
        sent_smooth.index, sent_smooth.values,
        color=BBG_ORANGE, linewidth=2.4,
        label="3-month smooth (cycle signal)", zorder=4,
    )

    # ±1σ rolling confidence band around the 3-month smooth
    roll_std = sent_fast.rolling(3, min_periods=2).std()
    roll_std = roll_std.reindex(sent_smooth.index).fillna(method="ffill")
    ax1.fill_between(
        sent_smooth.index,
        (sent_smooth - roll_std).clip(lower=0),
        (sent_smooth + roll_std).clip(upper=100),
        alpha=0.18, color=BBG_ORANGE, label="±1σ band", zorder=1,
    )

    # Expansion/contraction fill relative to neutral 50
    ax1.fill_between(
        sent_smooth.index, 50, sent_smooth.values,
        where=sent_smooth.values >= 50,
        alpha=0.10, color=BBG_GREEN, interpolate=True,
    )
    ax1.fill_between(
        sent_smooth.index, 50, sent_smooth.values,
        where=sent_smooth.values < 50,
        alpha=0.10, color=BBG_RED, interpolate=True,
    )

    ax1.axhline(y=50, color=COLORS["zero_line"], linewidth=1.0,
                linestyle="--", alpha=0.7)
    ax1.text(
        sent_smooth.index[-1], 50.5, "  Neutral (50)",
        fontsize=8, color=COLORS["zero_line"], va="bottom",
        fontfamily="monospace",
    )

    ax1.set_ylabel("Sentiment Index (0-100)", fontsize=10)
    _autoscale_sentiment(ax1, sent_smooth)
    ax1.legend(loc="upper left", fontsize=8, framealpha=0.85)
    _add_event_lines(ax1)
    _format_date_axis(ax1)
    _add_watermark(ax1)

    # ── Panel 2: PMI economic cycle ──
    ax2 = axes[1]
    ax2.set_facecolor(BBG_AXES)

    pmi_key = next((k for k in ["PMI_UAE", "PMI_KSA"] if k in benchmarks), None)
    if pmi_key is not None:
        pmi = benchmarks[pmi_key].dropna()

        # Bars coloured by expansion/contraction regime
        bar_colors = [BBG_GREEN if v >= 50 else BBG_RED for v in pmi.values]
        ax2.bar(
            pmi.index, pmi.values - 50,   # centre bars on 50
            bottom=50,
            width=20,                      # approx 20-day bar width for monthly
            color=bar_colors, alpha=0.75, edgecolor="none",
            label=pmi_key.replace("_", " "),
        )
        ax2.axhline(y=50, color=COLORS["zero_line"], linewidth=1.0,
                    linestyle="--", alpha=0.7)
        ax2.text(
            pmi.index[-1], 50.3, "  Expansion / Contraction (50)",
            fontsize=8, color=COLORS["zero_line"], va="bottom",
            fontfamily="monospace",
        )

        # Sentiment 3-month smooth on secondary axis
        ax2b = ax2.twinx()
        ax2b.set_facecolor(BBG_AXES)
        common = sent_smooth.index.intersection(pmi.index)
        if len(common) > 6:
            ax2b.plot(
                common, sent_smooth.reindex(common).values,
                color=BBG_ORANGE, linewidth=1.8, alpha=0.8,
                label="Sentiment 3m (right)",
            )
            _autoscale_sentiment(ax2b, sent_smooth.reindex(common))
            ax2b.set_ylabel("Sentiment (0-100)", color=BBG_ORANGE, fontsize=9)
            ax2b.tick_params(axis="y", labelcolor=BBG_ORANGE)
            ax2b.spines["right"].set_color(BBG_GRID)
            ax2b.spines["top"].set_visible(False)

            lines1, lbls1 = ax2.get_legend_handles_labels()
            lines2, lbls2 = ax2b.get_legend_handles_labels()
            ax2.legend(lines1 + lines2, lbls1 + lbls2,
                       loc="upper left", fontsize=8, framealpha=0.85)
        else:
            ax2.legend(loc="upper left", fontsize=8)

        # PMI y-axis auto-scale
        pmi_lo = float(pmi.min()) - 2
        pmi_hi = float(pmi.max()) + 2
        if (pmi_hi - pmi_lo) < 10:
            ax2.set_ylim(max(40.0, pmi_lo), min(60.0, pmi_hi))
        else:
            ax2.set_ylim(pmi_lo, pmi_hi)
        ax2.set_ylabel(f"{pmi_key.replace('_', ' ')} (PMI)", fontsize=10)

        # Expansion / contraction region labels
        y_top = ax2.get_ylim()[1]
        y_bot = ax2.get_ylim()[0]
        ax2.text(
            pmi.index[2], y_top - 0.3, "▲ Expansion",
            fontsize=8, color=BBG_GREEN, va="top", fontfamily="monospace",
        )
        ax2.text(
            pmi.index[2], y_bot + 0.3, "▼ Contraction",
            fontsize=8, color=BBG_RED, va="bottom", fontfamily="monospace",
        )
    else:
        ax2.text(0.5, 0.5, "PMI data not available",
                 ha="center", va="center", color=BBG_SUBTEXT,
                 transform=ax2.transAxes, fontsize=10)

    _add_event_lines(ax2)
    _format_date_axis(ax2)

    fig.text(
        0.02, 0.01,
        "Smoothing: EWM half-life 14d (fast) + 90-day trailing mean (slow).  "
        "PMI: S&P Global.  Source: GDELT DOC API v2 + FinBERT.",
        fontsize=8, color=BBG_SUBTEXT, fontfamily="monospace",
    )
    fig.text(
        0.98, 0.01,
        "MENA Sentiment Index  ·  Universidad Loyola Andalucía",
        fontsize=8, color=BBG_SUBTEXT, fontfamily="monospace", ha="right",
    )

    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=BBG_BG, edgecolor="none")
    plt.close(fig)
    return output_path
