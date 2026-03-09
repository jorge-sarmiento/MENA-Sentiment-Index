"""
config.py
---------
Central configuration for the MENA Sentiment Index.

All tunable parameters, API endpoints, model identifiers, sector
taxonomies, and visualization aesthetics are declared here. No
parameters are hard-coded in pipeline modules.

Design philosophy:
    Every numerical parameter is accompanied by its methodological
    justification. Where a parameter reflects a modelling choice
    rather than an empirical result, the rationale is stated
    explicitly to facilitate sensitivity analysis.

Sector classification follows a GCC-adapted taxonomy where oil & gas,
banking, and real estate constitute approximately 75 percent of
regional market capitalisation (MSCI GCC Countries Index, 2024).
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List

# ---------------------------------------------------------------------------
# Pipeline parameters
# ---------------------------------------------------------------------------

# GDELT DOC API v2 historical coverage starts January 2017
# (confirmed via official documentation: blog.gdeltproject.org/
# gdelt-doc-2-0-api-debuts/). Earlier dates return empty.
START_DATE = "2017-01-01"
END_DATE   = "2025-12-31"

# Minimum articles per day to compute a cross-sectional score.
# Below this threshold, the daily observation is set to NaN and
# later interpolated by the EWM smoother. The value of 3 is
# conservative; Garcia (2013, §2.1) uses a similar floor for
# daily newspaper columns.
MIN_ARTICLES_PER_DAY = 3

# Rolling window for simple moving average benchmark.
# 21 trading days ≈ one calendar month, consistent with the
# monthly frequency of PMI benchmarks (S&P Global, 2024).
ROLLING_WINDOW_DAYS = 21

# Exponential decay half-life for the primary index smoother.
# A 14-day half-life assigns ~50% cumulative weight to the
# most recent two trading weeks, balancing noise suppression
# against responsiveness to regime shifts. This is comparable
# to the 14-day EWM used by Garcia (2013, §3) for his NYT
# sentiment series.
EWM_HALFLIFE_DAYS = 14

# Index rescaling parameters. The 0-100 range centered at 50
# follows the convention of diffusion indices such as the PMI
# (Lahiri & Monokroussos, 2013). One standard deviation = 15
# index points, chosen so that ±2σ spans [20, 80], keeping
# the index within interpretable bounds.
INDEX_CENTER = 50.0
INDEX_SCALE  = 15.0


# ---------------------------------------------------------------------------
# NLP model identifiers
# ---------------------------------------------------------------------------
# FinBERT (ProsusAI) is a BERT-base model fine-tuned on the
# Financial PhraseBank (Malo et al., 2014) with additional
# financial news corpora. It classifies sentences into
# positive / negative / neutral with softmax confidence.
#
# Reference:
#   Araci, D. (2019). FinBERT: Financial Sentiment Analysis
#   with Pre-trained Language Models. arXiv:1908.10063.
#
# Huang, Wang & Yang (2023) confirm FinBERT outperforms
# dictionary-based methods (Loughran-McDonald) on financial
# headline classification tasks.

FINBERT_MODEL_ID = "ProsusAI/finbert"
MAX_SEQ_LENGTH   = 512

# Batch size for inference. The default of 32 follows the
# HuggingFace Transformers recommended batch size for
# BERT-base on consumer GPUs (Wolf et al., 2020, §4.2).
BATCH_SIZE = 32

# Minimum model confidence to retain an article score.
# Articles below this threshold are discarded to suppress
# noise from ambiguous or off-topic content. The value of
# 0.60 was selected based on the observation that FinBERT
# confidence below 0.60 corresponds to sentences where the
# positive-negative margin is less than 0.20, indicating
# high classification uncertainty.
CONFIDENCE_FLOOR = 0.60


# ---------------------------------------------------------------------------
# GDELT 2.0 configuration
# ---------------------------------------------------------------------------
# GDELT DOC API v2 'timelinetone' mode returns daily average article
# tone as CSV with columns: Date, Series, Value. The tone scale is
# unbounded but empirically ranges from roughly -5 to +5 for most
# economy-related queries (Leetaru & Schrodt, 2013).
#
# Data is stored in per-country master CSVs under data/gdelt/ with
# raw tone values. Normalisation is applied at pipeline runtime so
# both methods can be compared without re-collecting data.
#
# API constraints (validated against official documentation,
# blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/):
#   - Historical coverage starts January 2017
#   - startdatetime/enddatetime in YYYYMMDDHHMMSS format
#   - Timeline modes have no explicit date range cap but long ranges
#     may timeout; we chunk into 12-month windows
#   - Boolean OR and quoted phrases are supported in queries
#   - Rate limiting is aggressive; 45-second delays recommended
#
# Reference:
#   Leetaru, K. & Schrodt, P.A. (2013). GDELT: Global Data
#   on Events, Location and Tone, 1979-2012. ISA Annual Convention.

GDELT_TIMELINE_API = "https://api.gdeltproject.org/api/v2/doc/doc"

# Directory for per-country master CSV files (raw tone, not normalised).
# These CSVs accumulate incrementally across pipeline runs.
GDELT_DATA_DIR = os.path.join("data", "gdelt")

# Search queries by country.
# Simple space-separated keywords work reliably. Each query combines
# country identifiers with an economy keyword so GDELT returns
# articles about the country's economic conditions.
GDELT_COUNTRY_QUERIES: Dict[str, str] = {
    "UAE": "UAE Dubai economy",
    "KSA": "Saudi Arabia economy",
    "QAT": "Qatar Doha economy",
    "KWT": "Kuwait economy",
    "BHR": "Bahrain economy",
    "OMN": "Oman Muscat economy",
}

# ---------------------------------------------------------------------------
# GDELT tone normalisation
# ---------------------------------------------------------------------------
# Raw GDELT tone values are unbounded and vary across countries.
# Two normalisation methods are supported; the pipeline runs both
# and the validation step compares their PMI correlations.
#
# "minmax" : scale to [-1, +1] using observed min/max per country.
#            Pros: bounded output, intuitive scale.
#            Cons: sensitive to outliers, non-stationary range.
#
# "zscore" : standardise to zero mean, unit variance per country.
#            Pros: robust to level shifts, comparable across countries.
#            Cons: unbounded output, requires sufficient observations.
#
# Garcia (2013, §3) uses z-scores for NYT sentiment normalisation.
# Shapiro et al. (2022) use min-max in their News Sentiment Index.
GDELT_TONE_NORMALIZATION = "zscore"  # primary method ("minmax" or "zscore")


# ---------------------------------------------------------------------------
# RSS sources (English)
# ---------------------------------------------------------------------------
# As of February 2026, most GCC-native RSS feeds are dead. MENAFN
# (Middle East North Africa Financial Network, menafn.com) provides
# the most comprehensive working RSS coverage, with feeds by country
# and by industry sector. Reuters MENA and Google News topic feeds
# supplement with international wire coverage.
#
# English-language feeds cover the majority of institutional-grade
# GCC financial media. Arabic-language outlets tend toward editorial
# commentary rather than factual reporting, which introduces a
# stylistic bias that current Arabic NLP models cannot reliably
# control for (see Limitations in README).
#
# Tier weights reflect editorial signal-to-noise ratio for economic
# content. Tier 1 sources are MENAFN's dedicated GCC coverage;
# Tier 2 are international wire services; Tier 3 are broad topic
# feeds from Google News.

@dataclass
class FeedSource:
    name: str
    url: str
    tier: int
    weight: float
    lang: str = "en"
    country: str = "GCC"

# NOTE: Most GCC-native RSS feeds (Gulf News, Arabian Business, Zawya,
# Khaleej Times, The National) were confirmed dead as of February 2026.
# The feed list below was validated on 2026-02-26. MENAFN (Middle East
# North Africa Financial Network) provides the most comprehensive
# working RSS coverage of GCC financial news, with feeds segmented
# by country and sector.

RSS_FEEDS: List[FeedSource] = [
    # Tier 1 — MENAFN country feeds (all URLs confirmed 2026-02-26)
    # Source: https://menafn.com/Rss
    FeedSource("MENAFN UAE",            "https://menafn.com/rss/menafn_UAE.xml",                    1, 1.0, country="UAE"),
    FeedSource("MENAFN Saudi Arabia",   "https://menafn.com/rss/menafn_Saudi_Arabia.xml",           1, 1.0, country="KSA"),
    FeedSource("MENAFN Qatar",          "https://menafn.com/rss/menafn_Qatar.xml",                  1, 1.0, country="QAT"),
    FeedSource("MENAFN Kuwait",         "https://menafn.com/rss/menafn_Kuwait.xml",                 1, 1.0, country="KWT"),
    FeedSource("MENAFN Bahrain",        "https://menafn.com/rss/menafn_Bahrain.xml",                1, 1.0, country="BHR"),
    FeedSource("MENAFN Oman",           "https://menafn.com/rss/menafn_Oman.xml",                   1, 1.0, country="OMN"),
    # Tier 1 — MENAFN sector feeds
    FeedSource("MENAFN Business",       "https://menafn.com/rss/menafn_Business_Finance.xml",       1, 1.0),
    FeedSource("MENAFN Oil & Energy",   "https://menafn.com/rss/menafn_Oil_Energy.xml",             1, 1.0),
    FeedSource("MENAFN Economics",      "https://menafn.com/rss/menafn_Economy.xml",                1, 1.0),
    FeedSource("MENAFN Real Estate",    "https://menafn.com/rss/menafn_Real_Estate_construction.xml", 1, 0.9),
    # Tier 1 — MENAFN aggregate feeds
    FeedSource("MENAFN Top Stories",    "https://menafn.com/rss/menafn_menatopstories.xml",         1, 0.8),
    FeedSource("MENAFN Market Reports", "https://menafn.com/rss/Menafn_Market_Reports_en.xml",      1, 0.9),
    # Tier 2 — International wire services
    # Tier 2 — Reuters (returns HTML, not RSS; kept for future fix)
    FeedSource("Reuters MENA",          "https://www.reuters.com/news/archive/middleeast",          2, 0.7),
    # Tier 3 — Google News topic feeds (reliable fallback)
    # These compensate for MENAFN country feeds that may return
    # malformed XML. Multiple topic queries provide sector coverage.
    FeedSource("Google News GCC Economy",
               "https://news.google.com/rss/search?q=GCC+economy+OR+UAE+economy+OR+Saudi+economy&hl=en&gl=AE&ceid=AE:en",
               3, 0.4),
    FeedSource("Google News Gulf Oil",
               "https://news.google.com/rss/search?q=OPEC+OR+gulf+oil+price+OR+aramco&hl=en&gl=AE&ceid=AE:en",
               3, 0.4),
    FeedSource("Google News UAE Business",
               "https://news.google.com/rss/search?q=Dubai+business+OR+Abu+Dhabi+investment+OR+DIFC&hl=en&gl=AE&ceid=AE:en",
               3, 0.4, country="UAE"),
    FeedSource("Google News Saudi Vision",
               "https://news.google.com/rss/search?q=Saudi+Vision+2030+OR+NEOM+OR+Saudi+investment&hl=en&gl=AE&ceid=AE:en",
               3, 0.4, country="KSA"),
    FeedSource("Google News Gulf Banking",
               "https://news.google.com/rss/search?q=UAE+bank+OR+Saudi+bank+OR+GCC+banking+OR+Islamic+finance&hl=en&gl=AE&ceid=AE:en",
               3, 0.4),
    FeedSource("Google News Gulf Real Estate",
               "https://news.google.com/rss/search?q=Dubai+real+estate+OR+Saudi+real+estate+OR+Gulf+property&hl=en&gl=AE&ceid=AE:en",
               3, 0.4),
]


# ---------------------------------------------------------------------------
# Sector taxonomy
# ---------------------------------------------------------------------------
# Keywords are matched case-insensitively against article text.
# An article may match multiple sectors; the sector with the
# highest keyword hit count is assigned (ties broken by order).
#
# Weights reflect approximate GCC equity market capitalisation
# composition as of 2024 (MSCI GCC Countries Index factsheet).
# These are fixed rather than estimated to avoid introducing
# an additional source of estimation error (DeMiguel, Garlappi
# & Uppal, 2009, §2 on the cost of optimised weights in
# small samples).

SECTOR_KEYWORDS: Dict[str, List[str]] = {
    "oil_gas": [
        "oil", "crude", "brent", "opec", "aramco", "adnoc", "petroleum",
        "refinery", "lng", "natural gas", "hydrocarbon", "barrel", "wti",
        "drilling", "production cut", "output",
    ],
    "real_estate": [
        "real estate", "property", "emaar", "aldar", "damac", "off-plan",
        "residential", "commercial", "mortgage", "rent", "villa",
        "apartment", "construction", "developer",
    ],
    "banking": [
        "bank", "lending", "credit", "loan", "deposit", "npl",
        "fab", "emirates nbd", "al rajhi", "ncb", "dib", "adcb",
        "interest rate", "interbank", "eibor", "saibor",
    ],
    "tourism": [
        "tourism", "hotel", "airline", "travel", "visitor",
        "hospitality", "expo", "entertainment", "emirates airline",
    ],
    "technology": [
        "fintech", "digital", "technology", "startup", "e-commerce",
        "blockchain", "innovation",
    ],
}

SECTOR_WEIGHTS: Dict[str, float] = {
    "oil_gas":       0.30,
    "real_estate":   0.20,
    "banking":       0.25,
    "tourism":       0.10,
    "technology":    0.05,
    "unclassified":  0.10,
}


# ---------------------------------------------------------------------------
# Benchmark configuration
# ---------------------------------------------------------------------------
# Equity and commodity benchmarks are retrieved via Yahoo Finance.
# PMI series are loaded from local CSV files (see data/benchmarks/).

BENCHMARK_TICKERS: Dict[str, str] = {
    "DFM_Index": "DFMGI.AE",
    "Tadawul":   "^TASI.SR",
    "Brent":     "BZ=F",
}

# PMI files (monthly, columns: date, value)
# UAE Manufacturing PMI: S&P Global, retrieved from Eulerpool
#   Research Systems (eulerpool.com). 170 observations, 2011-12
#   to 2026-01.
# KSA Manufacturing PMI: Riyad Bank / S&P Global, retrieved from
#   DataSaudi (datasaudi.sa). 198 observations, 2009-08 to 2026-01.
#
# Reference:
#   Lahiri, K. & Monokroussos, G. (2013). Nowcasting US GDP:
#   The Role of ISM Business Surveys. International Journal of
#   Forecasting, 29(4), 644-658.
PMI_FILES: Dict[str, str] = {
    "PMI_UAE": "data/benchmarks/uae_pmi_monthly.csv",
    "PMI_KSA": "data/benchmarks/ksa_pmi_monthly.csv",
}


# ---------------------------------------------------------------------------
# GCC event calendar (for event study overlays)
# ---------------------------------------------------------------------------
# Major GCC macro events annotated on the sentiment dashboard.
# Dates correspond to the first trading day on or after the event.
#
# Reference for event study methodology:
#   MacKinlay, A.C. (1997). Event Studies in Economics and
#   Finance. Journal of Economic Literature, 35(1), 13-39.

GCC_EVENTS: Dict[str, str] = {
    "2015-11-01": "OPEC refuses production cut",
    "2016-01-15": "Oil below $30/bbl",
    "2017-06-05": "Qatar diplomatic crisis",
    "2019-09-16": "Aramco Abqaiq attack",
    "2019-12-11": "Aramco IPO",
    "2020-03-09": "COVID-19 + oil price war",
    "2020-09-15": "Abraham Accords signed",
    "2021-10-01": "Dubai Expo 2020 opens",
    "2022-02-24": "Russia-Ukraine war begins",
    "2022-10-05": "OPEC+ 2M bpd cut",
    "2023-12-01": "COP28 Dubai",
}


# ---------------------------------------------------------------------------
# Out-of-sample validation split
# ---------------------------------------------------------------------------
# Temporal split for out-of-sample validation. The cutoff date
# is chosen to place COVID-19 (March 2020) in the training set
# and the post-pandemic recovery + Ukraine shock in the test set,
# ensuring distinct regimes in both periods.
#
# Reference:
#   Clark, T.E. & West, K.D. (2007). Approximately Normal Tests
#   for Equal Predictive Accuracy in Nested Models. Journal of
#   Econometrics, 138(1), 291-311.

OOS_SPLIT_DATE = "2021-07-01"


# ---------------------------------------------------------------------------
# Visualization — Bloomberg terminal dark palette
# ---------------------------------------------------------------------------
# Dark-background institutional style modelled on Bloomberg Terminal
# aesthetics: near-black background, orange accent for primary series,
# green/red for directional signals, muted grid on dark axes.

# Background levels
BBG_BG        = "#1E1E1E"   # figure background (outermost)
BBG_AXES      = "#2A2A2A"   # axes background
BBG_GRID      = "#3A3A3A"   # gridline colour
BBG_TEXT      = "#E0E0E0"   # primary text / tick labels
BBG_SUBTEXT   = "#A0A0A0"   # secondary labels, axis labels
BBG_SPINE     = "#3A3A3A"   # spine / border colour
# Accent colours
BBG_ORANGE    = "#FF8C00"   # primary data series (Bloomberg orange)
BBG_ORANGE_DK = "#CC7000"   # secondary / faded version
BBG_GREEN     = "#00C853"   # positive / risk-on
BBG_RED       = "#FF1744"   # negative / risk-off
BBG_BLUE      = "#448AFF"   # benchmark overlay
BBG_PURPLE    = "#E040FB"   # secondary sector
BBG_TEAL      = "#00BCD4"   # tertiary sector
BBG_YELLOW    = "#FFD740"   # event annotation

COLORS: Dict[str, str] = {
    "sentiment":       BBG_ORANGE,
    "sentiment_ema":   BBG_ORANGE_DK,
    "benchmark_pmi":   BBG_BLUE,
    "benchmark_dfm":   BBG_GREEN,
    "benchmark_brent": BBG_TEAL,
    "positive":        BBG_GREEN,
    "negative":        BBG_RED,
    "neutral":         "#888888",
    "confidence_band": "#3A3020",
    "sector_oil":      BBG_TEAL,
    "sector_re":       BBG_ORANGE,
    "sector_bank":     BBG_GREEN,
    "sector_tourism":  BBG_PURPLE,
    "sector_tech":     BBG_BLUE,
    "grid":            BBG_GRID,
    "zero_line":       "#555555",
    "regime_risk_on":  BBG_GREEN,
    "regime_risk_off": BBG_RED,
    "event_line":      BBG_YELLOW,
}

PLOT_RC: Dict[str, object] = {
    "figure.facecolor":    BBG_BG,
    "axes.facecolor":      BBG_AXES,
    "axes.edgecolor":      BBG_SPINE,
    "axes.spines.top":     False,
    "axes.spines.right":   False,
    "axes.grid":           True,
    "grid.color":          BBG_GRID,
    "grid.linewidth":      0.5,
    "grid.alpha":          0.6,
    "text.color":          BBG_TEXT,
    "axes.labelcolor":     BBG_SUBTEXT,
    "xtick.color":         BBG_SUBTEXT,
    "ytick.color":         BBG_SUBTEXT,
    "font.family":         "monospace",
    "font.monospace":      ["Courier New", "Consolas", "DejaVu Sans Mono"],
    "font.size":           10,
    "axes.titlesize":      13,
    "axes.titleweight":    "bold",
    "axes.titlecolor":     BBG_ORANGE,
    "axes.labelsize":      10,
    "xtick.labelsize":     9,
    "ytick.labelsize":     9,
    "legend.fontsize":     9,
    "legend.framealpha":   0.85,
    "legend.facecolor":    BBG_AXES,
    "legend.edgecolor":    BBG_GRID,
    "legend.labelcolor":   BBG_TEXT,
    "figure.dpi":          150,
}
