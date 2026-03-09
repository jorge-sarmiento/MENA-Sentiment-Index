# MENA Sentiment Index

NLP-based economic sentiment index for GCC markets, constructed from systematic processing of English-language financial media coverage across the Gulf region.

**Author:** Jorge Sarmiento Laya  
**Period:** 2015–2025 (daily frequency)  
**Status:** Pipeline operational | Validation in progress

---

## Overview

This repository constructs a daily composite sentiment index for the Gulf Cooperation Council economies by processing financial media articles from GDELT and MENAFN RSS feeds. The pipeline scores articles using FinBERT (Araci, 2019), classifies by economic sector, and aggregates into a daily composite index rescaled to a 0–100 diffusion format centered at 50.

The index is validated against five observable benchmarks — S&P Global PMI for UAE and Saudi Arabia, the DFM General Index, the Tadawul All Share Index, and Brent crude — using formal statistical tests including Granger causality, cross-correlation analysis, and out-of-sample split-sample testing.

---

## Motivation

Quantitative sentiment measurement in emerging markets lags developed-market practice by a wide margin. For the GCC specifically, three structural gaps persist. First, no publicly available sentiment index exists for the region — the closest proxies are PMI surveys (monthly, delayed) or ad hoc media trackers with no formal methodology. Second, the financial media covering the Gulf operates across English and Arabic, but systematic NLP coverage for GCC markets is effectively nonexistent in the public domain. Third, the relationship between media sentiment and GCC asset prices has received minimal empirical attention, despite a growing literature on sentiment-return dynamics in developed markets (Tetlock, 2007; Garcia, 2013; Baker & Wurgler, 2006).

This project constructs a daily sentiment index from English-language financial media covering the GCC. The index is designed to serve as an input for macro trading signals, risk monitoring dashboards, and alternative data research in the region.

---

## Architecture Decisions

### Why English-only (no Arabic NLP)

An earlier version of this project included an Arabic-language scoring pipeline using AraBERT (Antoun et al., 2020) via zero-shot classification. After a thorough literature review and empirical testing, this component was removed for three reasons:

1. **Methodological invalidity.** AraBERT's base model (`aubmindlab/bert-base-arabertv02`) is a masked language model, not an NLI-trained model. Using it for zero-shot classification produces statistically meaningless confidence scores (Yin et al., 2019). The only valid zero-shot approach would require an NLI-trained multilingual model such as `joeddav/xlm-roberta-large-xnli`, which introduces its own domain-shift problems for Arabic financial text.

2. **Absence of domain-specific Arabic models.** No sentiment model fine-tuned on Arabic financial text currently exists in the public domain. CAMeL-Lab's Arabic sentiment model is trained on social media, not financial news. MarBERT (Abdul-Mageed et al., 2021) would require manual fine-tuning on a labeled GCC financial corpus that does not exist.

3. **Institutional media coverage is predominantly English.** The outlets that drive GCC market narratives — Gulf News, Arabian Business, Zawya, MENAFN, Reuters MENA — publish primarily in English. Arabic-language outlets skew toward editorial commentary, introducing stylistic bias that current Arabic NLP models cannot control for.

This limitation is acknowledged transparently rather than masked by a weak model that would contaminate the composite index with noise.

### Why PMI instead of Google Trends

The original validation used a Google Trends economic activity proxy as the primary benchmark. After reviewing Woloszko (2020) and Choi & Varian (2012), the architecture was upgraded to use the S&P Global PMI for UAE and Saudi Arabia as primary benchmarks. PMI is the established diffusion index for measuring economic conditions, published monthly since 2009 for both countries, and provides a direct construct validity test: a well-functioning sentiment index should co-move with PMI because both measure business conditions through different channels.

Google Trends remains available as a supplementary benchmark but is no longer the primary validation target.

### Why Loughran-McDonald baseline

Following Huang, Wang & Yang (2023), who demonstrate FinBERT's superiority over dictionary methods in controlled comparisons, this pipeline implements a parallel Loughran-McDonald (2011) dictionary-based scoring path. Both methods are applied to the same article corpus, and the resulting indices are compared against identical benchmarks. This isolates the value-added of the transformer model and provides a naive baseline that justifies model complexity to reviewers.

---

## Methodology

### Data Ingestion

Two parallel pipelines collect article-level data:

- **GDELT 2.0 Timeline API:** Historical article tone, themes, and source metadata filtered by GCC FIPS country codes and economic theme prefixes. Provides backfill coverage from 2015 (Leetaru & Schrodt, 2013).
- **MENAFN RSS feeds:** Real-time monitoring of 15 English-language GCC financial feeds — 6 country feeds (UAE, KSA, Qatar, Kuwait, Bahrain, Oman), 4 sector feeds (Business, Oil & Energy, Economics, Real Estate), 2 aggregate feeds, plus Reuters MENA and 2 Google News topic feeds.

### NLP Scoring

Each article is scored using **FinBERT** (ProsusAI/finbert), a BERT-base model fine-tuned on the Financial PhraseBank (Malo et al., 2014). Articles receive a continuous tone score in [-1, +1] where positive articles score +confidence and negative articles score -confidence. Articles below the confidence floor of 0.60 are discarded.

A parallel **Loughran-McDonald dictionary** scoring path produces an alternative index for model comparison (Loughran & McDonald, 2011).

### Sector Classification

Articles are classified into six GCC-relevant sectors via keyword matching: oil & gas (30%), banking (25%), real estate (20%), tourism (10%), technology (5%), and unclassified (10%). Weights reflect approximate GCC market-cap composition (MSCI GCC Countries Index, 2024). Fixed weights are preferred over estimated weights to avoid introducing estimation error in small cross-sections (DeMiguel, Garlappi & Uppal, 2009).

### Index Construction

The composite index follows a three-step aggregation (Baker & Wurgler, 2006; Garcia, 2013):

1. **Daily cross-section:** Confidence-weighted mean tone within each sector.
2. **Sector aggregation:** Fixed-weight combination across sectors.
3. **Temporal smoothing:** Exponentially weighted moving average (half-life = 14 days) to suppress day-to-day noise while preserving regime shifts.

The final index is rescaled to a 0–100 range centered at 50 (neutral), where one standard deviation equals 15 index points, following the PMI diffusion index convention.

### Validation Protocol

Four levels of statistical validation:

- **Construct validity:** Contemporaneous Pearson and Spearman correlations with PMI and equity returns.
- **Predictive validity:** Granger causality tests (Granger, 1969) at lags 1–6 months, using OLS-based F-tests on stationary series.
- **Lead-lag structure:** Full cross-correlation profiles from -12 to +12 months identifying whether sentiment leads or lags each benchmark.
- **Out-of-sample robustness:** Temporal split at July 2021, with all validation metrics reported separately for training (2015–2021) and test (2021–2025) periods (Clark & West, 2007).

### Regime Detection

A two-state Gaussian Hidden Markov Model (Hamilton, 1989) is fitted to the monthly sentiment index to identify risk-on and risk-off regimes. Regime labels are assigned by mean sentiment level and validated against equity benchmark conditional statistics (Guidolin & Timmermann, 2008). BIC comparison for K=2,3 states is reported.

---

## Visualizations

### Dashboard
![Dashboard](outputs/figures/01_Dashboard.png)
Three-panel overview: sentiment index with PMI overlay (top), sentiment vs DFM equity index (middle), and daily article volume (bottom). Major GCC events annotated (MacKinlay, 1997).

### Sector Decomposition
![Sector Heatmap](outputs/figures/02_Sector_Heatmap.png)
Monthly heatmap showing sentiment intensity across six GCC sectors.

### Lead-Lag Structure
![Cross-Correlation](outputs/figures/03_Cross_Correlation.png)
Cross-correlation profiles against PMI, DFM, Brent, and Tadawul at lags from -12 to +12 months.

### Granger Causality
![Granger](outputs/figures/04_Granger_Causality.png)
F-statistics from bivariate Granger tests. Green bars indicate significance at the 5% level.

### Country Breakdown
![Country](outputs/figures/05_Country_Breakdown.png)
Monthly sentiment by GCC country.

### Rolling Correlation
![Rolling](outputs/figures/06_Rolling_Correlation.png)
Time-varying 24-month rolling correlation with benchmarks.

### Regime Detection
![Regimes](outputs/figures/07_Regime_Detection.png)
Sentiment index with HMM-detected risk-on/risk-off regime shading and posterior probability panel.

### Model Comparison
![Comparison](outputs/figures/08_Model_Comparison.png)
FinBERT index vs Loughran-McDonald dictionary baseline.

---

## Project Structure

```
mena-sentiment-index/
    main.py                                 # Pipeline orchestration (8 steps)
    requirements.txt
    data/
        benchmarks/
            uae_pmi_monthly.csv             # S&P Global UAE PMI (Eulerpool)
            ksa_pmi_monthly.csv             # S&P Global KSA PMI (DataSaudi)
        dictionaries/                       # LM word lists (optional, core embedded)
    src/
        config.py                           # All parameters, feeds, events, palette
        data/
            gdelt_collector.py              # GDELT 2.0 Timeline API backfill
            rss_collector.py                # MENAFN + Reuters RSS ingestion
            market_data.py                  # PMI CSV + Yahoo Finance loader
        nlp/
            sentiment_engine.py             # FinBERT scoring pipeline
            lm_dictionary.py                # Loughran-McDonald baseline
        index/
            index_builder.py                # Composite index construction
        analysis/
            regime_detector.py              # Gaussian HMM regime detection
        validation/
            benchmark_tests.py              # Granger, cross-corr, ADF, OOS split
            model_comparison.py             # FinBERT vs LM comparison
        visualization/
            plots.py                        # 8 institutional-quality charts
    outputs/
        figures/                            # Generated charts
        series/                             # CSV time series exports
        validation/                         # Validation summary tables
```

---

## Installation and Usage

### Prerequisites

- Python 3.9+
- Internet connection (GDELT API, MENAFN RSS feeds, Yahoo Finance)
- ~500MB disk for FinBERT model (downloaded on first run)

### Setup

```bash
git clone https://github.com/jorge-sarmiento/MENA-Sentiment-Index.git
cd MENA-Sentiment-Index
pip install -r requirements.txt
```

### Run

```bash
python main.py
```

The pipeline executes 8 steps: data ingestion → LM baseline scoring → index construction → benchmark loading → validation (full + OOS + model comparison) → regime detection → visualization → CSV export.

---

## Benchmark Data

PMI benchmark files are included in `data/benchmarks/`:

| Series | Source | Observations | Period |
|--------|--------|-------------|--------|
| UAE Manufacturing PMI | S&P Global via Eulerpool | 170 | Dec 2011 – Jan 2026 |
| KSA Manufacturing PMI | Riyad Bank / S&P Global via DataSaudi | 198 | Aug 2009 – Jan 2026 |

Equity and commodity benchmarks (DFM, Tadawul, Brent) are fetched automatically via Yahoo Finance.

---

## References

- Araci, D. (2019). FinBERT: Financial Sentiment Analysis with Pre-trained Language Models. *arXiv:1908.10063*.
- Baker, M. & Wurgler, J. (2006). Investor Sentiment and the Cross-Section of Stock Returns. *Journal of Finance*, 61(4).
- Clark, T.E. & West, K.D. (2007). Approximately Normal Tests for Equal Predictive Accuracy in Nested Models. *Journal of Econometrics*, 138(1), 291-311.
- DeMiguel, V., Garlappi, L., & Uppal, R. (2009). Optimal Versus Naive Diversification. *Review of Financial Studies*, 22(5), 1915-1953.
- Garcia, D. (2013). Sentiment During Recessions. *Journal of Finance*, 68(3), 1267-1300.
- Granger, C.W.J. (1969). Investigating Causal Relations by Econometric Models. *Econometrica*, 37(3), 424-438.
- Guidolin, M. & Timmermann, A. (2008). International Asset Allocation under Regime Switching. *Review of Financial Studies*, 21(2), 889-935.
- Hamilton, J.D. (1989). A New Approach to the Economic Analysis of Nonstationary Time Series. *Econometrica*, 57(2), 357-384.
- Huang, A.H., Wang, H., & Yang, Y. (2023). FinBERT: Extracting Information from Financial Text. *Contemporary Accounting Research*, 40(2), 806-841.
- Leetaru, K. & Schrodt, P.A. (2013). GDELT: Global Data on Events, Location and Tone. ISA Annual Convention.
- Loughran, T. & McDonald, B. (2011). When Is a Liability Not a Liability? *Journal of Finance*, 66(1), 35-65.
- MacKinlay, A.C. (1997). Event Studies in Economics and Finance. *Journal of Economic Literature*, 35(1), 13-39.
- Malo, P. et al. (2014). Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts. *JASIST*, 65(4), 782-796.
- Tetlock, P.C. (2007). Giving Content to Investor Sentiment. *Journal of Finance*, 62(3), 1139-1168.
- Woloszko, N. (2020). Tracking Activity in Real Time with Google Trends. OECD Working Paper No. 1634.
- Yin, W. et al. (2019). Benchmarking Zero-shot Text Classification. *EMNLP-IJCNLP*.

---

## Limitations

**Article volume.** The GCC media ecosystem produces approximately 30 institutional-grade English articles per day, compared to thousands for US markets. This is near-complete coverage of the addressable media rather than a subsample, but the thin cross-section amplifies noise on low-volume days.

**Arabic NLP.** Arabic-language financial media is excluded due to the absence of domain-specific fine-tuned models. This is an active research area — fine-tuning MarBERT (Abdul-Mageed et al., 2021) on a manually labeled corpus of GCC financial articles is a planned extension.

**Sector classifier.** The keyword-based sector classifier is a first approximation. A manually labeled sample of 200+ articles for precision/recall validation is planned. A trained text classifier (e.g., fine-tuned BERT) would improve precision for articles spanning multiple sectors.

**RSS feed fragility.** Most GCC-native outlet RSS feeds (Gulf News, Arabian Business, Zawya, Khaleej Times, The National) were confirmed dead as of February 2026. The pipeline relies on MENAFN as the primary RSS aggregator. GDELT provides the stable historical backbone.
