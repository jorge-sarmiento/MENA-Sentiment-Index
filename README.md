# MENA Sentiment Index

A text-based sentiment index for Gulf Cooperation Council financial markets, constructed from English-language media coverage of the region. The pipeline ingests articles from GDELT and RSS feeds, scores them with FinBERT, classifies by economic sector, and aggregates into a daily composite index. Validation is performed against equity benchmarks (DFM General Index, Tadawul All Share), Brent crude, and a Google Trends economic activity proxy.

---

## Motivation

Quantitative sentiment measurement in emerging markets lags developed-market practice by a wide margin. For the GCC specifically, three structural gaps persist. First, no publicly available sentiment index exists for the region — the closest proxies are PMI surveys (monthly, delayed) or ad hoc media trackers with no formal methodology. Second, the financial media covering the Gulf operates across English and Arabic, but systematic NLP coverage of either language for GCC markets is effectively nonexistent in the public domain. Third, the relationship between media sentiment and GCC asset prices has received minimal empirical attention, despite a growing literature on sentiment-return dynamics in developed markets (Tetlock, 2007; Garcia, 2013; Baker and Wurgler, 2006).

This project constructs a daily sentiment index from English-language financial media covering the GCC. The index is designed to serve as an input for macro trading signals, risk monitoring dashboards, and alternative data research in the region.


## Methodology

### Data Sources

The pipeline draws from two complementary channels:

**GDELT 2.0 Global Knowledge Graph.** The GDELT project monitors broadcast, print, and web news worldwide at 15-minute resolution, tagging each article with tone scores, geographic references, and thematic categories. We query the GDELT Timeline API filtered by GCC source countries (AE, SA, QA, KW, BH, OM) and economic themes, extracting daily average tone and article volume from February 2015 to present. This provides the historical backbone of the index.

**RSS feeds from GCC financial media.** Fourteen English-language feeds are polled for current articles: Gulf News Business, Arabian Business, Zawya, The National Business, Khaleej Times Business, Gulf Business, Arab News Business, Reuters Middle East, Argaam English, Mubasher English, Saudi Gazette Business, MEED, Trade Arabia, and Gulf Today Business. These feeds provide the real-time layer that keeps the index current between GDELT update cycles.

### Sentiment Scoring

All articles are scored using FinBERT (Araci, 2019), a BERT model pre-trained on financial phraseology with native positive/negative/neutral classification. FinBERT was selected over general-purpose sentiment models because financial text carries domain-specific polarity — terms like "restructuring" or "tightening" have different connotations in financial versus general contexts (Loughran and McDonald, 2011).

Each article receives a continuous tone score in [-1, +1] and a model confidence estimate. Articles where FinBERT confidence falls below 0.60 are discarded to reduce noise from ambiguous or non-financial content.

### Sector Classification

Articles are tagged into six economic sectors using a keyword taxonomy calibrated to GCC market structure: oil and gas, real estate, banking and finance, tourism and hospitality, technology and telecoms, and industrial. Unclassified articles contribute to the aggregate index but are excluded from sector-level analysis.

### Index Construction

The daily composite index follows a three-step aggregation:

1. **Article-level scores** are averaged within each day, weighted by FinBERT confidence. Days with fewer than three scored articles are interpolated to avoid spurious volatility from thin coverage.

2. **Exponential smoothing** with a 14-day halflife removes high-frequency noise while preserving regime shifts. The halflife was selected to approximate the decay rate of news impact on GCC equity returns observed in preliminary analysis.

3. **Z-score normalization** maps the smoothed series to a [0, 100] scale centered at 50 (neutral). This makes the index interpretable across time periods with different baseline coverage volumes.

Sector-level sub-indices follow the same procedure applied to sector-filtered articles.

### Validation Benchmarks

The index is evaluated against four benchmarks selected to capture different facets of GCC economic activity:

- **DFM General Index** (DFMGI): Broad UAE equity market sentiment.
- **Tadawul All Share Index** (TASI): Saudi equity market, the largest in the GCC by capitalization.
- **Brent crude futures** (BZ=F): The dominant macro driver for GCC fiscal balances and investor sentiment.
- **Google Trends economic proxy**: A composite of search volume for economically relevant terms ("jobs UAE", "real estate Dubai", "Saudi Vision 2030"), following Woloszko (2020).

Validation tests include Pearson and Spearman correlation, Granger causality (Granger, 1969) at lags 1 through 6, and rolling 90-day correlation to assess time-varying co-movement.


## Project Structure

```
mena-sentiment-index/
    main.py                                 # Pipeline orchestration
    requirements.txt
    src/
        config.py                           # All parameters, feeds, palette
        data/
            gdelt_collector.py              # GDELT Timeline API backfill
            rss_collector.py                # Real-time RSS ingestion
            market_data.py                  # Equity, commodity, alt-data benchmarks
            synthetic.py                    # Calibrated data for offline mode
        nlp/
            sentiment_engine.py             # FinBERT scoring pipeline
            sector_classifier.py            # Keyword-based sector tagging
        index/
            index_builder.py                # Composite index construction
        validation/
            benchmark_tests.py              # Granger, correlation, stationarity
        visualization/
            style.py                        # Institutional palette and formatting
            plots.py                        # Diagnostic and presentation charts
    outputs/
        figures/
        series/
        validation/
```


## Requirements

Python 3.10 or later. Dependencies are listed in `requirements.txt`. The FinBERT model (~500MB) is downloaded automatically on first execution via HuggingFace Hub.


## Usage

```bash
# Offline demonstration (instant, uses calibrated synthetic data)
python main.py --offline

# Live pipeline (requires internet, ~15-20 minutes for full backfill)
python main.py
```

The offline mode generates the same outputs and validation tests using synthetic data calibrated to match the statistical properties of actual GCC media coverage. This allows full pipeline inspection without API dependencies. Running in live mode replaces synthetic data with real GDELT and RSS feeds.


## Limitations and Future Work

**English-only coverage.** This version processes English-language sources exclusively. English captures roughly 70% of institutional-grade GCC financial media, but Arabic-language outlets — particularly for Saudi domestic coverage — carry signals not reflected in the English corpus. An Arabic extension using AraBERT (Antoun et al., 2020) is a planned next step.

**Sector classifier precision.** The keyword-based taxonomy is a first approximation. Articles spanning multiple sectors are assigned to the dominant match, which introduces some misclassification. A fine-tuned text classifier would improve precision.

**Synthetic data caveat.** The offline demonstration uses calibrated synthetic data. Validation metrics from offline mode should be interpreted as pipeline verification, not empirical findings. Live-mode results with real data will differ.


## References

- Araci, D. (2019). FinBERT: Financial Sentiment Analysis with Pre-trained Language Models. *arXiv:1908.10063*.
- Baker, M. and Wurgler, J. (2006). Investor Sentiment and the Cross-Section of Stock Returns. *Journal of Finance*, 61(4), 1645-1680.
- Garcia, D. (2013). Sentiment During Recessions. *Journal of Finance*, 68(3), 1267-1300.
- Granger, C.W.J. (1969). Investigating Causal Relations by Econometric Models and Cross-Spectral Methods. *Econometrica*, 37(3), 424-438.
- Loughran, T. and McDonald, B. (2011). When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks. *Journal of Finance*, 66(1), 35-65.
- Tetlock, P.C. (2007). Giving Content to Investor Sentiment: The Role of Media in the Stock Market. *Journal of Finance*, 62(3), 1139-1168.
- Woloszko, N. (2020). Tracking Activity in Real Time with Google Trends. *OECD Economics Department Working Papers*, No. 1634.

---

## Disclaimer

This project was developed independently for educational and research purposes. It is not affiliated with, endorsed by, or representative of any current or former employer. Nothing in this repository constitutes investment advice, a recommendation, or an offer to buy or sell any security.

---

*Built with Python, Polars, FinBERT, and GDELT.*
