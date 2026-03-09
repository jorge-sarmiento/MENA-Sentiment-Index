"""
market_data.py
--------------
Benchmark data retrieval for validation of the MENA Sentiment Index.

Loads two categories of benchmarks:

    1. PMI series (monthly): Loaded from local CSV files containing
       S&P Global Purchasing Managers' Index data for UAE and Saudi
       Arabia. PMI is a diffusion index centered at 50, where values
       above 50 indicate expansion (Lahiri & Monokroussos, 2013).

    2. Financial market data (daily): Retrieved via Yahoo Finance
       for GCC equity indices (DFM General Index, Tadawul All Share)
       and Brent crude futures.

All series are aligned to a common monthly frequency for validation
against the sentiment index, following the temporal aggregation
approach of Baker & Wurgler (2006, §2).

References:
    Baker, M. & Wurgler, J. (2006). Investor Sentiment and the
    Cross-Section of Stock Returns. Journal of Finance, 61(4).

    Lahiri, K. & Monokroussos, G. (2013). Nowcasting US GDP:
    The Role of ISM Business Surveys. International Journal of
    Forecasting, 29(4), 644-658.
"""

import logging
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.config import BENCHMARK_TICKERS, PMI_FILES, START_DATE, END_DATE

logger = logging.getLogger(__name__)


def load_pmi(filepath: str, name: str) -> Optional[pd.Series]:
    """
    Load a PMI series from a local CSV file.

    Expected CSV format:
        date,value
        2015-01-01,56.2
        2015-02-01,54.8
        ...

    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    name : str
        Label for logging.

    Returns
    -------
    pd.Series or None
        Monthly PMI series indexed by date, or None if file
        not found.
    """
    if not os.path.exists(filepath):
        logger.warning(f"  PMI file not found: {filepath}")
        logger.warning(f"  Download {name} from Trading Economics or Investing.com")
        return None

    try:
        df = pd.read_csv(filepath, parse_dates=["date"])
        df = df.sort_values("date").set_index("date")
        series = df["value"].astype(float)
        series.name = name

        # ensure monthly frequency
        series.index = series.index.to_period("M").to_timestamp()

        logger.info(f"  {name}: {len(series)} monthly observations "
                    f"({series.index.min():%Y-%m} to {series.index.max():%Y-%m})")
        return series

    except Exception as e:
        logger.error(f"  Failed to load {name}: {e}")
        return None


def _fetch_single_ticker(
    ticker: str,
    name: str,
    start: str,
    end: str,
    max_retries: int = 3,
) -> Optional[pd.Series]:
    """
    Fetch a single ticker with multiple fallback strategies.

    Strategy 1: yf.download() (batch API)
    Strategy 2: yf.Ticker().history() (single-ticker API, different code path)
    Strategy 3: Retry Strategy 2 after a delay

    The NoneType error (yfinance issue #2676, Jan 2026) is an
    intermittent server-side problem. Retrying often resolves it.

    Returns monthly Close series (tz-naive) or None.
    """
    import yfinance as yf
    import time

    def _strip_tz(series: pd.Series) -> pd.Series:
        """Remove timezone from index to avoid tz-naive/aware join errors."""
        if hasattr(series.index, 'tz') and series.index.tz is not None:
            series.index = series.index.tz_localize(None)
        return series

    # Strategy 1: yf.download
    try:
        data = yf.download(
            ticker, start=start, end=end,
            progress=False, auto_adjust=True,
        )
        if not data.empty:
            close = data["Close"].squeeze()
            if hasattr(close, 'values') and close.ndim >= 1 and len(close) > 0:
                close = _strip_tz(close)
                monthly = close.resample("MS").mean().dropna()  # mean per Baker & Wurgler (2006, §2)
                monthly.name = name
                if len(monthly) > 0:
                    logger.info(f"    {name}: {len(monthly)} monthly obs (via download)")
                    return monthly
    except Exception as e:
        logger.debug(f"    {name}: download failed — {e}")

    # Strategy 2 & 3: yf.Ticker().history() with retries
    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"    {name}: trying Ticker.history() [attempt {attempt}]...")
            t = yf.Ticker(ticker)
            data = t.history(start=start, end=end, auto_adjust=True)

            if not data.empty and "Close" in data.columns:
                close = data["Close"].squeeze()
                close = _strip_tz(close)
                monthly = close.resample("MS").mean().dropna()  # mean per Baker & Wurgler (2006, §2)
                monthly.name = name
                if len(monthly) > 0:
                    logger.info(f"    {name}: {len(monthly)} monthly obs (via Ticker.history)")
                    return monthly

        except Exception as e:
            logger.debug(f"    {name}: Ticker.history attempt {attempt} failed — {e}")

        if attempt < max_retries:
            time.sleep(5)

    logger.warning(f"    {name}: all fetch strategies failed")
    return None


def fetch_market_benchmarks(
    start: str = START_DATE,
    end: str = END_DATE,
) -> Dict[str, pd.Series]:
    """
    Fetch equity and commodity benchmarks from Yahoo Finance.

    Uses multiple fallback strategies to handle intermittent
    yfinance failures (NoneType error, issue #2676).

    Parameters
    ----------
    start : str
        ISO format start date.
    end : str
        ISO format end date.

    Returns
    -------
    dict
        Mapping of benchmark names to monthly pd.Series.
    """
    benchmarks = {}

    try:
        import yfinance as yf
    except ImportError:
        logger.error("yfinance not installed. Run: pip install yfinance")
        return benchmarks

    for name, ticker in BENCHMARK_TICKERS.items():
        logger.info(f"  Fetching {name} ({ticker})...")
        series = _fetch_single_ticker(ticker, name, start, end)
        if series is not None:
            benchmarks[name] = series

    return benchmarks


def fetch_all_benchmarks(
    start: str = START_DATE,
    end: str = END_DATE,
) -> Dict[str, pd.Series]:
    """
    Load all benchmarks: PMI from CSV + market data from Yahoo Finance.

    Returns
    -------
    dict
        Combined mapping of all benchmark series (monthly frequency).
    """
    benchmarks = {}

    # 1. PMI series from local CSV
    logger.info("  Loading PMI benchmarks from CSV...")
    for name, filepath in PMI_FILES.items():
        series = load_pmi(filepath, name)
        if series is not None:
            benchmarks[name] = series

    # 2. Market data from Yahoo Finance
    logger.info("  Fetching market benchmarks from Yahoo Finance...")
    market = fetch_market_benchmarks(start=start, end=end)
    benchmarks.update(market)

    logger.info(f"  Total benchmarks loaded: {len(benchmarks)}")
    for name, series in benchmarks.items():
        logger.info(f"    {name}: {len(series)} obs")

    return benchmarks
