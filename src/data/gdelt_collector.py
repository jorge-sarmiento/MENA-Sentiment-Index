"""
gdelt_collector.py
------------------
Historical article tone backfill from the GDELT 2.0 DOC API.

GDELT (Global Database of Events, Language, and Tone) monitors
broadcast, print, and web news worldwide at 15-minute resolution,
tagging each article with tone scores, geographic references, and
thematic categories (Leetaru & Schrodt, 2013).

This module queries the GDELT DOC API in 'timelinetone' mode,
filtered by GCC country names and economy-related keywords.
Results are stored in per-country master CSV files that accumulate
incrementally across pipeline runs.

Architecture:
    Master CSV files live in data/gdelt/{country}_daily_tone.csv
    with columns: date, gdelt_tone_raw, country. Raw tone values
    are never normalised in the CSV — normalisation is applied at
    pipeline runtime so both min-max and z-score can be compared.

    On each run the collector:
    1. Reads the master CSV for each country
    2. Identifies the last available date
    3. Queries GDELT only for the gap (last_date+1 to END_DATE)
    4. Appends new observations and saves

    First run: full backfill from START_DATE (~9 chunks per country).
    Subsequent runs: only the incremental gap (~1 chunk per country).

API constraints (validated against official documentation,
blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/):
    - Historical coverage starts January 2017
    - CSV format: Date, Series, Value (header row)
    - Timeline modes chunk into 12-month windows to avoid timeouts
    - Rate limiting: 45-second delays between requests
    - Retries with exponential backoff for transient failures

References:
    Leetaru, K. & Schrodt, P.A. (2013). GDELT: Global Data on
    Events, Location and Tone, 1979-2012. ISA Annual Convention.
"""

import logging
import time
import io
import os
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, List, Tuple
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config import (
    GDELT_TIMELINE_API,
    GDELT_DATA_DIR,
    GDELT_COUNTRY_QUERIES,
    START_DATE,
    END_DATE,
)

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------
# Session with retry
# -----------------------------------------------------------------------

def _get_session() -> requests.Session:
    """
    Build a requests session with automatic retry on transient
    failures (timeouts, 5xx errors, connection resets).

    Backoff schedule: 30s → 60s → 120s between retries.
    """
    session = requests.Session()
    retries = Retry(
        total=3,
        backoff_factor=30,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


# -----------------------------------------------------------------------
# Master CSV management
# -----------------------------------------------------------------------

def _master_csv_path(country_name: str) -> str:
    """Path to per-country master CSV: data/gdelt/{country}_daily_tone.csv"""
    os.makedirs(GDELT_DATA_DIR, exist_ok=True)
    return os.path.join(GDELT_DATA_DIR, f"{country_name.lower()}_daily_tone.csv")


def load_master_csv(country_name: str) -> pd.DataFrame:
    """
    Load master CSV for a country. Returns empty DataFrame if
    the file does not exist yet (first run).

    Returns
    -------
    pd.DataFrame
        Columns: date, gdelt_tone_raw, country.
    """
    path = _master_csv_path(country_name)
    if os.path.exists(path):
        try:
            df = pd.read_csv(path, parse_dates=["date"])
            if not df.empty:
                logger.info(
                    f"    Master CSV: {len(df):,} records "
                    f"({df['date'].min():%Y-%m-%d} to "
                    f"{df['date'].max():%Y-%m-%d})"
                )
                return df
        except Exception as e:
            logger.warning(f"    Error reading master CSV: {e}")
    return pd.DataFrame()


def _save_master_csv(country_name: str, df: pd.DataFrame) -> None:
    """Save (overwrite) master CSV for a country."""
    if df.empty:
        return
    path = _master_csv_path(country_name)
    df.to_csv(path, index=False)
    logger.info(
        f"    Saved {len(df):,} records → {path}"
    )


# -----------------------------------------------------------------------
# Date chunking
# -----------------------------------------------------------------------

def _build_date_chunks(
    start_date: str,
    end_date: str,
    chunk_months: int = 12,
) -> List[Tuple[str, str]]:
    """
    Split a date range into chunks the GDELT API can handle.

    Returns list of (start_yyyymmddhhmmss, end_yyyymmddhhmmss) tuples.
    """
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    chunks = []

    current = start
    while current < end:
        chunk_end = min(
            current + timedelta(days=chunk_months * 30),
            end,
        )
        chunks.append((
            current.strftime("%Y%m%d") + "000000",
            chunk_end.strftime("%Y%m%d") + "235959",
        ))
        current = chunk_end + timedelta(days=1)

    return chunks


# -----------------------------------------------------------------------
# GDELT API query
# -----------------------------------------------------------------------

def _query_gdelt_timeline(
    session: requests.Session,
    query: str,
    start_datetime: str,
    end_datetime: str,
) -> Optional[pd.DataFrame]:
    """
    Query GDELT DOC API v2 in timelinetone mode.

    Parameters
    ----------
    session : requests.Session
        Session with retry logic.
    query : str
        Keyword query (e.g., 'UAE Dubai economy').
    start_datetime : str
        GDELT format: YYYYMMDDHHMMSS.
    end_datetime : str
        GDELT format: YYYYMMDDHHMMSS.

    Returns
    -------
    pd.DataFrame or None
        Columns: date, tone. Returns None on failure.

    Notes
    -----
    GDELT timelinetone CSV format (validated Feb 2026):
        Date,Series,Value
        2024-01-01,Average Tone,0.2942
        ...
    Days with zero articles return Value=0, which we drop.
    """
    params = {
        "query":         query,
        "mode":          "timelinetone",
        "startdatetime": start_datetime,
        "enddatetime":   end_datetime,
        "format":        "csv",
    }

    try:
        response = session.get(
            GDELT_TIMELINE_API,
            params=params,
            timeout=120,
        )
        response.raise_for_status()

        text = response.text.strip()
        if not text or "specified phrase is too short" in text.lower():
            return None

        # Parse CSV with header: Date, Series, Value
        try:
            df = pd.read_csv(io.StringIO(text))
        except Exception:
            return None

        if df.empty or "Value" not in df.columns:
            return None

        df = df.rename(columns={"Date": "date", "Value": "tone"})
        df["date"] = pd.to_datetime(df["date"])

        # Drop zero-tone rows (GDELT returns 0 for days with no articles)
        df = df[df["tone"] != 0.0].copy()

        if df.empty:
            return None

        # Drop extreme outlier tone values.
        # Leetaru & Schrodt (2013) report typical economy-query tone in [-5, +5].
        # Values beyond ±10 indicate GDELT parsing artefacts or off-topic articles
        # and distort z-score normalisation disproportionately.
        n_before = len(df)
        df = df[df["tone"].abs() <= 10.0].copy()
        n_dropped = n_before - len(df)
        if n_dropped > 0:
            logger.debug(f"    Dropped {n_dropped} outlier tone rows (|tone| > 10)")

        if df.empty:
            return None

        # Aggregate to daily (should already be daily)
        daily = df.groupby("date").agg(
            tone=("tone", "mean"),
        ).reset_index()

        return daily

    except requests.RequestException as e:
        logger.error(f"    GDELT API error: {e}")
        return None


# -----------------------------------------------------------------------
# Incremental backfill
# -----------------------------------------------------------------------

def backfill_gdelt(
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    sleep_seconds: float = 45.0,
) -> pd.DataFrame:
    """
    Backfill historical tone data from GDELT for all GCC countries.

    Implements incremental collection: for each country, reads the
    master CSV to determine the last available date, then queries
    only the gap between last_date+1 and end_date. New data is
    appended to the master CSV.

    First run: full backfill from start_date (~9 year-chunks per country).
    Subsequent runs: only the incremental delta (~1 chunk per country).

    Parameters
    ----------
    start_date : str
        ISO format start date (YYYY-MM-DD).
    end_date : str
        ISO format end date (YYYY-MM-DD).
    sleep_seconds : float
        Delay between API calls to avoid rate limiting.

    Returns
    -------
    pd.DataFrame
        Columns: date, country, gdelt_tone_raw.
        Daily frequency, one row per country per day.
        Raw tone values (not normalised).
    """
    session = _get_session()
    all_frames = []

    for country_name, country_query in GDELT_COUNTRY_QUERIES.items():
        logger.info(f"  {country_name}...")

        # 1. Load existing master CSV
        master = load_master_csv(country_name)

        # 2. Determine what we need to fetch
        if not master.empty:
            last_date = master["date"].max()
            fetch_start = (last_date + timedelta(days=1)).strftime("%Y-%m-%d")

            if fetch_start >= end_date:
                logger.info(f"    Up to date, no new data needed")
                all_frames.append(master)
                continue
            else:
                logger.info(
                    f"    Incremental: fetching {fetch_start} → {end_date}"
                )
        else:
            fetch_start = start_date
            logger.info(
                f"    First run: full backfill {fetch_start} → {end_date}"
            )

        # 3. Build chunks for the gap
        chunks = _build_date_chunks(fetch_start, end_date)
        logger.info(f"    {len(chunks)} chunk(s) to query")

        # 4. Query each chunk
        new_frames = []
        for i, (chunk_start, chunk_end) in enumerate(chunks):
            chunk_label = f"{chunk_start[:4]}-{chunk_end[:4]}"

            result = _query_gdelt_timeline(
                session=session,
                query=country_query,
                start_datetime=chunk_start,
                end_datetime=chunk_end,
            )

            if result is not None and not result.empty:
                new_frames.append(result)
                logger.info(
                    f"    [{i+1}/{len(chunks)}] {chunk_label}: "
                    f"{len(result):,} days"
                )
            else:
                logger.warning(
                    f"    [{i+1}/{len(chunks)}] {chunk_label}: no data"
                )

            # Rate limit between chunks
            if sleep_seconds > 0 and i < len(chunks) - 1:
                time.sleep(sleep_seconds)

        # 5. Merge new data into master
        if new_frames:
            new_df = pd.concat(new_frames, ignore_index=True)
            new_daily = new_df.groupby("date").agg(
                gdelt_tone_raw=("tone", "mean"),
            ).reset_index()
            new_daily["country"] = country_name

            if not master.empty:
                # Append and deduplicate (prefer new data for overlapping dates)
                combined = pd.concat([master, new_daily], ignore_index=True)
                combined = combined.sort_values("date").drop_duplicates(
                    subset=["date"], keep="last"
                ).reset_index(drop=True)
            else:
                combined = new_daily

            _save_master_csv(country_name, combined)
            all_frames.append(combined)

            logger.info(
                f"    {country_name} total: {len(combined):,} days "
                f"(+{len(new_daily)} new)"
            )
        else:
            if not master.empty:
                all_frames.append(master)
                logger.info(
                    f"    {country_name}: no new data, "
                    f"using {len(master):,} existing records"
                )
            else:
                logger.warning(
                    f"    {country_name}: no data at all"
                )

        # Delay between countries (skip after the last country)
        country_keys = list(GDELT_COUNTRY_QUERIES.keys())
        if sleep_seconds > 0 and country_name != country_keys[-1]:
            time.sleep(sleep_seconds)

    if not all_frames:
        logger.error("No GDELT data collected for any country")
        return pd.DataFrame()

    combined = pd.concat(all_frames, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"])
    combined = combined.sort_values(["date", "country"]).reset_index(drop=True)

    # Ensure standard columns
    if "gdelt_tone_raw" not in combined.columns and "gdelt_tone" in combined.columns:
        combined = combined.rename(columns={"gdelt_tone": "gdelt_tone_raw"})

    logger.info(f"  GDELT complete: {len(combined):,} total records")
    logger.info(
        f"  Date range: {combined['date'].min():%Y-%m-%d} to "
        f"{combined['date'].max():%Y-%m-%d}"
    )

    return combined
