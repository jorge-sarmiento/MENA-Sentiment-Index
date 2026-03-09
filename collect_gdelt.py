"""
collect_gdelt.py
----------------
Standalone script to collect GDELT tone data for GCC countries.

Run this BEFORE the main pipeline to pre-populate the master CSVs.
The main pipeline detects existing data and only fetches the gap.

Incremental by design:
    - First run: full backfill from 2017 (~9 year-chunks per country)
    - Subsequent runs: only fetches new data since last collection
    - Safe to interrupt and restart at any time

Data is stored in data/gdelt/{country}_daily_tone.csv with raw
(unnormalised) tone values. Normalisation happens at pipeline runtime.

Usage:
    python collect_gdelt.py               # all countries
    python collect_gdelt.py --country UAE  # single country
    python collect_gdelt.py --test         # test with 1 chunk only
    python collect_gdelt.py --force        # ignore cache, re-collect all

After collection, run:
    python main.py
"""

import argparse
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-30s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M",
)
logger = logging.getLogger("collect_gdelt")

from src.config import GDELT_COUNTRY_QUERIES, START_DATE, END_DATE
from src.data.gdelt_collector import (
    backfill_gdelt,
    load_master_csv,
    _save_master_csv,
    _get_session,
    _build_date_chunks,
    _query_gdelt_timeline,
)
import pandas as pd
import time
from datetime import timedelta


def collect_single_country(
    country_name: str,
    country_query: str,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    sleep_seconds: float = 45.0,
    test_mode: bool = False,
    force: bool = False,
) -> pd.DataFrame:
    """Collect GDELT data for a single country with progress logging."""

    # Load existing master
    master = pd.DataFrame() if force else load_master_csv(country_name)

    # Determine fetch range
    if not master.empty and not force:
        last_date = master["date"].max()
        fetch_start = (last_date + timedelta(days=1)).strftime("%Y-%m-%d")
        if fetch_start >= end_date:
            logger.info(f"  {country_name}: up to date, nothing to fetch")
            return master
        logger.info(f"  {country_name}: incremental {fetch_start} → {end_date}")
    else:
        fetch_start = start_date
        logger.info(f"  {country_name}: full backfill {fetch_start} → {end_date}")

    chunks = _build_date_chunks(fetch_start, end_date)
    if test_mode:
        chunks = chunks[-1:]
        logger.info(f"  TEST MODE: using only last chunk")

    logger.info(f"  {len(chunks)} chunk(s) to query")
    logger.info(f"  Query: {country_query}")

    session = _get_session()
    new_frames = []
    success_count = 0
    fail_count = 0

    for i, (chunk_start, chunk_end) in enumerate(chunks):
        chunk_label = f"{chunk_start[:4]}-{chunk_end[:4]}"
        progress = f"[{i+1}/{len(chunks)}]"

        result = _query_gdelt_timeline(
            session=session,
            query=country_query,
            start_datetime=chunk_start,
            end_datetime=chunk_end,
        )

        if result is not None and not result.empty:
            new_frames.append(result)
            success_count += 1
            logger.info(f"    {progress} {chunk_label}: {len(result)} days ✓")
        else:
            fail_count += 1
            logger.warning(f"    {progress} {chunk_label}: no data ✗")

        if (i + 1) % 4 == 0:
            logger.info(
                f"    Progress: {success_count} success, {fail_count} failed"
            )

        if i < len(chunks) - 1:
            time.sleep(sleep_seconds)

    # Merge new data into master
    if new_frames:
        new_df = pd.concat(new_frames, ignore_index=True)
        new_daily = new_df.groupby("date").agg(
            gdelt_tone_raw=("tone", "mean"),
        ).reset_index()
        new_daily["country"] = country_name

        if not master.empty:
            combined = pd.concat([master, new_daily], ignore_index=True)
            combined = combined.sort_values("date").drop_duplicates(
                subset=["date"], keep="last"
            ).reset_index(drop=True)
        else:
            combined = new_daily

        _save_master_csv(country_name, combined)
        logger.info(
            f"  {country_name} DONE: {len(combined)} total days "
            f"(+{len(new_daily)} new)"
        )
        return combined
    else:
        if not master.empty:
            logger.info(f"  {country_name}: no new data, keeping {len(master)} existing")
            return master
        logger.error(f"  {country_name}: no data collected")
        return pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(
        description="Collect GDELT tone data for GCC countries (incremental)"
    )
    parser.add_argument(
        "--country",
        type=str,
        choices=list(GDELT_COUNTRY_QUERIES.keys()),
        help="Collect a single country (default: all)",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Test mode: query only the most recent 1-year chunk",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force full re-collection, ignoring existing data",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=45.0,
        help="Seconds between API requests (default: 45)",
    )
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("GDELT Data Collection for MENA Sentiment Index")
    logger.info("=" * 60)
    logger.info(f"  Period: {START_DATE} → {END_DATE}")
    logger.info(f"  Mode: {'TEST' if args.test else 'FORCE' if args.force else 'INCREMENTAL'}")

    if args.country:
        countries = {args.country: GDELT_COUNTRY_QUERIES[args.country]}
    else:
        countries = GDELT_COUNTRY_QUERIES

    total_records = 0
    for name, query in countries.items():
        logger.info("")
        logger.info(f"{'='*40}")
        logger.info(f"  Country: {name}")
        logger.info(f"{'='*40}")

        result = collect_single_country(
            country_name=name,
            country_query=query,
            sleep_seconds=args.delay,
            test_mode=args.test,
            force=args.force,
        )
        total_records += len(result)

        if not args.test:
            time.sleep(60)

    logger.info("")
    logger.info("=" * 60)
    logger.info(f"  Collection complete: {total_records:,} total records")
    logger.info(f"  Data in: data/gdelt/")
    logger.info(f"  Now run: python main.py")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
