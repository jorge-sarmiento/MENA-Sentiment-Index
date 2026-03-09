"""
rss_collector.py
----------------
Real-time article ingestion from GCC financial media RSS feeds.

This module polls English-language RSS feeds from MENAFN (Middle East
North Africa Financial Network), Reuters, and Google News topic feeds.
MENAFN provides GCC-specific coverage segmented by country (UAE, KSA,
Qatar, Kuwait, Bahrain, Oman) and sector (Business, Oil & Energy,
Real Estate, Economics).

Note on feed availability:
    Most GCC-native outlet RSS feeds (Gulf News, Arabian Business,
    Zawya, Khaleej Times, The National, Arab News, Al Arabiya) were
    confirmed dead as of February 2026 — these outlets have migrated
    to proprietary APIs or discontinued RSS entirely. MENAFN remains
    the most reliable aggregator of English-language MENA financial
    news via standard RSS.

Design notes:
    - Feeds are polled sequentially with configurable delays to
      avoid overwhelming source servers.
    - feedparser handles RSS 2.0, Atom, and RDF transparently.
    - Articles older than 30 days are discarded to focus on
      current coverage.
    - Duplicate detection uses title similarity hashing.

References:
    Tetlock, P.C. (2007). Giving Content to Investor Sentiment:
    The Role of Media in the Stock Market. Journal of Finance,
    62(3), 1139-1168.
"""

import logging
import time
import hashlib
from datetime import datetime, timedelta
from typing import List, Optional

import pandas as pd

from src.config import RSS_FEEDS

logger = logging.getLogger(__name__)


def _get_feedparser():
    """Lazy import of feedparser to avoid hard failure."""
    try:
        import feedparser
        return feedparser
    except ImportError:
        raise ImportError(
            "feedparser not installed. Run: pip install feedparser"
        )


def _parse_date(entry: dict) -> Optional[datetime]:
    """Extract publication date from a feedparser entry."""
    for field in ["published_parsed", "updated_parsed", "created_parsed"]:
        parsed = entry.get(field)
        if parsed:
            try:
                return datetime(*parsed[:6])
            except (TypeError, ValueError):
                continue
    return None


def _title_hash(title: str) -> str:
    """Simple hash for duplicate detection."""
    normalised = title.strip().lower()
    return hashlib.md5(normalised.encode("utf-8")).hexdigest()


def _sanitize_and_parse(url: str, feedparser) -> object:
    """
    Fetch feed with fallback for malformed XML.

    Some MENAFN feeds return content with invalid tokens (BOM,
    HTML fragments, or encoding issues) that cause feedparser's
    default parser to fail. This function:
      1. Tries feedparser.parse(url) directly
      2. If that fails, fetches raw bytes with requests, strips
         common offenders (BOM, null bytes), and retries parsing.

    Parameters
    ----------
    url : str
        Feed URL.
    feedparser : module
        The feedparser module.

    Returns
    -------
    feedparser.FeedParserDict
    """
    # Attempt 1: direct parse
    result = feedparser.parse(url)
    if not result.bozo or result.entries:
        return result

    # Attempt 2: fetch raw and sanitize
    try:
        import requests
        resp = requests.get(url, timeout=15, headers={
            "User-Agent": "Mozilla/5.0 (MENA-Sentiment-Index/1.0)"
        })
        resp.raise_for_status()

        raw = resp.content
        # Strip UTF-8 BOM
        if raw.startswith(b'\xef\xbb\xbf'):
            raw = raw[3:]
        # Strip null bytes
        raw = raw.replace(b'\x00', b'')
        # Strip control characters (except tab, newline, carriage return)
        raw = bytes(b for b in raw if b >= 0x20 or b in (0x09, 0x0A, 0x0D))
        # Try to decode and re-parse
        text = raw.decode("utf-8", errors="ignore")
        result2 = feedparser.parse(text)
        if result2.entries:
            return result2
    except Exception:
        pass

    # Return original (failed) result
    return result


def collect_rss(
    sleep_seconds: float = 2.0,
    max_age_days: int = 30,
) -> pd.DataFrame:
    """
    Collect current articles from all configured RSS feeds.

    Parameters
    ----------
    sleep_seconds : float
        Delay between feed requests.
    max_age_days : int
        Discard articles older than this many days.

    Returns
    -------
    pd.DataFrame
        Columns: title, date, source, country, language, tier, weight.
        One row per unique article.
    """
    cutoff = datetime.now() - timedelta(days=max_age_days)
    seen_hashes = set()
    articles = []
    feedparser = _get_feedparser()

    for feed_source in RSS_FEEDS:
        logger.info(f"  Polling {feed_source.name}...")
        try:
            parsed = _sanitize_and_parse(feed_source.url, feedparser)

            if parsed.bozo and not parsed.entries:
                logger.warning(f"    {feed_source.name}: feed error — {parsed.bozo_exception}")
                continue

            count = 0
            for entry in parsed.entries:
                title = entry.get("title", "").strip()
                if not title:
                    continue

                # duplicate check
                h = _title_hash(title)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)

                # date filter
                pub_date = _parse_date(entry)
                if pub_date and pub_date < cutoff:
                    continue
                if pub_date is None:
                    logger.debug(f"    No pub date for '{title[:60]}' — defaulting to today")
                    pub_date = datetime.now()

                articles.append({
                    "title":    title,
                    "date":     pd.to_datetime(pub_date.date()),
                    "source":   feed_source.name,
                    "country":  feed_source.country,
                    "language": feed_source.lang,
                    "tier":     feed_source.tier,
                    "weight":   feed_source.weight,
                })
                count += 1

            logger.info(f"    {feed_source.name}: {count} articles")

        except Exception as e:
            logger.error(f"    {feed_source.name}: collection failed — {e}")

        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    if not articles:
        logger.warning("No articles collected from any RSS feed")
        return pd.DataFrame()

    df = pd.DataFrame(articles)
    df = df.sort_values("date", ascending=False).reset_index(drop=True)

    logger.info(f"  RSS collection complete: {len(df):,} unique articles")
    return df
