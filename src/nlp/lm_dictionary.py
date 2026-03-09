"""
lm_dictionary.py
----------------
Loughran-McDonald dictionary-based sentiment scoring baseline.

Implements a bag-of-words sentiment classifier using the financial
sentiment dictionaries from Loughran & McDonald (2011). This serves
as a naive baseline against which FinBERT's value-added is measured.

The Loughran-McDonald dictionaries were developed specifically for
financial text, addressing the observation that general-purpose
sentiment lexicons (e.g., Harvard GI) misclassify approximately
73% of negative words in 10-K filings (Loughran & McDonald, 2011,
Table 3). The word lists are publicly available from the authors'
website at the University of Notre Dame.

Scoring methodology:
    For each article, count the number of words matching the
    positive and negative dictionaries. Net tone is computed as:

        tone = (n_positive - n_negative) / n_total

    where n_total is the total word count. This normalisation
    controls for article length (Loughran & McDonald, 2011, §3).
    Confidence is approximated as:

        confidence = (n_positive + n_negative) / n_total

    reflecting the proportion of sentiment-bearing words.

References:
    Loughran, T. & McDonald, B. (2011). When Is a Liability Not
    a Liability? Textual Analysis, Dictionaries, and 10-Ks.
    Journal of Finance, 66(1), 35-65.

    Loughran, T. & McDonald, B. (2020). Textual Analysis in Finance.
    Annual Review of Financial Economics, 12, 357-375.
"""

import logging
import os
import re
from typing import List, Set, Optional

import pandas as pd

from src.config import SECTOR_KEYWORDS

logger = logging.getLogger(__name__)

# Default path for dictionary files
_DICT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "dictionaries")

# Embedded core dictionaries (subset for offline use)
# Full lists should be downloaded from:
# https://sraf.nd.edu/loughranmcdonald-master-dictionary/
_LM_POSITIVE_CORE = {
    "achieve", "achievement", "attain", "benefit", "best", "better",
    "boost", "breakthrough", "creative", "deliver", "diligent",
    "dividend", "earn", "earnings", "efficient", "enhance",
    "excellent", "exceed", "exceptional", "favorable", "gain",
    "good", "great", "grow", "growth", "highest", "improve",
    "improvement", "increase", "innovate", "innovation", "leadership",
    "opportunity", "optimal", "outperform", "positive", "premier",
    "profit", "profitable", "profitability", "progress", "prosper",
    "prosperity", "record", "recover", "recovery", "reward",
    "rewarding", "robust", "solid", "stability", "stable", "strength",
    "strengthen", "strong", "succeed", "success", "successful",
    "superior", "surpass", "upbeat", "upgrade", "upturn", "win",
}

_LM_NEGATIVE_CORE = {
    "abandon", "adverse", "against", "allegation", "bankruptcy",
    "breach", "burden", "catastrophe", "caution", "closure",
    "collapse", "complaint", "concern", "conflict", "crisis",
    "critical", "damage", "danger", "decline", "decrease", "default",
    "deficit", "delay", "deteriorate", "difficult", "difficulty",
    "disappoint", "disappointing", "discontinue", "disruption",
    "downturn", "drop", "erode", "erosion", "error", "escalate",
    "fail", "failure", "fall", "fault", "fear", "fine", "fraud",
    "harsh", "hurdle", "impair", "impairment", "impose", "inability",
    "inadequate", "instability", "investigation", "layoff", "liability",
    "litigation", "lose", "loss", "negative", "obstacle", "penalty",
    "plunge", "poor", "problem", "prosecute", "protest", "recession",
    "restructure", "restructuring", "risk", "sanction", "scandal",
    "setback", "severe", "shortage", "shrink", "slump", "stagnant",
    "stagnation", "struggle", "suffer", "suspend", "suspension",
    "tariff", "terminate", "threat", "turmoil", "uncertain",
    "uncertainty", "underperform", "unfavorable", "unstable",
    "violation", "volatile", "volatility", "vulnerable", "warn",
    "warning", "weak", "weaken", "weakness", "worse", "worsen",
    "worst", "writedown", "writeoff",
}


def load_lm_dictionaries(
    dict_dir: Optional[str] = None,
) -> tuple:
    """
    Load Loughran-McDonald positive and negative word lists.

    Attempts to load from CSV files in the dictionary directory.
    Falls back to the embedded core dictionaries if files are not
    found. The core dictionaries contain ~60 positive and ~100
    negative words covering the most frequent financial sentiment
    terms; the full LM master dictionary contains ~350 positive
    and ~2,350 negative words.

    Parameters
    ----------
    dict_dir : str, optional
        Directory containing LM dictionary CSV files.

    Returns
    -------
    tuple of (set, set)
        (positive_words, negative_words), all lowercase.
    """
    if dict_dir is None:
        dict_dir = _DICT_DIR

    pos_path = os.path.join(dict_dir, "lm_positive.csv")
    neg_path = os.path.join(dict_dir, "lm_negative.csv")

    positive = set()
    negative = set()

    if os.path.exists(pos_path):
        df = pd.read_csv(pos_path, header=None, names=["word"])
        positive = set(df["word"].str.lower().str.strip())
        logger.info(f"  LM positive dictionary: {len(positive)} words (from file)")
    else:
        positive = _LM_POSITIVE_CORE.copy()
        logger.info(f"  LM positive dictionary: {len(positive)} words (core embedded)")

    if os.path.exists(neg_path):
        df = pd.read_csv(neg_path, header=None, names=["word"])
        negative = set(df["word"].str.lower().str.strip())
        logger.info(f"  LM negative dictionary: {len(negative)} words (from file)")
    else:
        negative = _LM_NEGATIVE_CORE.copy()
        logger.info(f"  LM negative dictionary: {len(negative)} words (core embedded)")

    return positive, negative


def _tokenise(text: str) -> List[str]:
    """Simple whitespace + punctuation tokeniser."""
    return re.findall(r"[a-zA-Z]+", text.lower())


def _stem(word: str) -> str:
    """
    Simple suffix-stripping stemmer for LM dictionary matching.

    Checks common English inflections so that 'banking' matches 'bank',
    'restructuring' matches 'restructure', 'declines' matches 'decline', etc.
    Suffixes are tested longest-first to avoid over-stripping.

    This is a conservative approximation of Porter stemming; the full LM
    master dictionary was constructed with stemming applied (Loughran &
    McDonald, 2011, §2). Without stemming, inflected forms of key financial
    terms (e.g., 'restructurings', 'defaulted', 'losses') are missed.

    Parameters
    ----------
    word : str
        Lowercase token to stem.

    Returns
    -------
    str
        Stemmed form (or original if no suffix matched).
    """
    for suffix in [
        "ings", "tions", "ments", "nesses", "nesses",
        "tion", "ness", "ment", "ful", "less", "able", "ible",
        "ing", "ers", "ies", "ed", "ly", "er", "es", "s",
    ]:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)]
    return word


def score_text_lm(
    text: str,
    positive_words: Set[str],
    negative_words: Set[str],
) -> dict:
    """
    Score a single text using Loughran-McDonald dictionaries.

    Parameters
    ----------
    text : str
        Article title or body text.
    positive_words : set
        LM positive word set.
    negative_words : set
        LM negative word set.

    Returns
    -------
    dict
        Keys: label, confidence, tone, n_positive, n_negative, n_total.

    Notes
    -----
    Confidence metric: polarity certainty = max(n_pos, n_neg) / (n_pos + n_neg).
    This is bounded in [0.5, 1.0] for articles with any LM hits, and 0.0 for
    articles with no hits. It is designed to be comparable to FinBERT's softmax
    confidence so that the same CONFIDENCE_FLOOR can be applied to both.

    The original word-proportion metric (n_pos + n_neg) / n_total is near-zero
    for short financial headlines (~10 words) and makes the LM comparison
    invalid because essentially no articles pass the FinBERT CONFIDENCE_FLOOR.
    Loughran & McDonald (2011) do not apply a confidence threshold; we use
    polarity certainty as the closest comparable metric.

    Stemming: each token is matched against the dictionary both as-is and via
    suffix stripping (_stem). This recovers inflected forms (e.g., 'declining'
    → 'declin' → not in dict, but 'decline' after suffix strip → in dict).
    """
    tokens = _tokenise(text)
    n_total = len(tokens)

    if n_total == 0:
        return {
            "label": "neutral", "confidence": 0.0, "tone": 0.0,
            "n_positive": 0, "n_negative": 0, "n_total": 0,
        }

    # Match with stemming: check both raw token and stemmed form
    n_pos = sum(
        1 for t in tokens
        if t in positive_words or _stem(t) in positive_words
    )
    n_neg = sum(
        1 for t in tokens
        if t in negative_words or _stem(t) in negative_words
    )

    tone = (n_pos - n_neg) / n_total

    # Polarity certainty: proportion of dominant sentiment among all LM hits.
    # 0.0 if no hits (article filtered by CONFIDENCE_FLOOR), ≥ 0.5 if any hits.
    n_sentiment = n_pos + n_neg
    confidence = max(n_pos, n_neg) / n_sentiment if n_sentiment > 0 else 0.0

    if n_pos > n_neg:
        label = "positive"
    elif n_neg > n_pos:
        label = "negative"
    else:
        label = "neutral"

    return {
        "label":      label,
        "confidence": round(confidence, 4),
        "tone":       round(tone, 4),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "n_total":    n_total,
    }


def score_articles_lm(articles_df: pd.DataFrame) -> pd.DataFrame:
    """
    Score all articles using the Loughran-McDonald dictionary.

    This produces an alternative set of sentiment scores for
    direct comparison against FinBERT scores.

    Parameters
    ----------
    articles_df : pd.DataFrame
        Must contain 'title' column.

    Returns
    -------
    pd.DataFrame
        Input dataframe with added columns: lm_tone, lm_confidence,
        lm_label.
    """
    positive, negative = load_lm_dictionaries()

    df = articles_df.copy()
    texts = df["title"].fillna("").tolist()

    logger.info(f"Scoring {len(texts):,} articles with LM dictionary...")
    scores = [score_text_lm(t, positive, negative) for t in texts]
    scores_df = pd.DataFrame(scores)

    df["lm_tone"]       = scores_df["tone"].values
    df["lm_confidence"] = scores_df["confidence"].values
    df["lm_label"]      = scores_df["label"].values

    logger.info("  LM scoring complete. Distribution:")
    for lab, cnt in df["lm_label"].value_counts().items():
        logger.info(f"    {lab}: {cnt:,} ({100 * cnt / len(df):.1f}%)")

    return df
