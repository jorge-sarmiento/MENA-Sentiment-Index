"""
sentiment_engine.py
-------------------
NLP sentiment scoring pipeline using FinBERT.

Implements the core NLP layer using FinBERT (Araci, 2019), a
BERT-base model fine-tuned on the Financial PhraseBank (Malo
et al., 2014) for sentence-level financial sentiment classification.

FinBERT was selected over general-purpose sentiment models because
financial text carries domain-specific polarity — terms like
"restructuring", "tightening", or "downgrade" have different
connotations in financial versus general contexts (Loughran &
McDonald, 2011). Huang, Wang & Yang (2023) confirm FinBERT's
superiority over dictionary-based methods for financial headline
classification.

Language coverage:
    This pipeline processes English-language articles exclusively.
    English covers the majority of institutional-grade GCC financial
    media (Gulf News, Arabian Business, Zawya, The National, Arab
    News, Reuters MENA). Arabic-language financial NLP remains an
    open research challenge due to the absence of domain-specific
    fine-tuned models — see Limitations in README for discussion.

Hardware:
    FinBERT requires ~500MB. First run downloads from HuggingFace.

References:
    Araci, D. (2019). FinBERT: Financial Sentiment Analysis with
    Pre-trained Language Models. arXiv:1908.10063.

    Huang, A.H., Wang, H., & Yang, Y. (2023). FinBERT: A Large
    Language Model for Extracting Information from Financial Text.
    Contemporary Accounting Research, 40(2), 806-841.

    Loughran, T. & McDonald, B. (2011). When Is a Liability Not
    a Liability? Textual Analysis, Dictionaries, and 10-Ks.
    Journal of Finance, 66(1), 35-65.

    Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P.
    (2014). Good Debt or Bad Debt: Detecting Semantic Orientations
    in Economic Texts. Journal of the Association for Information
    Science and Technology, 65(4), 782-796.
"""

import logging
import numpy as np
import pandas as pd
from typing import List

from src.config import (
    FINBERT_MODEL_ID, MAX_SEQ_LENGTH, BATCH_SIZE, SECTOR_KEYWORDS,
)

logger = logging.getLogger(__name__)

_finbert_pipeline = None


def _load_finbert():
    """
    Lazy-load FinBERT pipeline from HuggingFace.

    Uses singleton pattern to avoid reloading the model on
    repeated calls within the same session.
    """
    global _finbert_pipeline
    if _finbert_pipeline is not None:
        return _finbert_pipeline

    from transformers import pipeline

    logger.info(f"Loading FinBERT from {FINBERT_MODEL_ID}...")
    _finbert_pipeline = pipeline(
        "sentiment-analysis",
        model=FINBERT_MODEL_ID,
        tokenizer=FINBERT_MODEL_ID,
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
    )
    logger.info("FinBERT loaded successfully")
    return _finbert_pipeline


def score_batch(texts: List[str]) -> List[dict]:
    """
    Score a batch of English texts with FinBERT.

    Each text receives a continuous tone score in [-1, +1]:
        - Positive articles: tone = +confidence
        - Negative articles: tone = -confidence
        - Neutral articles:  tone = 0.0

    The asymmetric treatment of neutral (always zero regardless
    of confidence) follows the convention of Garcia (2013, §2),
    where neutral classifications contribute no directional
    information to the aggregate index.

    Parameters
    ----------
    texts : list of str
        Article titles or text to score.

    Returns
    -------
    list of dict
        Each dict contains: label, confidence, tone.
    """
    pipe = _load_finbert()
    results = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        # replace empty strings to avoid tokenizer errors
        batch = [t if t.strip() else "neutral statement" for t in batch]

        outputs = pipe(batch)
        for out in outputs:
            label = out["label"].lower()
            conf = out["score"]
            tone = (
                conf if label == "positive"
                else (-conf if label == "negative" else 0.0)
            )
            results.append({
                "label":      label,
                "confidence": round(conf, 4),
                "tone":       round(tone, 4),
            })

    return results


def classify_sector(text: str) -> str:
    """
    Assign a GCC economic sector via keyword matching.

    Articles are classified into the sector with the highest
    keyword hit count. Articles matching no sector keywords are
    labelled 'unclassified' and contribute to the aggregate index
    via the unclassified sector weight.

    This is a first-approximation classifier. For validation of
    precision and recall, see the manual labelling exercise in
    data/sector_labels_manual.csv (when available).

    Parameters
    ----------
    text : str
        Article title or body text.

    Returns
    -------
    str
        Sector label (one of the keys in SECTOR_KEYWORDS, or
        'unclassified').
    """
    text_lower = text.lower()
    hits = {}
    for sector, keywords in SECTOR_KEYWORDS.items():
        count = sum(1 for kw in keywords if kw in text_lower)
        if count > 0:
            hits[sector] = count

    return max(hits, key=hits.get) if hits else "unclassified"


def score_articles(articles_df: pd.DataFrame) -> pd.DataFrame:
    """
    Score all articles with FinBERT and classify by sector.

    Expects columns: title (str), language (str).
    Adds columns: tone, confidence, label, sector, source_lang.

    Non-English articles are assigned neutral scores (tone=0.0,
    confidence=0.33) as a conservative default. This ensures
    they do not distort the index while still being counted in
    article volume statistics.

    Parameters
    ----------
    articles_df : pd.DataFrame
        Raw article data with at minimum 'title' and 'language'
        columns.

    Returns
    -------
    pd.DataFrame
        Input dataframe augmented with sentiment scores and
        sector classification.
    """
    df = articles_df.copy()
    n = len(df)
    logger.info(f"Scoring {n:,} articles...")

    # identify English articles
    en_mask = df["language"].str.lower().isin(["english", "en"])

    # score English articles with FinBERT
    en_texts = df.loc[en_mask, "title"].fillna("").tolist()
    if en_texts:
        logger.info(f"  {len(en_texts):,} English articles → FinBERT")
        en_scores = pd.DataFrame(score_batch(en_texts))
        df.loc[en_mask, "tone"]       = en_scores["tone"].values
        df.loc[en_mask, "confidence"] = en_scores["confidence"].values
        df.loc[en_mask, "label"]      = en_scores["label"].values

    # non-English articles → neutral default
    non_en = ~en_mask
    if non_en.any():
        logger.info(f"  {non_en.sum():,} non-English articles → neutral default")
        df.loc[non_en, "tone"]       = 0.0
        df.loc[non_en, "confidence"] = 0.33
        df.loc[non_en, "label"]      = "neutral"

    # standardise language column
    lang_map = {"english": "en", "arabic": "ar"}
    df["source_lang"] = df["language"].str.lower().map(
        lambda x: lang_map.get(x, x)
    )

    # sector classification
    df["sector"] = df["title"].fillna("").apply(classify_sector)

    # log distribution
    logger.info("  Scoring complete. Distribution:")
    for lab, cnt in df["label"].value_counts().items():
        logger.info(f"    {lab}: {cnt:,} ({100 * cnt / n:.1f}%)")

    sector_dist = df["sector"].value_counts()
    logger.info("  Sector distribution:")
    for sec, cnt in sector_dist.items():
        logger.info(f"    {sec}: {cnt:,} ({100 * cnt / n:.1f}%)")

    return df
