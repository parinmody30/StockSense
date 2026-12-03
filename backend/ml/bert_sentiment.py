import re
import time
import hashlib
import numpy as np
import requests

from bs4 import BeautifulSoup
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import List, Tuple

import torch
from transformers import pipeline

from config import (
    FINBERT_MODEL,
    FALLBACK_BERT,
    DEVICE,
    NEWS_LOOKBACK_DAYS,
    MAX_HEADLINES,
    SENTIMENT_DECAY,
)


# ============================================================
# CONFIGURATION
# ============================================================

CACHE_TTL_HOURS = 6
REQUEST_TIMEOUT = 10
MAX_TEXT_LENGTH = 512

SENTIMENT_DIM = 6

_NEWS_CACHE = {}
_SENTIMENT_CACHE = {}

_SESSION = requests.Session()

_SESSION.headers.update({
    "User-Agent": (
        "Mozilla/5.0 "
        "(Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 "
        "(KHTML, like Gecko) "
        "Chrome/131.0 Safari/537.36"
    )
})


# ============================================================
# FINBERT ANALYZER
# ============================================================

class FinBERTAnalyzer:

    _instance = None

    def __new__(cls):

        if cls._instance is None:

            cls._instance = super().__new__(
                cls,
            )

            cls._instance._loaded = False

        return cls._instance

    def _load(self):

        if self._loaded:
            return

        device_id = (
            0
            if torch.cuda.is_available()
            else -1
        )

        print(
            f"[BERT] Loading financial sentiment model "
            f"on {'GPU' if device_id == 0 else 'CPU'}..."
        )

        try:

            self._pipe = pipeline(
                "text-classification",
                model=FINBERT_MODEL,
                tokenizer=FINBERT_MODEL,
                max_length=MAX_TEXT_LENGTH,
                truncation=True,
                top_k=None,
                device=device_id,
            )

            self._mode = "finbert"

            print(
                "[BERT] FinBERT loaded successfully."
            )

        except Exception as e:

            print(
                f"[BERT] FinBERT loading failed: {e}"
            )

            print(
                f"[BERT] Loading fallback model: "
                f"{FALLBACK_BERT}"
            )

            try:

                self._pipe = pipeline(
                    "text-classification",
                    model=FALLBACK_BERT,
                    tokenizer=FALLBACK_BERT,
                    max_length=MAX_TEXT_LENGTH,
                    truncation=True,
                    top_k=None,
                    device=device_id,
                )

                self._mode = "fallback"

                print(
                    "[BERT] Fallback model loaded."
                )

            except Exception as fallback_error:

                raise RuntimeError(
                    "Both FinBERT and fallback sentiment "
                    "models failed to load."
                ) from fallback_error

        self._loaded = True

    # --------------------------------------------------------
    # LABEL NORMALIZATION
    # --------------------------------------------------------

    @staticmethod
    def _normalize_finbert(raw):

        scores = {
            "positive": 0.0,
            "negative": 0.0,
            "neutral": 0.0,
        }

        for item in raw:

            label = str(
                item.get(
                    "label",
                    "",
                )
            ).lower()

            score = float(
                item.get(
                    "score",
                    0.0,
                )
            )

            if label in scores:

                scores[label] = score

        total = sum(
            scores.values(),
        )

        if total <= 0:

            return {
                "positive": 1 / 3,
                "negative": 1 / 3,
                "neutral": 1 / 3,
            }

        return {
            key: value / total
            for key, value in scores.items()
        }

    @staticmethod
    def _normalize_fallback(raw):

        scores = {
            str(item["label"]).upper(): float(item["score"])
            for item in raw
        }

        positive = scores.get(
            "POSITIVE",
            0.0,
        )

        negative = scores.get(
            "NEGATIVE",
            0.0,
        )

        # Fallback SST-2 is binary.
        # Convert confidence into a neutral-aware distribution.
        confidence = max(
            positive,
            negative,
        )

        polarity = (
            1.0
            if positive >= negative
            else -1.0
        )

        directional_confidence = abs(
            positive - negative,
        )

        neutral = max(
            0.0,
            1.0 - directional_confidence,
        )

        if polarity > 0:

            positive_score = (
                1.0 - neutral
            )

            negative_score = 0.0

        else:

            positive_score = 0.0

            negative_score = (
                1.0 - neutral
            )

        total = (
            positive_score
            + negative_score
            + neutral
        )

        if total <= 0:

            return {
                "positive": 1 / 3,
                "negative": 1 / 3,
                "neutral": 1 / 3,
            }

        return {
            "positive": positive_score / total,
            "negative": negative_score / total,
            "neutral": neutral / total,
        }

    # --------------------------------------------------------
    # SCORING
    # --------------------------------------------------------

    def score_batch(
        self,
        texts: List[str],
        batch_size=16,
    ):

        self._load()

        if not texts:
            return []

        cleaned_texts = [
            str(text)[:MAX_TEXT_LENGTH].strip()
            for text in texts
        ]

        results = []

        valid_indices = [
            i
            for i, text in enumerate(cleaned_texts)
            if text
        ]

        valid_texts = [
            cleaned_texts[i]
            for i in valid_indices
        ]

        # Neutral default for empty text.
        for _ in cleaned_texts:

            results.append({
                "positive": 1 / 3,
                "negative": 1 / 3,
                "neutral": 1 / 3,
            })

        if not valid_texts:
            return results

        try:

            raw_results = self._pipe(
                valid_texts,
                batch_size=batch_size,
            )

            for index, raw in zip(
                valid_indices,
                raw_results,
            ):

                if self._mode == "finbert":

                    normalized = self._normalize_finbert(
                        raw,
                    )

                else:

                    normalized = self._normalize_fallback(
                        raw,
                    )

                results[index] = normalized

        except Exception as e:

            print(
                f"[BERT] Batch inference failed: {e}"
            )

            # Individual inference fallback.
            for index in valid_indices:

                try:

                    raw = self._pipe(
                        cleaned_texts[index],
                    )[0]

                    if self._mode == "finbert":

                        results[index] = (
                            self._normalize_finbert(
                                raw,
                            )
                        )

                    else:

                        results[index] = (
                            self._normalize_fallback(
                                raw,
                            )
                        )

                except Exception:

                    results[index] = {
                        "positive": 1 / 3,
                        "negative": 1 / 3,
                        "neutral": 1 / 3,
                    }

        return results


# ============================================================
# HEADLINE CLEANING
# ============================================================

def _clean_headline(
    text: str,
) -> str:

    if not text:
        return ""

    text = str(
        text,
    )

    text = re.sub(
        r"<[^>]+>",
        "",
        text,
    )

    text = re.sub(
        r"&amp;",
        "&",
        text,
    )

    text = re.sub(
        r"&quot;",
        '"',
        text,
    )

    text = re.sub(
        r"&#39;",
        "'",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


# ============================================================
# DATE PARSING
# ============================================================

def _parse_pub_date(
    pub_date,
):

    if not pub_date:
        return None

    try:

        dt = parsedate_to_datetime(
            pub_date,
        )

        if dt.tzinfo is None:

            dt = dt.replace(
                tzinfo=timezone.utc,
            )

        return dt.astimezone(
            timezone.utc,
        )

    except Exception:

        return None


def _recency_weight(
    pub_date,
    now,
):

    dt = _parse_pub_date(
        pub_date,
    )

    if dt is None:
        return 0.5

    days_old = max(
        0.0,
        (
            now - dt
        ).total_seconds()
        / 86400.0,
    )

    return float(
        SENTIMENT_DECAY ** days_old
    )


# ============================================================
# NEWS FETCHING
# ============================================================

def fetch_headlines(
    company: str,
    ticker: str,
    n: int = MAX_HEADLINES,
) -> List[Tuple[str, float]]:

    company = company.upper().strip()
    ticker = ticker.upper().strip()

    cache_key = (
        company,
        ticker,
        int(n),
    )

    now = datetime.now(
        timezone.utc,
    )

    # --------------------------------------------------------
    # CACHE
    # --------------------------------------------------------

    if cache_key in _NEWS_CACHE:

        cached_headlines, cached_time = (
            _NEWS_CACHE[
                cache_key
            ]
        )

        if (
            now - cached_time
        ).total_seconds() < CACHE_TTL_HOURS * 3600:

            return cached_headlines

    headlines = []
    seen_hashes = set()

    cutoff = (
        now
        - timedelta(
            days=NEWS_LOOKBACK_DAYS,
        )
    )

    # --------------------------------------------------------
    # HEADLINE ADDER
    # --------------------------------------------------------

    def add(
        title,
        pub_date=None,
    ):

        title = _clean_headline(
            title,
        )

        if (
            not title
            or len(title) < 15
        ):
            return

        # Deduplicate by normalized text.
        normalized = re.sub(
            r"[^a-z0-9]+",
            "",
            title.lower(),
        )

        if not normalized:
            return

        headline_hash = hashlib.md5(
            normalized.encode(
                "utf-8",
            )
        ).hexdigest()

        if headline_hash in seen_hashes:
            return

        # Remove old news.
        dt = _parse_pub_date(
            pub_date,
        )

        if (
            dt is not None
            and dt < cutoff
        ):
            return

        seen_hashes.add(
            headline_hash,
        )

        weight = _recency_weight(
            pub_date,
            now,
        )

        headlines.append(
            (
                title,
                weight,
            )
        )

    # --------------------------------------------------------
    # RSS PARSER
    # --------------------------------------------------------

    def parse_rss(
        url,
        limit,
    ):

        try:

            response = _SESSION.get(
                url,
                timeout=REQUEST_TIMEOUT,
            )

            response.raise_for_status()

            soup = BeautifulSoup(
                response.content,
                "xml",
            )

            items = soup.find_all(
                "item",
            )

            for item in items[:limit]:

                title_node = item.find(
                    "title",
                )

                date_node = item.find(
                    "pubDate",
                )

                title = (
                    title_node.get_text(
                        strip=True,
                    )
                    if title_node
                    else ""
                )

                pub_date = (
                    date_node.get_text(
                        strip=True,
                    )
                    if date_node
                    else None
                )

                add(
                    title,
                    pub_date,
                )

        except Exception as e:

            print(
                f"[NEWS] RSS source error: {e}"
            )

    # --------------------------------------------------------
    # YAHOO FINANCE RSS
    # --------------------------------------------------------

    yahoo_url = (
        "https://feeds.finance.yahoo.com/rss/2.0/headline"
        f"?s={ticker}&region=IN&lang=en-IN"
    )

    parse_rss(
        yahoo_url,
        max(
            1,
            n // 3,
        ),
    )

    # --------------------------------------------------------
    # GOOGLE NEWS COMPANY SEARCH
    # --------------------------------------------------------

    google_company_url = (
        "https://news.google.com/rss/search"
        f"?q={company}+NSE+stock+India"
        "&hl=en-IN&gl=IN&ceid=IN:en"
    )

    parse_rss(
        google_company_url,
        n,
    )

    # --------------------------------------------------------
    # GOOGLE NEWS FINANCIAL SOURCES
    # --------------------------------------------------------

    google_finance_url = (
        "https://news.google.com/rss/search"
        f"?q={company}+Moneycontrol+OR+NSE+OR+BSE"
        "&hl=en-IN&gl=IN&ceid=IN:en"
    )

    parse_rss(
        google_finance_url,
        n,
    )

    # --------------------------------------------------------
    # SORT AND LIMIT
    # --------------------------------------------------------

    headlines = headlines[
        :n
    ]

    _NEWS_CACHE[
        cache_key
    ] = (
        headlines,
        now,
    )

    print(
        f"[NEWS] {company}: "
        f"{len(headlines)} unique recent headlines"
    )

    return headlines


# ============================================================
# SENTIMENT VECTOR
# ============================================================

def compute_sentiment_vector(
    company: str,
    ticker: str,
) -> np.ndarray:

    company = company.upper().strip()
    ticker = ticker.upper().strip()

    now = datetime.now(
        timezone.utc,
    )

    # --------------------------------------------------------
    # CACHE
    # --------------------------------------------------------

    if company in _SENTIMENT_CACHE:

        cached_vector, cached_time = (
            _SENTIMENT_CACHE[
                company
            ]
        )

        if (
            now - cached_time
        ).total_seconds() < CACHE_TTL_HOURS * 3600:

            print(
                f"[BERT] Cached sentiment used for {company}"
            )

            return cached_vector.copy()

    # --------------------------------------------------------
    # FETCH NEWS
    # --------------------------------------------------------

    headlines_with_weights = fetch_headlines(
        company,
        ticker,
        MAX_HEADLINES,
    )

    if not headlines_with_weights:

        vec = np.zeros(
            SENTIMENT_DIM,
            dtype=np.float32,
        )

        _SENTIMENT_CACHE[
            company
        ] = (
            vec,
            now,
        )

        return vec

    # --------------------------------------------------------
    # ANALYZE HEADLINES
    # --------------------------------------------------------

    analyzer = FinBERTAnalyzer()

    texts = [
        headline
        for headline, _ in headlines_with_weights
    ]

    weights = np.array(
        [
            weight
            for _, weight in headlines_with_weights
        ],
        dtype=np.float32,
    )

    # Avoid zero-weight averages.
    weights = np.maximum(
        weights,
        1e-6,
    )

    scores = analyzer.score_batch(
        texts,
    )

    pos_scores = np.array(
        [
            score["positive"]
            for score in scores
        ],
        dtype=np.float32,
    )

    neg_scores = np.array(
        [
            score["negative"]
            for score in scores
        ],
        dtype=np.float32,
    )

    neu_scores = np.array(
        [
            score["neutral"]
            for score in scores
        ],
        dtype=np.float32,
    )

    # --------------------------------------------------------
    # WEIGHTED FEATURES
    # --------------------------------------------------------

    raw_scores = (
        pos_scores
        - neg_scores
    )

    weighted_score = float(
        np.average(
            raw_scores,
            weights=weights,
        )
    )

    pos_ratio = float(
        np.average(
            pos_scores,
            weights=weights,
        )
    )

    neg_ratio = float(
        np.average(
            neg_scores,
            weights=weights,
        )
    )

    uncertainty = float(
        np.average(
            neu_scores,
            weights=weights,
        )
    )

    headline_count_norm = min(
        1.0,
        len(headlines_with_weights)
        / max(
            MAX_HEADLINES,
            1,
        ),
    )

    # --------------------------------------------------------
    # SENTIMENT MOMENTUM
    # --------------------------------------------------------

    previous_score = 0.0

    if company in _SENTIMENT_CACHE:

        previous_vector = (
            _SENTIMENT_CACHE[
                company
            ][0]
        )

        previous_score = float(
            previous_vector[0]
        )

    sentiment_momentum = (
        weighted_score
        - previous_score
    )

    # --------------------------------------------------------
    # VECTOR
    # --------------------------------------------------------

    vec = np.array(
        [
            weighted_score,
            pos_ratio,
            neg_ratio,
            uncertainty,
            headline_count_norm,
            sentiment_momentum,
        ],
        dtype=np.float32,
    )

    vec = np.nan_to_num(
        vec,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    # --------------------------------------------------------
    # SAVE CACHE
    # --------------------------------------------------------

    _SENTIMENT_CACHE[
        company
    ] = (
        vec,
        now,
    )

    print(
        f"[BERT] {company} sentiment: "
        f"score={weighted_score:.3f} "
        f"pos={pos_ratio:.2f} "
        f"neg={neg_ratio:.2f} "
        f"neutral={uncertainty:.2f} "
        f"news={len(headlines_with_weights)}"
    )

    return vec


# ============================================================
# DAILY SENTIMENT
# ============================================================

def get_daily_sentiment_series(
    company: str,
    ticker: str,
    n_days: int,
) -> np.ndarray:

    """
    This currently returns a tiled current sentiment vector.

    This is NOT historically date-aligned and must NOT be used
    for historical model training because it would introduce
    look-ahead leakage.
    """

    vec = compute_sentiment_vector(
        company,
        ticker,
    )

    return np.tile(
        vec,
        (
            n_days,
            1,
        ),
    ).astype(
        np.float32,
    )


# ============================================================
# TRAINING SENTIMENT INTERFACE
# ============================================================

def get_sentiment_series(
    company,
):

    """
    Historical sentiment is currently unavailable with correct
    stock-date alignment.

    Return None so the data pipeline uses neutral sentiment
    rather than leaking today's news into historical samples.
    """

    return None