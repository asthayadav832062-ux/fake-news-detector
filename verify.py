"""
verify.py
-----------
Live fact-check / corroboration layer.

The trained ML model (train.py) only knows patterns from its training
data (2016-17, mostly US). It cannot know about current events or
news from other countries. This module fills that gap by searching
live news sources for corroborating coverage of a claim.

Approach: extract the key phrase(s) from the input text, search
NewsAPI for recent articles mentioning it, and score how strongly the
claim is corroborated by real news outlets.

Get a free API key at: https://newsapi.org/register
Then set it as an environment variable:
    export NEWSAPI_KEY="d1987d0b50a94c4faa0e41ea9f23f933"       (macOS/Linux)
    setx NEWSAPI_KEY "d1987d0b50a94c4faa0e41ea9f23f933"        
        (Windows, restart terminal after)

Or pass it directly to verify_claim(text, api_key="...").
"""

import os
import re
import requests

NEWSAPI_URL = "https://newsapi.org/v2/everything"

# A small set of generally high-credibility outlets, used to weight
# corroboration more heavily when they're among the sources found.
TRUSTED_DOMAINS = {
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "npr.org",
    "theguardian.com", "aljazeera.com", "bloomberg.com", "cnn.com",
    "nytimes.com", "washingtonpost.com", "ndtv.com", "thehindu.com",
    "indianexpress.com", "timesofindia.indiatimes.com",
}


def _extract_query(text: str, max_words: int = 20) -> str:
    """Pull a short, search-friendly query out of a longer input.

    Takes the first max_words words of the cleaned text. Uses a
    word-count cap rather than sentence-boundary splitting, since
    real-world text often has run-on sentences or missing spaces
    after commas that make sentence detection unreliable — and a
    slightly longer query (more specific nouns/keywords) tends to
    match news search APIs better than a very short, generic one.
    """
    text = text.strip()
    text = re.sub(r"[^\w\s]", " ", text)  # strip punctuation first
    words = text.split()
    words = words[:max_words]
    query = " ".join(words).strip()
    return query


def build_manual_verification_links(text: str) -> dict:
    """Build direct links so the user can manually double-check a claim
    themselves, instead of only trusting the automated verdict.

    Returns a dict of {label: url}.
    """
    import urllib.parse

    query = _extract_query(text, max_words=15)
    encoded = urllib.parse.quote(query)

    return {
        "Google News search": f"https://news.google.com/search?q={encoded}",
        "Google Search": f"https://www.google.com/search?q={encoded}",
        "Google Fact Check Explorer": f"https://toolbox.google.com/factcheck/explorer/search/{encoded}",
    }


def verify_claim(text: str, api_key: str = None, page_size: int = 10, timeout: int = 15, retries: int = 1) -> dict:
    """Search live news for corroboration of the given text.

    Returns a dict:
        {
            "checked": bool,          # whether the search actually ran
            "query": str,              # the search query used
            "article_count": int,      # number of matching articles found
            "trusted_count": int,      # how many were from trusted domains
            "sources": list[str],      # up to 5 source names found
            "verdict": str,            # "corroborated" / "unclear" / "no_coverage" / "error"
            "error": str or None,
        }
    """
    api_key = api_key or os.environ.get("NEWSAPI_KEY")
    query = _extract_query(text)

    if not api_key:
        return {
            "checked": False, "query": query, "article_count": 0,
            "trusted_count": 0, "sources": [], "verdict": "no_api_key",
            "error": "No NEWSAPI_KEY set. Skipping live verification.",
        }

    if not query:
        return {
            "checked": False, "query": query, "article_count": 0,
            "trusted_count": 0, "sources": [], "verdict": "no_query",
            "error": "Could not extract a search query from the input.",
        }

    last_exception = None
    for attempt in range(retries + 1):
        try:
            resp = requests.get(
                NEWSAPI_URL,
                params={
                    "q": query,
                    "sortBy": "relevancy",
                    "pageSize": page_size,
                    "language": "en",
                    "apiKey": api_key,
                },
                timeout=timeout,
            )
            data = resp.json()
            last_exception = None
            break
        except requests.RequestException as e:
            last_exception = e
            continue

    if last_exception is not None:
        return {
            "checked": False, "query": query, "article_count": 0,
            "trusted_count": 0, "sources": [], "verdict": "error",
            "error": str(last_exception),
        }

    if data.get("status") != "ok":
        return {
            "checked": False, "query": query, "article_count": 0,
            "trusted_count": 0, "sources": [], "verdict": "error",
            "error": data.get("message", "Unknown API error"),
        }

    articles = data.get("articles", [])
    article_count = len(articles)

    sources = []
    trusted_count = 0
    for a in articles:
        domain = (a.get("source", {}) or {}).get("name", "unknown")
        url = a.get("url", "")
        sources.append(domain)
        if any(td in url for td in TRUSTED_DOMAINS):
            trusted_count += 1

    # Simple corroboration heuristic
    if trusted_count >= 2:
        verdict = "corroborated"
    elif article_count >= 3:
        verdict = "some_coverage"
    elif article_count > 0:
        verdict = "limited_coverage"
    else:
        verdict = "no_coverage"

    return {
        "checked": True, "query": query, "article_count": article_count,
        "trusted_count": trusted_count, "sources": sources[:5],
        "verdict": verdict, "error": None,
    }


def manual_check_links(query: str) -> dict:
    """Build direct links to trusted fact-checking and search sites,
    pre-filled with the query, so a user can manually verify a claim
    themselves rather than trusting any single automated verdict.
    """
    from urllib.parse import quote_plus
    q = quote_plus(query)

    return {
        "Google News": f"https://news.google.com/search?q={q}",
        "Google Search": f"https://www.google.com/search?q={q}",
        "Google Fact Check Explorer": f"https://toolbox.google.com/factcheck/explorer/search/{q}",
        "Snopes": f"https://www.snopes.com/?s={q}",
        "PolitiFact": f"https://www.politifact.com/search/?q={q}",
        "Reuters Fact Check": f"https://www.reuters.com/site-search/?query={q}",
        "AltNews (India)": f"https://www.altnews.in/?s={q}",
        "BOOM Live (India)": f"https://www.boomlive.in/search?q={q}",
    }


if __name__ == "__main__":
    import sys
    text = " ".join(sys.argv[1:]) or "Narendra Modi announced demonetisation"
    result = verify_claim(text)
    print(result)
