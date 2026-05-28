from __future__ import annotations

import os
from typing import Any

import pandas as pd
import requests


NEWS_API_URL = "https://newsapi.org/v2/everything"


class NewsAPIError(RuntimeError):
    """Raised when NewsAPI returns an error response."""


def _extract_article(article: dict[str, Any]) -> dict[str, str]:
    """Normalize a NewsAPI article payload."""
    source = article.get("source") or {}
    return {
        "title": article.get("title") or "",
        "description": article.get("description") or "",
        "content": article.get("content") or "",
        "source": source.get("name") or "",
        "url": article.get("url") or "",
    }


def fetch_latest_news(query: str = "technology", n_articles: int = 5) -> pd.DataFrame:
    """Fetch recent news articles from NewsAPI.

    Requires the API key in the NEWS_API_KEY environment variable.
    Returns an empty dataframe when the API key is missing or no articles are found.
    Raises NewsAPIError for API and network failures.
    """
    columns = ["title", "description", "content", "source", "url"]
    api_key = os.getenv("NEWS_API_KEY")
    if not api_key:
        return pd.DataFrame(columns=columns)

    params = {
        "q": query,
        "pageSize": max(1, min(int(n_articles), 100)),
        "sortBy": "publishedAt",
        "language": "en",
        "apiKey": api_key,
    }

    try:
        response = requests.get(NEWS_API_URL, params=params, timeout=15)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise NewsAPIError(f"NewsAPI request failed: {exc}") from exc
    except ValueError as exc:
        raise NewsAPIError("NewsAPI returned an invalid JSON response.") from exc

    if payload.get("status") != "ok":
        message = payload.get("message", "Unknown NewsAPI error.")
        raise NewsAPIError(message)

    articles = payload.get("articles") or []
    if not articles:
        return pd.DataFrame(columns=columns)

    return pd.DataFrame([_extract_article(article) for article in articles], columns=columns)
