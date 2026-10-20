"""Client for the Datamuse word-finding API (https://www.datamuse.com/api/).

Free, no API key. Failures return an empty list so the demo keeps working
if the service is slow or unreachable.
"""
from __future__ import annotations

import logging
import re
from typing import Optional

log = logging.getLogger(__name__)
BLANK_RE = re.compile(r"_{2,}")


def context_words(sentence: Optional[str]):
    """The single words immediately left and right of the blank (or None)."""
    if not sentence:
        return None, None
    m = BLANK_RE.search(sentence)
    if not m:
        return None, None
    left = re.findall(r"[A-Za-z']+", sentence[: m.start()])
    right = re.findall(r"[A-Za-z']+", sentence[m.end():])
    return (left[-1].lower() if left else None), (right[0].lower() if right else None)


class DatamuseClient:
    def __init__(self, session=None, base_url: str = "https://api.datamuse.com", timeout: float = 5.0):
        if session is None:
            import requests

            session = requests.Session()
        self.session = session
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def words(self, description: str, sentence: Optional[str] = None,
              first_letters: Optional[str] = None, limit: int = 20) -> list:
        """Return [(word, score)] for words whose meaning is like ``description``."""
        params = {"ml": description, "max": limit}
        if first_letters and len(first_letters) == 1:
            params["sp"] = first_letters + "*"
        lc, rc = context_words(sentence)
        if lc:
            params["lc"] = lc
        if rc:
            params["rc"] = rc
        try:
            resp = self.session.get(f"{self.base_url}/words", params=params, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:  # network, HTTP or JSON errors
            log.warning("Datamuse request failed: %s", exc)
            return []
        out = []
        for i, item in enumerate(data):
            word = item.get("word", "").strip().lower()
            if not word or " " in word:
                continue
            out.append((word, float(item.get("score", max(1, limit - i)))))
        return out
