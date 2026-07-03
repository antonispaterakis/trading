"""Tiered news validator: keeps pump-and-dump bait out of the signal path
while spending LLM tokens only on the claims that actually warrant it.

Tiers (cheapest first):
  1. Trusted-domain whitelist        -> accept, 0 tokens
  2. Blacklisted domain              -> reject, 0 tokens
  3. No high-impact keywords         -> medium score, 0 tokens
  4. Unknown domain + massive claim  -> Claude judge (real API call)

The judge requires the `anthropic` package and an API credential
(ANTHROPIC_API_KEY or an `ant auth login` profile). Without either, tier 4
degrades to a loud, conservative 0.3 — unverified breaking news never gets a
free pass into the trading engine.
"""

from __future__ import annotations

import json
from urllib.parse import urlparse

try:
    import anthropic
except ImportError:
    anthropic = None

# Tier 1: Whitelist (auto-accept). Exact host or any subdomain.
TRUSTED_DOMAINS = {
    "bloomberg.com",
    "reuters.com",
    "wsj.com",
    "ft.com",
    "cnbc.com",
    "sec.gov",
    "coindesk.com",
}

# Tier 2: Blacklist (auto-reject). Populate from live experience.
BLACKLISTED_DOMAINS: set[str] = set()

# Tier 3: claims big enough to move a price — the only ones worth tokens.
HIGH_IMPACT_KEYWORDS = [
    "merger",
    "acquisition",
    "bankruptcy",
    "hacked",
    "exploit",
    "secures funding",
    "investigation",
    "resigns",
    "scandal",
    "etf approval",
    "delisting",
]

JUDGE_MODEL = "claude-opus-4-8"

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "confidence": {
            "type": "number",
            "description": "0.0 = certainly fake/pump-and-dump, 1.0 = certainly credible",
        },
        "reason": {"type": "string"},
    },
    "required": ["confidence", "reason"],
    "additionalProperties": False,
}

# Conservative score when the judge is unavailable or errors: an unverified
# high-impact claim must never trade like confirmed news.
FALLBACK_CONFIDENCE = 0.3


def check_news_confidence(article_url: str, headline: str, content: str = "") -> float:
    """Return a confidence score in [0.0, 1.0] for a news item."""
    domain = _extract_domain(article_url)

    # Tier 1: trusted source — 0 tokens
    if _domain_in(domain, TRUSTED_DOMAINS):
        return 1.0

    # Tier 2: known garbage — 0 tokens
    if _domain_in(domain, BLACKLISTED_DOMAINS):
        return 0.0

    # Tier 3: unknown source but no extraordinary claim — 0 tokens
    headline_lower = headline.lower()
    if not any(kw in headline_lower for kw in HIGH_IMPACT_KEYWORDS):
        return 0.5

    # Tier 4: unknown source making a market-moving claim — ask the judge
    return _call_llm_judge(domain, headline, content)


def _extract_domain(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def _domain_in(domain: str, domain_set: set[str]) -> bool:
    """Match exact domain or subdomain (news.bloomberg.com -> bloomberg.com),
    without matching lookalikes (bloomberg.com.evil.xyz)."""
    if not domain:
        return False
    return any(domain == d or domain.endswith("." + d) for d in domain_set)


def _call_llm_judge(domain: str, headline: str, content: str) -> float:
    if anthropic is None:
        print(
            "[News Validator] anthropic package not installed — cannot verify "
            f"high-impact claim from unknown domain '{domain}'. "
            f"Conservative confidence {FALLBACK_CONFIDENCE}."
        )
        return FALLBACK_CONFIDENCE

    prompt = (
        "You are a fraud filter for a crypto trading system. Assess whether "
        "this breaking-news item is credible or shows signs of fake news / "
        "pump-and-dump manipulation (unknown outlet, sensational claim, no "
        "named sources, urgency language, unverifiable specifics).\n\n"
        f"Source domain: {domain or 'unknown'}\n"
        f"Headline: {headline}\n"
        f"Body excerpt: {content[:2000] if content else '(none provided)'}"
    )

    try:
        client = anthropic.Anthropic()
        response = client.messages.create(
            model=JUDGE_MODEL,
            max_tokens=1024,
            output_config={"format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
            messages=[{"role": "user", "content": prompt}],
        )
        if response.stop_reason == "refusal":
            print(f"[News Validator] Judge refused on '{headline}' — conservative.")
            return FALLBACK_CONFIDENCE

        text = next(b.text for b in response.content if b.type == "text")
        verdict = json.loads(text)
        confidence = max(0.0, min(1.0, float(verdict["confidence"])))
        print(
            f"[News Validator] Judge on '{headline[:60]}': "
            f"{confidence:.2f} ({verdict.get('reason', '')[:100]})"
        )
        return confidence
    except anthropic.AuthenticationError:
        print(
            "[News Validator] No valid Anthropic credential (set ANTHROPIC_API_KEY "
            f"or run `ant auth login`). Conservative confidence {FALLBACK_CONFIDENCE}."
        )
        return FALLBACK_CONFIDENCE
    except anthropic.RateLimitError:
        print("[News Validator] Rate limited — conservative confidence.")
        return FALLBACK_CONFIDENCE
    except anthropic.APIStatusError as e:
        print(f"[News Validator] API error {e.status_code} — conservative confidence.")
        return FALLBACK_CONFIDENCE
    except (anthropic.APIConnectionError, StopIteration, ValueError, KeyError) as e:
        print(f"[News Validator] Judge failed ({e!r}) — conservative confidence.")
        return FALLBACK_CONFIDENCE
