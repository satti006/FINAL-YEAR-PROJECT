"""Live Agentic RAG fact-checking engine with DuckDuckGo, trusted RSS, Google Fact Check, and FAISS."""

from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

import numpy as np
from gemini_client import generate
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None

try:
    from ddgs import DDGS  # type: ignore
except ImportError:  # pragma: no cover
    DDGS = None


TRUSTED_DOMAINS = (
    "bbc.com",
    "bbc.co.uk",
    "dawn.com",
    "reuters.com",
    "apnews.com",
    "aljazeera.com",
    "geo.tv",
    "thenews.com.pk",
    "tribune.com.pk",
    "afp.com",
    "factcheck.afp.com",
    "sochfactcheck.com",
    "voanews.com",
    "deewa.voanews.com",
    "arynews.tv",
    "samaa.tv",
    "independenturdu.com",
    "urdu.geo.tv",
    "factcheck.apnews.com",
)

# Search both reporting and dedicated claim reviews. A source match is evidence,
# not a truth label: the retrieved article may itself be debunking the claim.
SEARCH_DOMAINS = (
    "sochfactcheck.com", "factcheck.afp.com", "dawn.com", "geo.tv",
    "tribune.com.pk", "bbc.com", "reuters.com", "apnews.com",
)

TRUSTED_RSS_FEEDS = {
    "en": [
        ("Dawn News", "https://www.dawn.com/feeds/home"),
        ("BBC World", "https://feeds.bbci.co.uk/news/world/rss.xml"),
        ("BBC Asia", "https://feeds.bbci.co.uk/news/world/asia/rss.xml"),
    ],
    "ur": [
        ("BBC Urdu", "https://feeds.bbci.co.uk/urdu/rss.xml"),
    ],
    "ps": [
        ("BBC Pashto", "https://feeds.bbci.co.uk/pashto/rss.xml"),
    ],
    "roman": [
        ("Dawn News", "https://www.dawn.com/feeds/home"),
        ("BBC Urdu", "https://feeds.bbci.co.uk/urdu/rss.xml"),
    ],
}


@dataclass
class EvidenceItem:
    """Single retrieved live evidence snippet with source citation and FAISS similarity score."""

    title: str
    snippet: str
    url: str
    source: str
    is_trusted_outlet: bool
    similarity_score: float
    provider: str


@dataclass
class RagFactCheckOutput:
    """Output of the Agentic RAG + Google Fact Check verification pipeline."""

    query_used: str
    rag_verdict: Literal["SUPPORTED", "CONTRADICTED", "UNVERIFIED", "NOT_QUERIED"]
    corroboration_score: float
    explanation: str
    evidence: list[EvidenceItem] = field(default_factory=list)
    fact_check_status: Literal[
        "not_configured", "not_queried", "matches_found", "no_matches", "lookup_failed"
    ] = "not_configured"
    fact_check_message: str = ""
    fact_checks: list[dict] = field(default_factory=list)


def _domain_of(url: str) -> str:
    return (urlsplit(url).hostname or "").lower().removeprefix("www.")


def _is_trusted_url(url: str) -> bool:
    domain = _domain_of(url)
    return any(domain == trusted or domain.endswith(f".{trusted}") for trusted in TRUSTED_DOMAINS)


def _extract_search_query(text: str, title: str | None = None) -> str:
    candidate = (title or "").strip()
    if len(candidate) < 12:
        sentences = re.split(r"(?<=[.!?؟۔])\s+|\n+", text.strip())
        for sentence in sentences:
            cleaned = sentence.strip()
            if len(cleaned) >= 15 and not cleaned.lower().startswith(("spoken audio transcript", "on-screen ticker")):
                candidate = cleaned
                break
        if len(candidate) < 12:
            candidate = text.strip()
    candidate = re.sub(r"\s+", " ", candidate).strip()
    return candidate[:220]


def _rewrite_query_for_search(query: str, language: str) -> list[str]:
    """Use configured LLM to extract crisp fact-check queries (translating Roman Urdu if helpful)."""
    queries = [query]
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or len(query) < 15:
        return queries

    prompt = (
        "Extract 2 concise web search queries to verify the factual claim below against reputable news outlets "
        "(BBC Urdu/Pashto, Dawn, Reuters, Geo, AFP Fact Check). If the input is Roman Urdu/Pashto or Urdu/Pashto, "
        "include one query in the original script/keywords and one concise English news search query. "
        'Return JSON: {"queries": ["...", "..."]}.\n\n'
        f"Language hint: {language}\nClaim: {query}"
    )
    try:
        parsed = json.loads(generate([{"text": prompt}], json_output=True, timeout=10))
        for q in parsed.get("queries", []):
            q_clean = str(q).strip()
            if q_clean and q_clean not in queries:
                queries.append(q_clean[:180])
    except Exception:
        pass
    return queries[:3]


def _search_duckduckgo(queries: list[str], max_results: int = 6) -> list[EvidenceItem]:
    if DDGS is None:
        return []
    items: list[EvidenceItem] = []
    seen_urls: set[str] = set()
    try:
        with DDGS() as ddgs:
            search_queries = [
                f"{queries[0]} (" + " OR ".join(f"site:{domain}" for domain in SEARCH_DOMAINS[:2]) + ")",
                f"{queries[0]} (" + " OR ".join(f"site:{domain}" for domain in SEARCH_DOMAINS[2:6]) + ")",
                *queries[1:],
            ]
            for idx, search_q in enumerate(search_queries):
                try:
                    results = list(ddgs.text(search_q, max_results=max_results))
                except Exception:
                    results = []
                # Fallback to open web search if site-restricted query yielded nothing
                if not results and idx == 0:
                    try:
                        results = list(ddgs.text(queries[0], max_results=max_results))
                    except Exception:
                        results = []
                for entry in results:
                    if not isinstance(entry, dict):
                        continue
                    url = str(entry.get("href") or entry.get("url") or "").strip()
                    title = str(entry.get("title") or "").strip()
                    snippet = str(entry.get("body") or entry.get("snippet") or "").strip()
                    if not url or url in seen_urls or not (title or snippet):
                        continue
                    seen_urls.add(url)
                    items.append(
                        EvidenceItem(
                            title=title or _domain_of(url),
                            snippet=snippet[:400],
                            url=url,
                            source=_domain_of(url),
                            is_trusted_outlet=_is_trusted_url(url),
                            similarity_score=0.0,
                            provider="duckduckgo",
                        )
                    )
    except Exception:
        return items
    return items


def _fetch_trusted_rss(language: str, max_per_feed: int = 8) -> list[EvidenceItem]:
    feeds = TRUSTED_RSS_FEEDS.get(language, TRUSTED_RSS_FEEDS["en"])
    items: list[EvidenceItem] = []
    for source_name, feed_url in feeds:
        req = Request(feed_url, headers={"User-Agent": "MisinformationBusterRAG/1.0"})
        try:
            with urlopen(req, timeout=6) as resp:
                xml_bytes = resp.read()
            root = ET.fromstring(xml_bytes)
            for item in root.findall(".//item")[:max_per_feed]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                desc = re.sub(r"<[^>]+>", " ", (item.findtext("description") or "")).strip()
                if title and link:
                    items.append(
                        EvidenceItem(
                            title=title,
                            snippet=desc[:350],
                            url=link,
                            source=_domain_of(link) or source_name,
                            is_trusted_outlet=True,
                            similarity_score=0.0,
                            provider="trusted_rss",
                        )
                    )
        except Exception:
            continue
    return items


def _rank_evidence_with_faiss(query: str, candidates: list[EvidenceItem], top_k: int = 5) -> list[EvidenceItem]:
    if not candidates:
        return []

    corpus = [query] + [f"{item.title}. {item.snippet}" for item in candidates]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=4096)
    matrix = vectorizer.fit_transform(corpus).astype(np.float32).toarray()

    # L2-normalize vectors for cosine similarity via inner product.
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalized = matrix / norms

    query_vec = normalized[0:1]
    doc_vecs = normalized[1:]

    if faiss is not None and len(doc_vecs) > 0:
        index = faiss.IndexFlatIP(doc_vecs.shape[1])
        index.add(doc_vecs)
        scores, indices = index.search(query_vec, min(top_k, len(candidates)))
        ranked: list[EvidenceItem] = []
        for sim, doc_idx in zip(scores[0], indices[0]):
            if doc_idx < 0:
                continue
            item = candidates[int(doc_idx)]
            boost = 0.08 if item.is_trusted_outlet else 0.0
            item.similarity_score = round(float(min(1.0, max(0.0, sim + boost))), 3)
            ranked.append(item)
        ranked.sort(key=lambda x: (x.is_trusted_outlet, x.similarity_score), reverse=True)
        return ranked

    sims = (doc_vecs @ query_vec.T).flatten()
    for item, sim in zip(candidates, sims):
        boost = 0.08 if item.is_trusted_outlet else 0.0
        item.similarity_score = round(float(min(1.0, max(0.0, sim + boost))), 3)
    candidates.sort(key=lambda x: (x.is_trusted_outlet, x.similarity_score), reverse=True)
    return candidates[:top_k]


def search_google_fact_checks(query: str, language: str) -> dict:
    """Query Google Fact Check Tools API if GOOGLE_FACT_CHECK_API_KEY is configured."""
    api_key = os.getenv("GOOGLE_FACT_CHECK_API_KEY", "").strip()
    if not api_key:
        return {
            "fact_check_status": "not_configured",
            "fact_check_message": (
                "Google Fact Check API key is not configured; live RAG used DuckDuckGo and trusted news RSS feeds."
            ),
            "fact_checks": [],
        }

    lang_code = "ur" if language == "roman" else language
    query_parameters = urlencode(
        {
            "query": query[:300],
            "languageCode": lang_code,
            "pageSize": 5,
            "key": api_key,
        }
    )
    request = Request(
        f"https://factchecktools.googleapis.com/v1alpha1/claims:search?{query_parameters}",
        headers={"Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=8) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        return {
            "fact_check_status": "lookup_failed",
            "fact_check_message": f"Google Fact Check lookup failed with HTTP {exc.code}.",
            "fact_checks": [],
        }
    except (URLError, TimeoutError, UnicodeDecodeError, json.JSONDecodeError):
        return {
            "fact_check_status": "lookup_failed",
            "fact_check_message": "Google Fact Check lookup could not be completed.",
            "fact_checks": [],
        }

    claims = payload.get("claims", [])
    if not isinstance(claims, list):
        return {
            "fact_check_status": "lookup_failed",
            "fact_check_message": "Google Fact Check returned an unexpected response.",
            "fact_checks": [],
        }

    fact_checks = []
    for claim in claims[:5]:
        if not isinstance(claim, dict):
            continue
        for review in (claim.get("claimReview") or [])[:2]:
            if not isinstance(review, dict):
                continue
            publisher = review.get("publisher")
            if isinstance(publisher, dict):
                publisher = publisher.get("name")
            fact_checks.append(
                {
                    "claim_text": str(claim.get("text") or query)[:500],
                    "rating": str(review.get("textualRating") or "Rating not provided")[:200],
                    "publisher": str(publisher)[:200] if publisher else None,
                    "review_date": str(review.get("reviewDate"))[:40] if review.get("reviewDate") else None,
                    "url": str(review.get("url"))[:2000] if review.get("url") else None,
                }
            )

    if fact_checks:
        return {
            "fact_check_status": "matches_found",
            "fact_check_message": "Matching fact-check records were found.",
            "fact_checks": fact_checks,
        }
    return {
        "fact_check_status": "no_matches",
        "fact_check_message": "No matching Google Fact Check record was found.",
        "fact_checks": [],
    }


def _synthesize_rag_verdict(
    claim_text: str,
    evidence: list[EvidenceItem],
    fact_checks: list[dict],
    language: str,
) -> tuple[Literal["SUPPORTED", "CONTRADICTED", "UNVERIFIED"], float, str]:
    if not evidence and not fact_checks:
        return (
            "UNVERIFIED",
            0.0,
            "No live corroborating or contradicting evidence was retrieved from external news sources.",
        )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key and evidence:
        lang_names = {"en": "English", "ur": "Urdu", "ps": "Pashto", "roman": "Roman Urdu / English"}
        evidence_payload = [
            {
                "title": e.title,
                "source": e.source,
                "trusted": e.is_trusted_outlet,
                "snippet": e.snippet,
                "url": e.url,
                "similarity": e.similarity_score,
            }
            for e in evidence[:5]
        ]
        prompt = (
            "You are an Agentic RAG Fact-Checking verifier. Compare the submitted claim against the retrieved "
            "live news evidence and Google Fact Check items. Be conservative: only mark SUPPORTED if reputable "
            "evidence confirms the core claim, CONTRADICTED if evidence/fact-checks debunk or contradict it, "
            "otherwise UNVERIFIED.\n"
            f"Write the explanation concisely (2-3 sentences) in {lang_names.get(language, 'English')}.\n"
            'Return strict JSON: {"rag_verdict": "SUPPORTED"|"CONTRADICTED"|"UNVERIFIED", '
            '"corroboration_score": 0-100, "explanation": "..."}'
        )
        try:
            content = json.dumps({"claim": claim_text[:1000], "retrieved_evidence": evidence_payload, "fact_checks": fact_checks[:3]}, ensure_ascii=False)
            parsed = json.loads(generate([{"text": content}], system=prompt, json_output=True, timeout=15))
            verdict = str(parsed.get("rag_verdict") or "UNVERIFIED").upper()
            if verdict not in {"SUPPORTED", "CONTRADICTED", "UNVERIFIED"}:
                verdict = "UNVERIFIED"
            score = round(min(100.0, max(0.0, float(parsed.get("corroboration_score") or 50.0))), 2)
            explanation = str(parsed.get("explanation") or "").strip()
            if explanation:
                return verdict, score, explanation  # type: ignore[return-value]
        except Exception:
            pass

    # Similar wording cannot establish whether an article supports or debunks a claim.
    top_sim = max((e.similarity_score for e in evidence), default=0.0)
    score = round(min(100.0, top_sim * 100.0), 2)
    return (
        "UNVERIFIED",
        score,
        "Source wording matched, but similarity alone cannot establish whether the claim is true. Review the cited articles and fact-check ratings.",
    )


def run_live_rag_verification(
    text: str,
    language: str,
    *,
    title: str | None = None,
    enable_live_search: bool = True,
) -> RagFactCheckOutput:
    """Run live search + trusted RSS + FAISS semantic ranking + Google Fact Check verification."""
    query = _extract_search_query(text, title=title)
    if len(query) < 10:
        return RagFactCheckOutput(
            query_used=query,
            rag_verdict="NOT_QUERIED",
            corroboration_score=0.0,
            explanation="There was not enough claim text to run live RAG verification.",
            fact_check_status="not_queried",
            fact_check_message="Not enough headline or opening text to search fact-check records.",
        )

    fc_result = search_google_fact_checks(query, language)

    if not enable_live_search:
        return RagFactCheckOutput(
            query_used=query,
            rag_verdict="UNVERIFIED",
            corroboration_score=0.0,
            explanation="Live web RAG search was skipped for this request.",
            fact_check_status=fc_result["fact_check_status"],
            fact_check_message=fc_result["fact_check_message"],
            fact_checks=fc_result["fact_checks"],
        )

    queries = _rewrite_query_for_search(query, language)
    ddg_items = _search_duckduckgo(queries)
    rss_items = _fetch_trusted_rss(language) if len(ddg_items) < 3 else []

    # Deduplicate by URL before FAISS ranking
    merged: list[EvidenceItem] = []
    seen_urls: set[str] = set()
    for item in ddg_items + rss_items:
        if item.url not in seen_urls:
            seen_urls.add(item.url)
            merged.append(item)

    ranked_evidence = _rank_evidence_with_faiss(" ".join(queries[:2]), merged, top_k=5)
    rag_verdict, corr_score, explanation = _synthesize_rag_verdict(
        text, ranked_evidence, fc_result["fact_checks"], language
    )

    return RagFactCheckOutput(
        query_used=queries[0],
        rag_verdict=rag_verdict,
        corroboration_score=corr_score,
        explanation=explanation,
        evidence=ranked_evidence,
        fact_check_status=fc_result["fact_check_status"],
        fact_check_message=fc_result["fact_check_message"],
        fact_checks=fc_result["fact_checks"],
    )
