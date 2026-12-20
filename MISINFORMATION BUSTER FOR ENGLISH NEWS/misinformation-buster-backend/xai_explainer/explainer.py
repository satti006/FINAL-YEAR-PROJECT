"""Explainable AI (XAI) module: LIME-style token perturbation, Roman script support, and multilingual explanations."""

from __future__ import annotations

import json
import os
import re
from gemini_client import generate
from dataclasses import dataclass, field
from typing import Callable, Literal
from urllib.request import Request, urlopen


SupportedLanguage = Literal["en", "ur", "ps", "roman"]

CLICKBAIT_TERMS: dict[str, tuple[str, ...]] = {
    "en": ("you won't believe", "shocking", "secret they don't want", "what happened next", "breaking truth", "viral"),
    "ur": ("حیران کن", "یقین نہیں آئے گا", "خفیہ", "دھماکہ خیز", "چونکا دینے والا"),
    "ps": ("حیرانوونکی", "باور به ونه کړئ", "پټ", "د حیرانتیا وړ"),
    "roman": ("yaqeen nahi", "hairan kun", "khufia", "laazmi share", "forward karein", "sach samne", "breaking"),
}

ABSOLUTE_TERMS: dict[str, tuple[str, ...]] = {
    "en": ("always", "never", "everyone", "nobody", "100% proven", "undeniable", "guaranteed"),
    "ur": ("ہمیشہ", "کبھی نہیں", "سب لوگ", "کوئی بھی نہیں", "سو فیصد"),
    "ps": ("تل", "هیڅکله", "هر څوک", "هیڅوک", "سل په سلو"),
    "roman": ("hamesha", "kabhi nahi", "sab log", "koi bhi nahi", "100%", "pakka sach", "bilkul"),
}

EMOTIVE_TERMS: dict[str, tuple[str, ...]] = {
    "en": ("evil", "disgusting", "traitor", "corrupt", "monster", "criminal", "conspiracy"),
    "ur": ("غدار", "بدعنوان", "مجرم", "گھناؤنا", "سازش"),
    "ps": ("غدار", "فاسد", "مجرم", "کرغېړن", "دسیسه"),
    "roman": ("ghaddar", "chor", "mujrim", "sazish", "jhoot", "bakwas", "zalim", "dhoka"),
}

POSITIVE_TERMS = {
    "en": ("good", "success", "benefit", "improve", "positive", "confirmed", "official"),
    "roman": ("behtar", "kamyab", "tasdeeq", "fayda", "sahih"),
}

NEGATIVE_TERMS = {
    "en": ("bad", "failure", "harm", "worse", "negative", "fraud", "fake"),
    "roman": ("bura", "nuksan", "jhoot", "afwah", "dhoka", "nakam"),
}


@dataclass
class TokenAttribution:
    """LIME-style local perturbation attribution for an influential keyword."""

    token: str
    weight: float
    impact: Literal["fake_indicator", "credible_indicator"]
    reason: str


@dataclass
class XAIExplanation:
    """Structured explainability output combining token attributions and multilingual summary."""

    highlighted_tokens: list[TokenAttribution] = field(default_factory=list)
    summary: str = ""
    method: str = "LIME-perturbation + multilingual lexical XAI"


def detect_language(text: str, fallback: str = "en") -> SupportedLanguage:
    """Identify English, Urdu, Pashto, or Roman Urdu/Pashto script."""
    if re.search(r"[ټډړږښګڼۍې]", text):
        return "ps"
    if re.search(r"[\u0600-\u06FF]", text):
        return "ur"
    roman_markers = (
        "khabar", "yeh", "hai", "hain", "nahi", "kya", "mein", "aur", "ko", "ki",
        "ka", "ke", "se", "par", "sazish", "haqeeqat", "laazmi", "awam", "hukumat",
    )
    lower = text.casefold()
    hits = sum(1 for word in roman_markers if re.search(rf"\b{word}\b", lower))
    if hits >= 2:
        return "roman"
    if fallback in {"en", "ur", "ps", "roman"}:
        return fallback  # type: ignore[return-value]
    return "en"


def analyze_sentiment(text: str, language: str) -> str:
    if language not in {"en", "roman"}:
        return "not_assessed"
    normalized_text = text.casefold()
    positive = sum(normalized_text.count(term) for term in POSITIVE_TERMS[language])
    negative = sum(normalized_text.count(term) for term in NEGATIVE_TERMS[language])
    if positive == negative:
        return "neutral"
    return "positive" if positive > negative else "negative"


def clickbait_index(text: str, language: str) -> float:
    terms = CLICKBAIT_TERMS.get(language, CLICKBAIT_TERMS["en"])
    normalized_text = text.casefold()
    matches = sum(normalized_text.count(term.casefold()) for term in terms)
    exclamations = min(text.count("!"), 5)
    return round(min(100.0, matches * 30 + exclamations * 5), 2)


def find_flagged_sentences(text: str, language: str) -> list[dict]:
    lang = language if language in CLICKBAIT_TERMS else "en"
    terms_by_reason = {
        "clickbait wording": CLICKBAIT_TERMS[lang],
        "absolute claim wording": ABSOLUTE_TERMS[lang],
        "emotionally loaded wording": EMOTIVE_TERMS[lang],
    }
    flagged = []
    for sentence in re.split(r"(?<=[.!?؟۔])\s+|\n+", text.strip()):
        sentence = sentence.strip()
        if not sentence:
            continue
        normalized_sentence = sentence.casefold()
        reasons = [
            reason
            for reason, terms in terms_by_reason.items()
            if any(term.casefold() in normalized_sentence for term in terms)
        ]
        if reasons:
            flagged.append(
                {
                    "sentence": sentence,
                    "severity": "high" if len(reasons) > 1 else "medium",
                    "reasons": reasons,
                }
            )
        if len(flagged) == 8:
            break
    return flagged


def _lime_token_attributions(
    text: str,
    language: str,
    score_fn: Callable[[str], float] | None,
) -> list[TokenAttribution]:
    """Compute local perturbation weights (masking top words to measure XLM-R score shift)."""
    snippet = text.strip()[:700]
    words = re.findall(r"[\w\u0600-\u06FF'-]{3,}", snippet)
    # Deduplicate preserving order while skipping very common short stopwords
    stopwords = {"the", "and", "that", "this", "with", "for", "from", "are", "was", "have", "hai", "hain", "aur"}
    candidates: list[str] = []
    seen: set[str] = set()
    for w in words:
        lw = w.casefold()
        if lw in stopwords or lw in seen:
            continue
        seen.add(lw)
        candidates.append(w)
        if len(candidates) >= 12:
            break

    attributions: list[TokenAttribution] = []
    lang = language if language in CLICKBAIT_TERMS else "en"
    lexicon_suspicious = set(
        t.casefold()
        for t in CLICKBAIT_TERMS[lang] + ABSOLUTE_TERMS[lang] + EMOTIVE_TERMS[lang]
    )

    if score_fn is not None and candidates:
        try:
            baseline_prob = score_fn(snippet)
            for token in candidates[:10]:
                masked = re.sub(rf"\b{re.escape(token)}\b", "[UNK]", snippet, count=2)
                if masked == snippet:
                    masked = snippet.replace(token, "", 1)
                perturbed_prob = score_fn(masked)
                # Positive delta => removing token raised REAL prob => token pushed toward FAKE
                delta = round((perturbed_prob - baseline_prob) * 100, 2)
                if abs(delta) >= 0.4 or token.casefold() in lexicon_suspicious:
                    impact: Literal["fake_indicator", "credible_indicator"] = (
                        "fake_indicator" if (delta > 0 or token.casefold() in lexicon_suspicious) else "credible_indicator"
                    )
                    attributions.append(
                        TokenAttribution(
                            token=token,
                            weight=round(abs(delta) + (5.0 if token.casefold() in lexicon_suspicious else 0.0), 2),
                            impact=impact,
                            reason=(
                                "Sensational/heuristic cue & classifier sensitivity"
                                if token.casefold() in lexicon_suspicious
                                else "Classifier perturbation shift"
                            ),
                        )
                    )
        except Exception:
            pass

    # Ensure heuristic terms found in text are always surfaced even if perturbation was subtle
    existing_lower = {item.token.casefold() for item in attributions}
    lower_text = text.casefold()
    for label, terms in (
        ("Clickbait cue", CLICKBAIT_TERMS[lang]),
        ("Absolute claim cue", ABSOLUTE_TERMS[lang]),
        ("Emotive language cue", EMOTIVE_TERMS[lang]),
    ):
        for term in terms:
            if term.casefold() in lower_text and term.casefold() not in existing_lower:
                attributions.append(
                    TokenAttribution(
                        token=term,
                        weight=12.0,
                        impact="fake_indicator",
                        reason=label,
                    )
                )
                existing_lower.add(term.casefold())

    attributions.sort(key=lambda item: item.weight, reverse=True)
    return attributions[:8]


def _generate_llm_xai_summary(
    *,
    verdict: str,
    score: float,
    language: str,
    tokens: list[TokenAttribution],
    rag_verdict: str,
    rag_explanation: str,
    forensic_notes: list[str],
) -> str | None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    lang_map = {
        "en": "English",
        "ur": "Urdu",
        "ps": "Pashto",
        "roman": "Roman Urdu",
    }
    prompt = (
        f"Write a concise 2-3 sentence Explainable AI (XAI) summary in {lang_map.get(language, 'English')} "
        "explaining why the system produced this credibility assessment. Reference key influential words, "
        "live RAG evidence status, and any image/video forensic signals. Keep it factual and balanced."
    )
    payload = {
        "verdict": verdict,
        "authenticity_score": score,
        "influential_tokens": [t.token for t in tokens[:5]],
        "rag_verdict": rag_verdict,
        "rag_explanation": rag_explanation,
        "forensic_notes": forensic_notes[:3],
    }
    try:
        content = generate([{"text": json.dumps(payload, ensure_ascii=False)}], system=prompt, timeout=12)
        return content.strip() if isinstance(content, str) and content.strip() else None
    except Exception:
        return None


def explain_prediction(
    *,
    text: str,
    language: str,
    verdict: str,
    score: float,
    score_fn: Callable[[str], float] | None = None,
    rag_verdict: str = "UNVERIFIED",
    rag_explanation: str = "",
    forensic_notes: list[str] | None = None,
    use_llm_summary: bool = True,
) -> XAIExplanation:
    """Produce LIME-perturbation token highlights and a multilingual XAI explanation."""
    tokens = _lime_token_attributions(text, language, score_fn)
    notes = forensic_notes or []

    summary: str | None = None
    if use_llm_summary:
        summary = _generate_llm_xai_summary(
            verdict=verdict,
            score=score,
            language=language,
            tokens=tokens,
            rag_verdict=rag_verdict,
            rag_explanation=rag_explanation,
            forensic_notes=notes,
        )

    if not summary:
        token_list = ", ".join(t.token for t in tokens[:4]) or "overall phrasing"
        if language == "ur":
            summary = (
                f"ماڈل نے متن کا جائزہ لے کر {score:.1f}% ساکھ کا اشارہ دیا۔ "
                f"اہم الفاظ ({token_list}) اور لائیو فیکٹ چیک ({rag_verdict}) اس نتیجے میں شامل ہیں۔"
            )
        elif language == "ps":
            summary = (
                f"ماډل متن وڅېړه او {score:.1f}% د اعتبار نښه یې ورکړه. "
                f"مهم توري ({token_list}) او ژوندۍ پلټنه ({rag_verdict}) په دې پایله کې ونډه لري."
            )
        elif language == "roman":
            summary = (
                f"Model ne text ka tajziya karke {score:.1f}% credibility signal diya hai. "
                f"Aham alfaz ({token_list}) aur live RAG check ({rag_verdict}) is nateeje ki buniyad hain."
            )
        else:
            summary = (
                f"The multimodal pipeline assigned a {score:.1f}% authenticity signal ({verdict}). "
                f"Key influential tokens ({token_list}) and live RAG verification ({rag_verdict}) contributed to this assessment."
            )

    return XAIExplanation(
        highlighted_tokens=tokens,
        summary=summary,
        method="LIME-perturbation + multilingual lexical XAI",
    )
