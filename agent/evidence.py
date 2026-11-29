from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from agent.tools import VECTOR_STOPWORDS, canonical_tokens, topic_groups

QUESTION_WORDS = {"what", "how", "when", "where", "why", "which", "who", "whose", "whom"}
AUXILIARY_WORDS = {"do", "does", "did", "can", "could", "is", "are", "was", "were", "has", "have"}
KNOWLEDGE_TERMS = {
    "refund",
    "return",
    "money",
    "policy",
    "support",
    "plan",
    "price",
    "cost",
    "fee",
    "invoice",
    "billing",
    "password",
    "shipping",
    "deadline",
    "window",
    "days",
    "hours",
    "team",
    "member",
    "availability",
}
SMALL_TALK = re.compile(
    r"\b(hi|hello|hey|thanks|thank you|bye|good morning|good afternoon|good evening|"
    r"how are you|how do you do|what'?s up|what is up|how'?s it going)\b",
    re.IGNORECASE,
)
SMALL_TALK_FILLER = {"doing", "today", "there", "so", "much", "very", "you", "again"}
CLAUSE_OPENS_AS_QUESTION = re.compile(
    r"(?:^|[.,;:!?])\s*(?:"
    + "|".join(sorted(QUESTION_WORDS | AUXILIARY_WORDS))
    + r")\b"
)
REQUEST = re.compile(r"\b(tell me|explain|describe|show me|want to know|need to know)\b")


@dataclass(frozen=True)
class EvidenceAssessment:
    answer: str
    support: str


def is_conversational(text: str) -> bool:
    normalized = " ".join(text.lower().split())
    if not normalized:
        return False
    tokens = set(canonical_tokens(normalized))
    if tokens & KNOWLEDGE_TERMS:
        return False
    if re.search(r"\bhow\s+(many|much|long|often)\b", normalized):
        return False
    rest = SMALL_TALK.sub(" ", normalized.replace("\u2019", "'")).strip()
    if not set(re.findall(r"[a-z0-9]+", rest)) - SMALL_TALK_FILLER:
        return True
    if "?" in rest or CLAUSE_OPENS_AS_QUESTION.search(rest) or REQUEST.search(rest):
        return False
    if re.search(r"\b(what|when|where|why|which|who|whose|whom)\b", normalized):
        return True
    if re.search(r"\b(do|does|did|can|could|is|are|was|were|has|have)\b", normalized):
        return False
    return True


def direct_reply(text: str) -> str:
    normalized = text.lower()
    if "thank" in normalized:
        return "You're welcome!"
    if re.search(r"\b(bye|goodbye)\b", normalized):
        return "Goodbye!"
    return "Hello! How can I help?"


def _number_answer(note_text: str) -> str | None:
    match = re.search(
        r"\b(?:up to|a maximum of|allows?|limit(?:ed)? to)?\s*(\d+(?:\.\d+)?)\s+"
        r"(team members|members|users|seats|days|hours|minutes|weeks|months|%\b)?",
        note_text,
        re.IGNORECASE,
    )
    if not match:
        return None
    value = match.group(1).strip()
    unit = (match.group(2) or "").strip()
    return f"{value} {unit}".strip()


def _duration_answer(note_text: str) -> str | None:
    patterns = [
        r"\bwithin\s+([^.;]+?(?:days?|hours?|minutes?|weeks?|months?))\b",
        r"\bfor\s+([^.;]+?(?:days?|hours?|minutes?|weeks?|months?))\b",
        r"\bup to\s+([^.;]+?(?:days?|hours?|minutes?|weeks?|months?))\b",
        r"\b(\d+(?:\.\d+)?\s+(?:days?|hours?|minutes?|weeks?|months?))\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, note_text, re.IGNORECASE)
        if match:
            return " ".join(match.group(1).split())
    return None


def _scope_tokens(tokens: set[str]) -> set[str]:
    return {token for token in tokens if token in {"annual", "monthly", "starter", "weekend"}}


def _note_score(question: str, note: dict[str, Any]) -> float:
    question_tokens = set(canonical_tokens(question))
    note_tokens = set(canonical_tokens(str(note.get("text") or "")))
    groups = topic_groups(list(question_tokens)) & topic_groups(list(note_tokens))
    score = float(note.get("score") or 0.0) + len(groups) * 2.0
    score += len(question_tokens & note_tokens) * 0.35

    question_scope = _scope_tokens(question_tokens)
    note_scope = _scope_tokens(note_tokens)
    if question_scope:
        if question_scope & note_scope:
            score += 2.5
        elif note_scope:
            score -= 4.0
    if "weekend" in question_tokens and "weekend" not in note_tokens:
        score -= 3.0
    return score


def _supported_answer(question: str, note_text: str) -> str | None:
    tokens = set(canonical_tokens(question))
    if tokens & {"many", "much", "number"}:
        answer = _number_answer(note_text)
        if answer:
            return f"the limit is {answer}"
    if tokens & {"window", "deadline", "days", "long", "when"}:
        answer = _duration_answer(note_text)
        if answer:
            return f"the deadline is {answer}"
    return None


def _missing_answer(question: str) -> str:
    tokens = set(canonical_tokens(question))
    if {"weekend", "support"} <= tokens:
        return "The available notes do not specify weekend support."
    if tokens & {"refund", "money", "return"} and tokens & {"window", "deadline", "days", "long"}:
        return "The available notes do not specify the refund deadline."
    if tokens & {"team", "member", "user", "seat"}:
        return "The available notes do not specify the team-member limit."
    if tokens & {"invoice", "bill", "billing"}:
        return "The available notes do not specify the invoice details."
    if tokens & {"password", "reset", "forgot"}:
        return "The available notes do not specify the password-reset details."
    if tokens & {"ship", "shipping", "delivery", "deliver"}:
        return "The available notes do not specify shipping for that location."
    return "The available notes do not specify that."


def _starts_with_question_word(question: str) -> bool:
    for word in re.findall(r"[a-z]+", question.lower()):
        if word in QUESTION_WORDS:
            return True
        if word in AUXILIARY_WORDS:
            return False
    return False


def _note_covers_question(question: str, note_text: str) -> bool:
    asked = set(canonical_tokens(question)) - VECTOR_STOPWORDS
    return asked <= set(canonical_tokens(note_text))


def assess(question: str, notes: list[dict[str, Any]]) -> EvidenceAssessment:
    if not notes:
        return EvidenceAssessment(
            answer=_missing_answer(question),
            support="none",
        )

    ranked = sorted(notes, key=lambda note: _note_score(question, note), reverse=True)
    best = ranked[0]
    best_text = str(best.get("text") or "")
    question_tokens = set(canonical_tokens(question))
    shared_groups = topic_groups(list(question_tokens)) & topic_groups(list(canonical_tokens(best_text)))
    best_score = _note_score(question, best)

    if not shared_groups or best_score < 1.0:
        return EvidenceAssessment(
            answer=_missing_answer(question),
            support="none",
        )

    explicit_answer = _supported_answer(question, best_text)
    requested_specific_fact = bool(
        question_tokens & {"many", "much", "number", "window", "deadline", "days", "long", "when"}
    )
    if requested_specific_fact and not explicit_answer:
        return EvidenceAssessment(
            answer=_missing_answer(question),
            support="none",
        )
    if explicit_answer:
        return EvidenceAssessment(
            answer=f"According to the notes, {explicit_answer}.",
            support="full",
        )

    yes_no_question = bool(
        re.search(r"\b(do|does|did|can|could|is|are|was|were|has|have)\b", question.lower())
    )
    if yes_no_question:
        if _starts_with_question_word(question) and _note_covers_question(question, best_text):
            claim = " ".join(best_text.split())
            return EvidenceAssessment(
                answer=f"According to the notes, {claim[0].lower() + claim[1:]}",
                support="full",
            )
        lowered = best_text.lower()
        direct_yes = re.search(r"\b(yes|we do|we offer|we ship|available)\b", lowered)
        direct_no = re.search(r"\b(no|not available|do not|don't|only)\b", lowered)
        subject_overlap = bool(question_tokens & set(canonical_tokens(best_text)))
        if subject_overlap and (direct_yes or direct_no):
            claim = " ".join(best_text.split())
            return EvidenceAssessment(
                answer=f"According to the notes, {claim[0].lower() + claim[1:]}.",
                support="full",
            )
        return EvidenceAssessment(
            answer="The available notes do not specify that.",
            support="none",
        )

    claim = " ".join(best_text.split())
    return EvidenceAssessment(
        answer=f"According to the notes, {claim[0].lower() + claim[1:]}.",
        support="full",
    )
