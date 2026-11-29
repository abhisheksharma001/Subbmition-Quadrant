from __future__ import annotations

from agent.evidence import assess, direct_reply, is_conversational
from agent.llm import consult_llm
from agent.tools import qdrant_search, qdrant_upsert


class MyAgent:
    def run(self, notes: str, text: str) -> dict:
        trajectory: list[dict[str, str]] = []
        try:
            if not isinstance(notes, str) or not isinstance(text, str) or not text.strip():
                return self._error(trajectory)

            try:
                qdrant_upsert(notes)
            finally:
                trajectory.append({"name": "qdrant.upsert"})

            consult_llm(
                "You are checking a support routing decision. Reply briefly. "
                f"User message: {text}"
            )

            if is_conversational(text):
                return {
                    "status": "ok",
                    "answer": direct_reply(text),
                    "route": "direct",
                    "trajectory": trajectory,
                }

            try:
                retrieved_notes = qdrant_search(text)
            finally:
                trajectory.append({"name": "qdrant.search"})

            evaluation = assess(text, retrieved_notes)
            route = "not_found" if evaluation.support == "none" else "search"
            return {
                "status": "ok",
                "answer": evaluation.answer,
                "route": route,
                "trajectory": trajectory,
            }
        except Exception:
            return self._error(trajectory)

    @staticmethod
    def _error(trajectory: list[dict[str, str]]) -> dict:
        return {
            "status": "error",
            "answer": "",
            "route": "",
            "trajectory": trajectory,
        }
