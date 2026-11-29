from __future__ import annotations

import os
import threading

MODEL_ID = "gemini-3.5-flash-lite"

_model = None
_model_lock = threading.Lock()


def _build_model():
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=MODEL_ID,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.0,
        max_output_tokens=24,
    )


def consult_llm(prompt: str) -> str | None:
    global _model
    try:
        with _model_lock:
            if _model is None:
                _model = _build_model()
            llm = _model
        from langchain_core.messages import HumanMessage

        result = llm._generate([HumanMessage(content=prompt[:1200])])
        return result.generations[0][0].text
    except Exception:
        return None
