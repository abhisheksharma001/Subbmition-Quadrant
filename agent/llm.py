from __future__ import annotations

import threading

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
_MAX_NEW_TOKENS = 24

_model = None
_model_lock = threading.Lock()


def _build_model():
    from langchain_community.chat_models import ChatHuggingFace
    from langchain_community.llms import HuggingFacePipeline
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
    hf_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=_MAX_NEW_TOKENS,
    )
    hf_llm = HuggingFacePipeline(pipeline=hf_pipeline)
    return ChatHuggingFace.model_construct(
        llm=hf_llm,
        model_id=MODEL_ID,
        tokenizer=tokenizer,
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
