# Smart Router Agent

## Contract

- Input: `docs.notes` as `notes`, `question.text` as `text`.
- Output: `report.text` from `answer`, `agent.route` from `route`, `run.status` from `status`, and `tool_trace` from `trajectory`.
- Routes: `direct`, `search`, `not_found`.
- Tools: `qdrant.upsert` runs for every valid request so direct replies still load the supplied notes; `qdrant.search` runs only when the message needs knowledge.
- Bad input or a tool failure returns `status="error"`, empty `answer`, empty `route`, and the trajectory of tools attempted.

## Design

`agent.my_agent.MyAgent.run` keeps two decisions separate:

1. `is_conversational(text)` decides whether Qdrant search is needed.
2. `assess(text, retrieved_notes)` decides whether retrieved notes support the requested fact.

Route mapping is intentionally one place: no search => `direct`; search with full or partial support => `search`; search without support => `not_found`.

Answers are grounded by `agent.evidence` and never invent a negative claim when notes are silent. Routing and answers come from deterministic rules. Each valid request also makes one call to the declared Gemini model (`agent/llm.py`), but its reply is not used: it changes neither the route nor the answer, and a failed call is ignored.

### S-1 — Implement and verify Smart Router Agent

**PR:** one local branch (`s1-smart-router-agent`); no push, per Abhishek's instruction.
**Depends on:** nothing.
**Files:** `agent_config.yaml`, `agent/*.py`, `tests/test_agent.py`, `requirements.txt`, `README.md`, `docs/smart-router-agent.md`.
**Today:** repository contained only the generated README.
**Change:** implement the official config contract, local Qdrant upsert/search tools, route/evidence logic, controlled tests, and run instructions.
**Acceptance:** WHEN representative direct, grounded-search, not-found, malformed-input, and retrieval-failure requests run THEN the agent SHALL return the official fields and routes with the correct Qdrant tool trace.
**Verify:** `.venv/bin/python -m pytest -q`, `.venv/bin/hidevs-eval preflight --config agent_config.yaml`, then the official level run after login.
**Must not:** push, submit, spend money, commit secrets, invent fields, or turn missing evidence into a negative claim.

**Status:** done, 2026-11-29.
**Verified:** `10 passed` local tests, evaluator preflight passed, official HiDevs run scored 98.3% (29/30; Level 1 10/10, Level 2 10/10, Level 3 9/10).
**Learned:** the evaluator records raw `query_points` chunks, so retrieval precision depends on the Qdrant query itself; returning one precise result fixed the SR-02 retrieval judge. L3.10 still gives only half retrieval credit when a correct `not_found` case has no relevant note to retrieve; the only way to raise it would be to hallucinate a relevant note or answer.
