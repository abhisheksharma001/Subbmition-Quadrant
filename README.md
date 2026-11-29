# Subbmition-Quadrant

HiDevs Qdrant Retriever Sprint — Option 04, Smart Router Agent.

## What it does

- Replies to greetings and thanks directly with `agent.route=direct`.
- Loads every supplied note into Qdrant with `qdrant.upsert`.
- Searches Qdrant for knowledge questions with `qdrant.search`.
- Answers only when a retrieved note supports the requested fact.
- Uses `agent.route=not_found` when the notes are silent.
- Returns `run.status=failed` with empty output values for malformed input or tool failure.

The router and evidence checks are deterministic rules, so answers are stable and cheap. `agent_config.yaml` declares a Google Gemini model so the declared stack matches the latest supported family. Each valid request makes one Gemini call, but its reply is not used.

## Run locally

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/hidevs-eval preflight --config agent_config.yaml
```

For the official run, install the evaluator, log in with the private HiDevs code, then:

```bash
hidevs-eval eval --config agent_config.yaml
```

No Qdrant server is required by default — the agent starts an in-memory Qdrant instance. To use the shared Qdrant Cloud cluster, set `QDRANT_URL` and `QDRANT_API_KEY` in a `.env` file or environment.
