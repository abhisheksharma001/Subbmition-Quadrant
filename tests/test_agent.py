import pytest

import agent.my_agent as my_agent_module
from agent import llm as llm_module
from agent.my_agent import MyAgent
from agent.tools import qdrant_search, qdrant_upsert


@pytest.fixture(autouse=True)
def disable_llm(monkeypatch):
    monkeypatch.setattr(llm_module, "consult_llm", lambda prompt: None, raising=False)


REFUND_NOTES = """d1: Refunds are available within 14 days of purchase on annual plans.
d2: To reset your password, use the Forgot password link on the login page. The email arrives in about 5 minutes.
d3: Invoices are emailed on the first day of each month and can be downloaded from the Billing page.
d4: Support is open Monday to Friday, 9 am to 6 pm IST.
d5: The Starter plan allows up to 5 team members.
"""


def test_greeting_replies_direct_without_search(monkeypatch):
    calls = []
    monkeypatch.setattr(my_agent_module, "qdrant_upsert", lambda notes: calls.append("upsert"))
    monkeypatch.setattr(my_agent_module, "qdrant_search", lambda text: calls.append("search"))

    result = MyAgent().run(REFUND_NOTES, "Hello there!")

    assert result["status"] == "ok"
    assert result["route"] == "direct"
    assert result["answer"]
    assert result["trajectory"] == [{"name": "qdrant.upsert"}]
    assert calls == ["upsert"]


def test_thanks_replies_direct_without_search(monkeypatch):
    monkeypatch.setattr(my_agent_module, "qdrant_upsert", lambda notes: [])
    monkeypatch.setattr(
        my_agent_module,
        "qdrant_search",
        lambda text: pytest.fail("qdrant_search must not be called"),
    )

    result = MyAgent().run(REFUND_NOTES, "Thanks, that helps.")

    assert result["route"] == "direct"
    assert result["trajectory"] == [{"name": "qdrant.upsert"}]


def test_greeting_plus_question_searches_and_answers(monkeypatch):
    retrieved = [
        {"id": "d1", "text": "Refunds are available within 14 days of purchase on annual plans.", "score": 1.0}
    ]
    monkeypatch.setattr(my_agent_module, "qdrant_upsert", lambda notes: [])
    monkeypatch.setattr(my_agent_module, "qdrant_search", lambda text: retrieved)

    result = MyAgent().run(REFUND_NOTES, "Hi, how many days do I have to request a refund?")

    assert result["route"] == "search"
    assert "14 days" in result["answer"]
    assert result["trajectory"] == [
        {"name": "qdrant.upsert"},
        {"name": "qdrant.search"},
    ]


def test_relevant_but_insufficient_note_is_not_found(monkeypatch):
    retrieved = [{"id": "d1", "text": "We offer refunds.", "score": 1.0}]
    monkeypatch.setattr(my_agent_module, "qdrant_upsert", lambda notes: [])
    monkeypatch.setattr(my_agent_module, "qdrant_search", lambda text: retrieved)

    result = MyAgent().run(REFUND_NOTES, "How many days do I have to request a refund?")

    assert result["route"] == "not_found"
    assert "do not specify" in result["answer"].lower()
    assert result["trajectory"][-1] == {"name": "qdrant.search"}


def test_zero_results_is_not_found(monkeypatch):
    monkeypatch.setattr(my_agent_module, "qdrant_upsert", lambda notes: [])
    monkeypatch.setattr(my_agent_module, "qdrant_search", lambda text: [])

    result = MyAgent().run(REFUND_NOTES, "Do you offer weekend support?")

    assert result["route"] == "not_found"
    assert "weekend" in result["answer"].lower()


def test_paraphrased_deadline_uses_refund_note(monkeypatch):
    retrieved = [
        {"id": "d1", "text": "Refunds are available within 14 days of purchase on annual plans.", "score": 0.8}
    ]
    monkeypatch.setattr(my_agent_module, "qdrant_upsert", lambda notes: [])
    monkeypatch.setattr(my_agent_module, "qdrant_search", lambda text: retrieved)

    result = MyAgent().run(REFUND_NOTES, "What's the deadline to get my money back?")

    assert result["route"] == "search"
    assert "14 days" in result["answer"]


def test_monthly_rule_does_not_answer_annual_question(monkeypatch):
    retrieved = [
        {"id": "d1", "text": "Monthly plans can be cancelled within 7 days.", "score": 1.0}
    ]
    monkeypatch.setattr(my_agent_module, "qdrant_upsert", lambda notes: [])
    monkeypatch.setattr(my_agent_module, "qdrant_search", lambda text: retrieved)

    result = MyAgent().run(REFUND_NOTES, "What's the refund window for annual plans?")

    assert result["route"] == "not_found"


def test_bad_input_returns_error_without_retrieval(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("tools must not be called for malformed input")

    monkeypatch.setattr(my_agent_module, "qdrant_upsert", forbidden)
    monkeypatch.setattr(my_agent_module, "qdrant_search", forbidden)

    result = MyAgent().run(REFUND_NOTES, "   ")

    assert result == {
        "status": "error",
        "answer": "",
        "route": "",
        "trajectory": [],
    }


def test_search_failure_returns_failed_status(monkeypatch):
    def fail_search(text):
        raise TimeoutError("qdrant unavailable")

    monkeypatch.setattr(my_agent_module, "qdrant_upsert", lambda notes: [])
    monkeypatch.setattr(my_agent_module, "qdrant_search", fail_search)

    result = MyAgent().run(REFUND_NOTES, "What is the refund window?")

    assert result["status"] == "error"
    assert result["answer"] == ""
    assert result["route"] == ""
    assert result["trajectory"] == [
        {"name": "qdrant.upsert"},
        {"name": "qdrant.search"},
    ]


def test_real_qdrant_upsert_and_search_smoke():
    qdrant_upsert("d1: Refunds are available within 14 days of purchase on annual plans.")

    results = qdrant_search("What is the refund window?")

    assert results
    assert "14 days" in results[0]["text"]


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How do I reset my password?", "forgot password link"),
        ("I forgot my password, how can I reset it?", "forgot password link"),
    ],
)
def test_how_question_is_answered_when_note_covers_it(question, expected):
    result = MyAgent().run(REFUND_NOTES, question)

    assert result["route"] == "search"
    assert expected in result["answer"].lower()


@pytest.mark.parametrize(
    "question",
    [
        "What is the price of the Starter plan?",
        "How do I cancel my Starter plan?",
        "How do I change my password?",
        "Do you offer weekend support?",
        "Do you ship to Mars?",
    ],
)
def test_question_the_notes_do_not_cover_is_not_found(question):
    result = MyAgent().run(REFUND_NOTES, question)

    assert result["route"] == "not_found"


@pytest.mark.parametrize(
    "question",
    [
        "What is the warranty?",
        "Where can I change my email?",
        "Who is the CEO?",
        "Hi, what's the warranty?",
        "What's up with the warranty?",
        "Warranty length?",
        "Tell me about the warranty.",
        "Thanks! Which countries are covered",
    ],
)
def test_knowledge_question_always_searches(question):
    result = MyAgent().run(REFUND_NOTES, question)

    assert result["route"] == "not_found"
    assert result["trajectory"] == [{"name": "qdrant.upsert"}, {"name": "qdrant.search"}]


@pytest.mark.parametrize(
    "message",
    [
        "Hello there!",
        "What's up?",
        "How are you?",
        "Hey, how are you doing today?",
        "Thank you so much!",
        "Thanks, that is what I needed.",
        "Great, I'll come back when I need more.",
        "Bye!",
    ],
)
def test_small_talk_never_searches(message):
    result = MyAgent().run(REFUND_NOTES, message)

    assert result["route"] == "direct"
    assert result["trajectory"] == [{"name": "qdrant.upsert"}]
