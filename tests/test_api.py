"""API contract tests (T3.1-T3.4). No network: LLM and knowledge base are fakes."""

import pytest

from app.config import settings
from app.knowledge import DOCUMENTS
from app.llm import LLMUnavailable
from app.prompts import REFUSAL_MESSAGE, REFUSED_TOKEN

QUESTION = "What services does BEON.tech offer?"
# Plain values: asserting on `settings.x` makes pytest print every setting, API key included.
TOP_K = settings.top_k
MAX_DISTANCE = settings.max_distance
REFUSAL_BODY = {"answer": REFUSAL_MESSAGE, "refused": True, "sources": []}
UNAVAILABLE_BODY = {"detail": "The model is unavailable, try again later"}


# T3.1 type validation
@pytest.mark.parametrize(
    "body",
    [
        {"question": ""},
        {"question": "   "},
        {"question": " \n\t "},
        {},
        {"question": None},
        {"question": 123},
        {"question": ["What is BEON.tech?"]},
        {"question": "a" * 2001},
    ],
    ids=["empty", "spaces", "whitespace", "missing", "null", "int", "list", "too-long"],
)
def test_invalid_question_is_422(client, fake_llm, fake_knowledge, body):
    response = client.post("/ask", json=body)

    assert response.status_code == 422
    assert "detail" in response.json()
    assert fake_llm.calls == []
    assert fake_knowledge.calls == []


@pytest.mark.parametrize(
    "question", ["a" * 2000, "  " + "a" * 2000 + "  "], ids=["max", "max-with-padding"]
)
def test_length_limit_applies_after_trimming(client, question):
    assert client.post("/ask", json={"question": question}).status_code == 200


# T3.2 answered contract
def test_answered_response(client, fake_llm, fake_knowledge):
    response = client.post("/ask", json={"question": f"  {QUESTION}  "})

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"answer", "refused", "sources"}
    assert body["refused"] is False
    assert body["answer"] == fake_llm.reply
    assert body["sources"] == [hit.id for hit in fake_knowledge.hits]
    assert set(body["sources"]) <= set(DOCUMENTS)
    expected_call = (QUESTION, TOP_K, MAX_DISTANCE)
    assert fake_knowledge.calls == [expected_call]
    assert len(fake_llm.calls) == 1
    assert fake_llm.calls[0][1] == QUESTION


# T3.3 refusals
def test_no_hits_is_refused_without_llm(client, fake_llm, fake_knowledge):
    fake_knowledge.hits = []

    response = client.post("/ask", json={"question": "What is the weather in Lima?"})

    assert response.status_code == 200
    assert response.json() == REFUSAL_BODY
    assert fake_llm.calls == []


def test_llm_refusal_token_is_refused(client, fake_llm):
    fake_llm.reply = REFUSED_TOKEN

    response = client.post("/ask", json={"question": QUESTION})

    assert response.status_code == 200
    assert response.json() == REFUSAL_BODY
    assert len(fake_llm.calls) == 1


# T3.4 provider down
def test_provider_down_is_503_without_leaking(client, fake_llm):
    fake_llm.error = LLMUnavailable("secret provider message: invalid key sk-123")

    response = client.post("/ask", json={"question": QUESTION})

    assert response.status_code == 503
    assert response.json() == UNAVAILABLE_BODY
    assert "secret" not in response.text
    assert "Traceback" not in response.text


def test_health_stays_up_without_dependencies(client, fake_llm, fake_knowledge):
    fake_llm.error = LLMUnavailable("down")

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert fake_llm.calls == []
    assert fake_knowledge.calls == []
