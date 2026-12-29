"""Live answer eval against the real provider (T3.8). Run with: pytest -m live"""

import math

import pytest
from fastapi.testclient import TestClient

from app.config import settings

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        settings.llm_api_key.strip() in ("", "your-key-here"),
        reason="LLM_API_KEY is empty or a placeholder",
    ),
]


def cosine_distance(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return float(1 - dot / (math.hypot(*a) * math.hypot(*b)))


@pytest.mark.parametrize(
    "question",
    [
        "What is BEON.tech's mission?",
        "What services does BEON.tech offer?",
        "What is the culture like at BEON.tech?",
    ],
)
def test_answer_is_close_to_its_top_source(knowledge_base, record_distance, question):
    from app.knowledge import DOCUMENTS
    from app.main import app, get_knowledge

    app.dependency_overrides[get_knowledge] = lambda: knowledge_base
    try:
        response = TestClient(app).post("/ask", json={"question": question})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False

    answer, source = knowledge_base.embed([body["answer"], DOCUMENTS[body["sources"][0]]])
    distance = cosine_distance(answer, source)
    record_distance("live answer", question, distance)

    max_distance = settings.max_distance  # keeps the API key out of failure output
    assert distance <= max_distance
