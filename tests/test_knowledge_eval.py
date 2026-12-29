"""Retrieval evals with the real KnowledgeBase and local embeddings (T3.6, T3.7).

Distances are printed in the "cosine distances" section of the pytest summary.
"""

import pytest

from app.config import settings

MAX_COSINE_DISTANCE = 2.0  # no threshold: used to measure the best distance
# Plain values: asserting on `settings.x` makes pytest print every setting, API key included.
TOP_K = settings.top_k
MAX_DISTANCE = settings.max_distance

ON_TOPIC = [
    ("What is BEON.tech's mission?", "mission"),
    ("What services does BEON.tech offer?", "services"),
    ("Does BEON.tech offer IT staff augmentation for AI and DevOps?", "services"),
    ("What is the culture like at BEON.tech?", "culture"),
]
OFF_TOPIC = [
    "What is the weather like in Lima today?",
    "Give me a recipe for chocolate cake",
    "What is 17 multiplied by 23?",
]
# T3.7 false refusals: looser wording that must still find a document
REPHRASINGS = [
    "What is BEON trying to achieve?",
    "Can I hire backend engineers through BEON?",
    "How does BEON.tech treat its people?",
    "Which kind of U.S. firms get tech talent from BEON?",
    "Do they provide machine learning developers?",
]
# T3.7 false accepts: off-topic but sharing vocabulary with the documents
LOOKALIKES = [
    "Which tech company makes the iPhone?",
    "What is the stock price of the biggest tech company?",
    "How do I register a new company in Peru?",
    "What tech gadgets should I buy this year?",
    "Which company won the last Formula 1 championship?",
]


def best_hit(knowledge_base, query):
    return knowledge_base.search(query, TOP_K, MAX_COSINE_DISTANCE)[0]


@pytest.mark.parametrize("query,expected_id", ON_TOPIC)
def test_on_topic_is_within_threshold(knowledge_base, record_distance, query, expected_id):
    hit = best_hit(knowledge_base, query)
    record_distance("on-topic", query, hit.distance)

    assert hit.distance <= MAX_DISTANCE
    ids = [h.id for h in knowledge_base.search(query, TOP_K, MAX_DISTANCE)]
    assert expected_id in ids


@pytest.mark.parametrize("query", OFF_TOPIC)
def test_off_topic_is_beyond_threshold(knowledge_base, record_distance, query):
    record_distance("off-topic", query, best_hit(knowledge_base, query).distance)

    assert knowledge_base.search(query, TOP_K, MAX_DISTANCE) == []


@pytest.mark.parametrize("query", REPHRASINGS)
def test_rephrasing_is_not_falsely_refused(knowledge_base, record_distance, query):
    record_distance("on-topic rephrasing", query, best_hit(knowledge_base, query).distance)

    assert knowledge_base.search(query, TOP_K, MAX_DISTANCE)


@pytest.mark.parametrize("query", LOOKALIKES)
def test_lookalike_is_not_falsely_accepted(knowledge_base, record_distance, query):
    record_distance("off-topic lookalike", query, best_hit(knowledge_base, query).distance)

    assert knowledge_base.search(query, TOP_K, MAX_DISTANCE) == []


@pytest.mark.parametrize("query", ["", "   "])
def test_blank_query_returns_no_hits(knowledge_base, query):
    assert knowledge_base.search(query, TOP_K, MAX_COSINE_DISTANCE) == []
