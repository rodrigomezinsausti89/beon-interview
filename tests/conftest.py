"""Shared fakes and fixtures. App modules are imported inside fixtures on purpose."""

import pytest
from fastapi.testclient import TestClient

DISTANCES = pytest.StashKey[list]()


class FakeLLM:
    """Scripted LLM: returns `reply`, or raises `error` when set."""

    def __init__(self):
        self.reply = "BEON.tech offers IT staff augmentation."
        self.error: Exception | None = None
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if self.error:
            raise self.error
        return self.reply


class FakeKnowledge:
    """Scripted retrieval: always returns `hits`."""

    def __init__(self, hits):
        self.hits = hits
        self.calls: list[tuple[str, int, float]] = []

    def search(self, query: str, top_k: int, max_distance: float):
        self.calls.append((query, top_k, max_distance))
        return list(self.hits)


@pytest.fixture
def hits():
    from app.knowledge import DOCUMENTS, Hit

    return [
        Hit(id="services", text=DOCUMENTS["services"], distance=0.2),
        Hit(id="mission", text=DOCUMENTS["mission"], distance=0.4),
    ]


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def fake_knowledge(hits):
    return FakeKnowledge(hits)


@pytest.fixture
def client(fake_llm, fake_knowledge):
    from app.main import app, get_knowledge, get_llm

    app.dependency_overrides[get_llm] = lambda: fake_llm
    app.dependency_overrides[get_knowledge] = lambda: fake_knowledge
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


@pytest.fixture(scope="session")
def knowledge_base():
    from app.knowledge import KnowledgeBase

    return KnowledgeBase()


@pytest.fixture
def record_distance(request):
    """Collect eval distances so they are printed in the terminal summary."""
    rows = request.config.stash.setdefault(DISTANCES, [])

    def record(group: str, query: str, distance: float):
        rows.append((group, distance, query))

    return record


def pytest_terminal_summary(terminalreporter, config):
    rows = config.stash.get(DISTANCES, [])
    if not rows:
        return
    terminalreporter.section("cosine distances")
    for group, distance, query in sorted(rows):
        terminalreporter.write_line(f"{group:<22} {distance:.4f}  {query}")
