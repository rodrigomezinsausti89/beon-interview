"""Knowledge base: the BEON.tech documents indexed in Chroma with cosine distance."""

import re
from dataclasses import dataclass

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

DOCUMENTS: dict[str, str] = {
    "mission": (
        "BEON.tech mission is to place the brightest tech talent in the most "
        "disruptive and innovative U.S. companies."
    ),
    "services": (
        "BEON.tech offer IT staff augmentation services for every modern tech need, "
        "from backend and frontend to AI, machine learning, DevOps and QA."
    ),
    "culture": (
        "At BEON.tech, building software means far more than just filling roles — it's "
        "about creating strong relationships, empowering careers and helping people "
        "grow."
    ),
}


COMPANY = "BEON.tech"
_POSSESSIVE = re.compile(r"\b(?:their|theirs)\b", re.IGNORECASE)
_PRONOUN = re.compile(r"\b(?:they|them)\b", re.IGNORECASE)


def resolve_references(query: str) -> str:
    """Rewrite third-person plural pronouns as BEON.tech: questions are single-turn."""
    query = _POSSESSIVE.sub(f"{COMPANY}'s", query)
    return _PRONOUN.sub(COMPANY, query)


@dataclass(frozen=True)
class Hit:
    id: str
    text: str
    distance: float  # cosine distance = 1 - cosine similarity, range [0, 2]


class KnowledgeBase:
    def __init__(
        self, client: "chromadb.ClientAPI | None" = None, collection: str = "beon"
    ) -> None:
        client = client if client is not None else chromadb.EphemeralClient()
        self._embedding_function = DefaultEmbeddingFunction()
        self._collection = client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine"},
            embedding_function=self._embedding_function,
        )
        self._collection.upsert(
            ids=list(DOCUMENTS), documents=list(DOCUMENTS.values())
        )

    def search(self, query: str, top_k: int, max_distance: float) -> list[Hit]:
        """Return up to top_k documents within max_distance, closest first."""
        if not query.strip():
            return []
        n_results = min(top_k, self._collection.count())
        if n_results < 1:
            return []
        result = self._collection.query(
            query_texts=[resolve_references(query)],
            n_results=n_results,
            include=["documents", "distances"],
        )
        hits = [
            Hit(id=doc_id, text=text, distance=float(distance))
            for doc_id, text, distance in zip(
                result["ids"][0], result["documents"][0], result["distances"][0]
            )
            if distance <= max_distance
        ]
        return sorted(hits, key=lambda hit: hit.distance)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts with the same model used for the index."""
        if not texts:
            return []
        return [
            [float(value) for value in vector]
            for vector in self._embedding_function(texts)
        ]
