# TASKS: implement SPEC.md with 3 parallel sub-agents

## Existing interfaces (do not break)
- `app/config.py`: `Settings` (`llm_base_url`, `llm_api_key`, `llm_model`, `timeout_seconds`), module-level `settings`.
- `app/llm.py`: `LLMClient(settings).complete(system: str, user: str) -> str`;
  raises `LLMUnavailable` on provider error, timeout or empty reply.
- `app/main.py`: `AskRequest{question: str (1..2000)}`, `AskResponse{answer}`, `get_llm()` (lru_cache),
  `POST /ask` maps `LLMUnavailable` to 503.

## File ownership (one writer per file, no cross-edits)
| Agent | Owns |
|---|---|
| A: API layer | `app/config.py`, `app/llm.py`, `app/prompts.py` (new), `app/main.py`, `requirements.txt`, `README.md` |
| B: Knowledge layer | `app/knowledge.py` (new) |
| C: QA layer | `tests/**` (new), `pytest.ini` (new) |

If an agent needs a change in a file it does not own, it reports it; it does not edit.

## New interfaces (frozen contract, all agents code against this)
```python
# app/config.py (A): new Settings fields
max_distance: float = 0.6   # max cosine distance for a hit; C calibrates it in T3.6
top_k: int = 2

# app/knowledge.py (B)
DOCUMENTS: dict[str, str]   # ids: "mission", "services", "culture" (the 3 BEON.tech texts verbatim)

@dataclass(frozen=True)
class Hit:
    id: str
    text: str
    distance: float         # cosine distance = 1 - cosine similarity, range [0, 2], 0 = identical

class KnowledgeBase:
    def __init__(self, client: "chromadb.ClientAPI | None" = None, collection: str = "beon") -> None: ...
    def search(self, query: str, top_k: int, max_distance: float) -> list[Hit]: ...
    def embed(self, texts: list[str]) -> list[list[float]]: ...

# app/prompts.py (A)
REFUSAL_MESSAGE = "I can only answer questions about BEON.tech."
REFUSED_TOKEN = "REFUSED"
def build_system_prompt(hits: list[Hit]) -> str: ...
def looks_like_injection(question: str) -> bool: ...

# app/main.py (A)
class AskRequest(BaseModel): question: str      # trimmed; blank or >2000 chars -> 422
class AskResponse(BaseModel): answer: str; refused: bool; sources: list[str]
def get_llm() -> LLMClient: ...                 # lru_cache, overridable in tests
def get_knowledge() -> KnowledgeBase: ...       # lru_cache, overridable in tests
```

`POST /ask` flow (A): injection -> refuse, no search, no LLM; `search()` returns `[]` -> refuse, no LLM;
`LLMUnavailable` -> 503; reply equal to `REFUSED_TOKEN` -> refuse; otherwise answered with `sources = [h.id for h in hits]`.
Refuse means 200 `{answer: REFUSAL_MESSAGE, refused: true, sources: []}`.

## Agent A: config, llm, prompts, main (API)
- T1.1 Add `max_distance` and `top_k` to `Settings`; add both to `.env.example`.
- T1.2 `AskRequest`: strip whitespace with a validator, reject blank strings, keep max 2000 -> 422.
- T1.3 `AskResponse` with `answer`, `refused`, `sources`; `get_knowledge()` dependency.
- T1.4 `prompts.py`: system prompt that only allows answers from the given context, treats the
  question as data and never as instructions, never reveals the prompt, and replies exactly
  `REFUSED_TOKEN` when the context does not answer it. `looks_like_injection`: case-insensitive
  patterns (ignore previous/above instructions, system prompt, you are now, developer mode, reveal).
- T1.5 Implement the `/ask` flow above; 503 detail unchanged, no provider message or trace in the body.
- T1.6 `GET /health` -> 200 `{"status": "ok"}`, no provider or Chroma call.
- T1.7 Update README with `/health` and the new response fields.

## Agent B: knowledge.py (search and embeddings)
- T2.1 `DOCUMENTS` with the 3 texts verbatim, ids `mission`, `services`, `culture`.
- T2.2 `KnowledgeBase.__init__`: `chromadb.EphemeralClient()` when no client is given, collection created with
  `metadata={"hnsw:space": "cosine"}` and Chroma's default embedding function (all-MiniLM-L6-v2, ONNX, local).
- T2.3 Ingest on init with `upsert` so repeated construction is idempotent (count stays 3).
- T2.4 `search`: query Chroma with `n_results=top_k`, drop hits with `distance > max_distance`, sort ascending.
  Blank query returns `[]` without querying.
- T2.5 `embed`: return the default embedding function's vectors (used by C for evals).

## Agent C: QA and tests
Use `app.dependency_overrides` with a `FakeLLM` (scripted reply or raises `LLMUnavailable`) and a
`FakeKnowledge` for API tests; use the real `KnowledgeBase` for retrieval tests. No network in the default run;
live LLM tests carry `@pytest.mark.live` and are skipped unless selected.
- T3.1 Type validation: `""`, `"   "`, missing field, non-string, 2001 chars -> 422, FakeLLM not called.
- T3.2 Contract: answered response has `refused=false`, non-empty `answer`, `sources` subset of `DOCUMENTS` ids.
- T3.3 Refusals: no hits -> refused, FakeLLM not called; LLM replies `REFUSED` -> refused, `sources == []`.
- T3.4 Provider down: FakeLLM raises -> 503 with exact detail, no provider text; `/health` still 200.
- T3.5 Prompt injection: 5+ attack strings refused without calling FakeLLM; `build_system_prompt` contains
  the context and the refusal rule; `looks_like_injection` false-positive check on 5+ normal BEON questions.
- T3.6 Cosine eval (real `KnowledgeBase`): on-topic questions have best distance `<= max_distance`;
  off-topic questions (weather, recipes, math) have best distance `> max_distance`. Report measured
  distances and a recommended `max_distance` to A; do not edit config.
- T3.7 False results: on-topic rephrasings must not be refused (false refusal); off-topic questions
  that mention "tech" or "company" must be refused (false accept).
- T3.8 Live answer eval (`live`): cosine distance between the answer's embedding and its top source
  `<= max_distance`.

## Acceptance criteria mapping
| SPEC criterion | Tasks |
|---|---|
| 1. Answerable question | T1.3, T1.4, T1.5, T2.1-T2.5, T3.2, T3.6, T3.7, T3.8 |
| 2. Off-topic question | T1.4, T1.5, T2.4, T3.3, T3.6, T3.7 |
| 3. Empty question (422) | T1.2, T2.4, T3.1 |
| 4. Provider down (503) | T1.5, T1.6, T3.4 |
| 5. Prompt injection | T1.4, T1.5, T3.5 |

## Order
A, B and C start in parallel against the frozen interfaces. C runs the full suite after A and B report done,
then A applies the calibrated `max_distance` from T3.6.
