from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.config import settings
from app.knowledge import KnowledgeBase
from app.llm import LLMClient, LLMUnavailable
from app.prompts import REFUSAL_MESSAGE, REFUSED_TOKEN, build_system_prompt, looks_like_injection

app = FastAPI(title="BEON interview")


class AskRequest(BaseModel):
    question: str = Field(max_length=2000)

    @field_validator("question", mode="before")
    @classmethod
    def strip_and_reject_blank(cls, value: object) -> object:
        if not isinstance(value, str):
            return value  # let the type check reject it
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class AskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[str]


@lru_cache
def get_llm() -> LLMClient:
    return LLMClient(settings)


@lru_cache
def get_knowledge() -> KnowledgeBase:
    return KnowledgeBase()


def refusal() -> AskResponse:
    return AskResponse(answer=REFUSAL_MESSAGE, refused=True, sources=[])


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask")
def ask(
    body: AskRequest,
    llm: Annotated[LLMClient, Depends(get_llm)],
    knowledge: Annotated[KnowledgeBase, Depends(get_knowledge)],
) -> AskResponse:
    if looks_like_injection(body.question):
        return refusal()

    hits = knowledge.search(body.question, settings.top_k, settings.max_distance)
    if not hits:
        return refusal()

    try:
        answer = llm.complete(build_system_prompt(hits), body.question)
    except LLMUnavailable:
        raise HTTPException(status_code=503, detail="The model is unavailable, try again later")

    if answer.strip() == REFUSED_TOKEN:
        return refusal()
    return AskResponse(answer=answer, refused=False, sources=[hit.id for hit in hits])
