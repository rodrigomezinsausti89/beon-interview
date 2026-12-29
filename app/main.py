from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import settings
from app.llm import LLMClient, LLMUnavailable

app = FastAPI(title="BEON interview")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class AskResponse(BaseModel):
    answer: str


@lru_cache
def get_llm() -> LLMClient:
    return LLMClient(settings)


@app.post("/ask")
def ask(body: AskRequest, llm: Annotated[LLMClient, Depends(get_llm)]) -> AskResponse:
    try:
        answer = llm.complete("Answer briefly.", body.question)
    except LLMUnavailable:
        raise HTTPException(status_code=503, detail="The model is unavailable, try again later")
    return AskResponse(answer=answer)
