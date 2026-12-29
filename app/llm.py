import httpx2
from openai import DefaultHttpxClient, OpenAI, OpenAIError

from app.config import Settings


class LLMUnavailable(Exception):
    """The provider failed, timed out or returned nothing."""


class LLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.timeout_seconds,
            max_retries=1,
            http_client=DefaultHttpxClient(transport=httpx2.HTTPTransport(local_address="0.0.0.0")),
        )

    def complete(self, system: str, user: str) -> str:
        try:
            response = self._client.chat.completions.create(
                model=self.settings.llm_model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=0,
            )
        except OpenAIError as error:
            raise LLMUnavailable(str(error)) from error
        text = response.choices[0].message.content if response.choices else None
        if not text or not text.strip():
            raise LLMUnavailable("Empty answer")
        return text
