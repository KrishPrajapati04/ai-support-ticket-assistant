import os
from pathlib import Path

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "openrouter/free"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class LLMClientError(Exception):
    """Base error for expected LLM configuration or provider failures."""


class LLMConfigurationError(LLMClientError):
    """Raised when required LLM configuration is missing."""


class LLMProviderError(LLMClientError):
    """Raised when OpenRouter cannot produce a usable response."""


def load_environment() -> None:
    """Load project-root environment values without overriding the shell."""

    load_dotenv(
        PROJECT_ROOT / ".env",
        override=False,
    )


def get_configured_model() -> str:
    """Return the requested OpenRouter model without reading any secret."""

    load_environment()

    return (
        os.getenv("OPENROUTER_MODEL")
        or DEFAULT_MODEL
    )


class OpenRouterClient:
    """Minimal OpenAI-compatible client for OpenRouter generation."""

    provider = "openrouter"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client=None,
    ) -> None:
        load_environment()

        resolved_api_key = (
            api_key
            or os.getenv("OPENROUTER_API_KEY")
        )

        if not resolved_api_key:
            raise LLMConfigurationError(
                "OPENROUTER_API_KEY is not configured."
            )

        self.requested_model = (
            model
            or os.getenv("OPENROUTER_MODEL")
            or DEFAULT_MODEL
        )

        self._client = client or OpenAI(
            api_key=resolved_api_key,
            base_url=OPENROUTER_BASE_URL,
            max_retries=0,
            timeout=60.0,
        )

    def generate(
        self,
        messages: list[dict[str, str]],
    ) -> dict:
        """Generate one support response through OpenRouter."""

        try:
            response = self._client.chat.completions.create(
                model=self.requested_model,
                messages=messages,
            )
        except RateLimitError:
            raise LLMProviderError(
                "OpenRouter rate limit reached."
            ) from None
        except APIConnectionError:
            raise LLMProviderError(
                "OpenRouter is currently unreachable."
            ) from None
        except APIStatusError as error:
            raise LLMProviderError(
                "OpenRouter request failed with status "
                f"{error.status_code}."
            ) from None
        except OpenAIError:
            raise LLMProviderError(
                "OpenRouter generation failed."
            ) from None

        if not response.choices:
            raise LLMProviderError(
                "OpenRouter returned no response choice."
            )

        content = response.choices[0].message.content

        if not isinstance(content, str) or not content.strip():
            raise LLMProviderError(
                "OpenRouter returned an empty response."
            )

        actual_model = (
            getattr(response, "model", None)
            or self.requested_model
        )

        return {
            "text": content.strip(),
            "provider": self.provider,
            "requested_model": self.requested_model,
            "actual_model": str(actual_model),
        }
