from types import SimpleNamespace

import pytest
from openai import OpenAIError

from src.rag.llm_client import (
    LLMConfigurationError,
    LLMProviderError,
    OpenRouterClient,
)


class FakeCompletions:
    def __init__(
        self,
        response=None,
        error=None,
    ):
        self.response = response
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)

        if self.error is not None:
            raise self.error

        return self.response


class FakeOpenAIClient:
    def __init__(self, completions):
        self.chat = SimpleNamespace(
            completions=completions
        )


def create_response(
    text="Grounded support response.",
    model="actual/free-model",
):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=text
                )
            )
        ],
        model=model,
    )


def test_missing_openrouter_key_is_reported(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_MODEL", "openrouter/free")

    with pytest.raises(
        LLMConfigurationError,
        match="OPENROUTER_API_KEY is not configured",
    ):
        OpenRouterClient()


def test_model_environment_configuration_is_respected(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv(
        "OPENROUTER_MODEL",
        "example/configured-model",
    )
    completions = FakeCompletions(
        response=create_response()
    )
    client = OpenRouterClient(
        client=FakeOpenAIClient(completions)
    )

    result = client.generate([
        {
            "role": "user",
            "content": "Test prompt",
        }
    ])

    assert client.requested_model == "example/configured-model"
    assert completions.calls[0]["model"] == (
        "example/configured-model"
    )
    assert result["requested_model"] == (
        "example/configured-model"
    )
    assert result["actual_model"] == "actual/free-model"


def test_provider_error_is_sanitized(monkeypatch):
    secret_key = "test-secret-that-must-not-leak"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret_key)
    monkeypatch.setenv("OPENROUTER_MODEL", "openrouter/free")
    completions = FakeCompletions(
        error=OpenAIError(
            f"Provider error containing {secret_key}"
        )
    )
    client = OpenRouterClient(
        client=FakeOpenAIClient(completions)
    )

    with pytest.raises(LLMProviderError) as error:
        client.generate([])

    assert secret_key not in str(error.value)
    assert str(error.value) == "OpenRouter generation failed."
