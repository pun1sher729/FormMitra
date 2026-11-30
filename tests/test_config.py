from __future__ import annotations

from backend.app.config import Settings


def test_auto_llm_provider_prefers_complete_azure_credentials() -> None:
    configured = Settings(
        llm_provider="auto",
        azure_openai_api_key="test-key",
        azure_openai_endpoint="https://example.openai.azure.com",
        azure_openai_api_version="2025-01-01-preview",
        azure_openai_chat_deployment="test-deployment",
        sarvam_api_key="voice-key",
    )
    assert configured.llm_backend == "azure_openai"
    assert configured.llm_credentials_configured is True


def test_explicit_sarvam_llm_provider_remains_supported() -> None:
    configured = Settings(
        llm_provider="sarvam",
        sarvam_api_key="test-key",
    )
    assert configured.llm_backend == "sarvam"
    assert configured.llm_credentials_configured is True
