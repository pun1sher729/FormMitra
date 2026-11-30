from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
if os.getenv("FORMMITRA_SKIP_DOTENV") != "1":
    # utf-8-sig: a BOM (Notepad adds one) would hide the first key.
    load_dotenv(ROOT / ".env", encoding="utf-8-sig")


_TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
_FALSE_WORDS = frozenset({"0", "false", "no", "off"})


def parse_bool(raw: str | None, default: bool) -> bool:
    """Parses a boolean environment value.

    Args:
        raw: The raw text, or None when the variable is unset.
        default: Result for unset, empty or unrecognized text.

    Returns:
        True for 1/true/yes/on and False for 0/false/no/off
        (case-insensitive), otherwise `default`.
    """
    word = (raw or "").strip().casefold()
    if word in _TRUE_WORDS:
        return True
    if word in _FALSE_WORDS:
        return False
    return default


def _env_bool(name: str, default: bool) -> bool:
    return parse_bool(os.getenv(name), default)


@dataclass(frozen=True)
class Settings:
    sarvam_api_key: str = os.getenv("SARVAM_API_KEY", "")
    llm_provider: str = os.getenv("LLM_PROVIDER", "auto").lower()
    database_url: str = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{(ROOT / 'data' / 'formmitra.sqlite3').as_posix()}",
    )
    app_env: str = os.getenv("APP_ENV", "demo")
    # "simple": the 12-question demo form; "eci": the full official ECI Form 6.
    form_template: str = os.getenv("FORM_TEMPLATE", "simple").strip().lower()
    stt_model: str = os.getenv("STT_MODEL", "saaras:v4")
    stt_mode: str = os.getenv("STT_MODE", "transcribe")
    stt_stream_type: str = os.getenv("STT_STREAM_TYPE", "fast")
    stt_silence_duration_ms: int = int(
        os.getenv("STT_SILENCE_DURATION_MS", "3000")
    )
    tts_model: str = os.getenv("TTS_MODEL", "bulbul:v4-flash")
    tts_voice_id: str = os.getenv("TTS_VOICE_ID", "simran_en_customer")
    tts_pace: float = float(os.getenv("TTS_PACE", "1.0"))
    # Comma-separated STUN URLs for WebRTC; empty for a local-only demo.
    webrtc_stun_urls: str = os.getenv(
        "WEBRTC_STUN_URLS", "stun:stun.l.google.com:19302"
    )
    llm_model: str = os.getenv("LLM_MODEL", "sarvam-105b")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "")
    azure_openai_api_key: str = os.getenv("AZURE_OPENAI_API_KEY", "")
    azure_openai_endpoint: str = os.getenv("AZURE_OPENAI_ENDPOINT", "")
    azure_openai_api_version: str = os.getenv("AZURE_OPENAI_API_VERSION", "")
    azure_openai_chat_deployment: str = os.getenv(
        "AZURE_OPENAI_CHAT_DEPLOYMENT", ""
    )
    rag_agent_enabled: bool = _env_bool("RAG_AGENT_ENABLED", True)
    voice_idle_seconds: int = int(os.getenv("VOICE_IDLE_SECONDS", "90"))
    voice_filler_delay_ms: int = int(os.getenv("VOICE_FILLER_DELAY_MS", "650"))
    voice_filler_mode: str = (
        os.getenv("VOICE_FILLER_MODE", "legacy").strip().lower()
    )
    voice_filler_schedule_s: str = os.getenv("VOICE_FILLER_SCHEDULE_S", "3,6,9")
    voice_filler_max: int = int(os.getenv("VOICE_FILLER_MAX", "5"))
    voice_stream_reply: bool = _env_bool("VOICE_STREAM_REPLY", True)
    form_agent_enabled: bool = _env_bool("FORM_AGENT_ENABLED", True)
    form_agent_max_tool_steps: int = int(
        os.getenv("FORM_AGENT_MAX_TOOL_STEPS", "6")
    )
    form_agent_timeout_s: float = float(os.getenv("FORM_AGENT_TIMEOUT_S", "20"))
    # Save a plain answer (an option, date, PIN or state) or a plain "yes"
    # without calling the model.
    form_agent_fast_path: bool = _env_bool("FORM_AGENT_FAST_PATH", True)
    language_follow_turn: bool = _env_bool("LANGUAGE_FOLLOW_TURN", True)
    # Reply style of a new session: "english" or "hinglish". The welcome is
    # spoken in the same language.
    default_reply_style: str = (
        os.getenv("DEFAULT_REPLY_STYLE", "english").strip().lower()
    )
    voice_silence_nudge_s: float = float(
        os.getenv("VOICE_SILENCE_NUDGE_S", "6")
    )
    voice_silence_disconnect_s: float = float(
        os.getenv("VOICE_SILENCE_DISCONNECT_S", "12")
    )
    voice_end_after_complete_s: float = float(
        os.getenv("VOICE_END_AFTER_COMPLETE_S", "8")
    )
    voice_input_lock: str = os.getenv("VOICE_INPUT_LOCK", "processing").lower()
    voice_mute_mic_while_speaking: bool = _env_bool(
        "VOICE_MUTE_MIC_WHILE_SPEAKING", True
    )
    voice_backchannel_max_words: int = int(
        os.getenv("VOICE_BACKCHANNEL_MAX_WORDS", "2")
    )
    llm_keepalive_s: float = float(os.getenv("LLM_KEEPALIVE_S", "120"))
    llm_prewarm_on_partial: bool = _env_bool("LLM_PREWARM_ON_PARTIAL", True)
    tts_audio_cache: bool = _env_bool("TTS_AUDIO_CACHE", False)
    voice_reconnect_max_attempts: int = int(
        os.getenv("VOICE_RECONNECT_MAX_ATTEMPTS", "3")
    )
    voice_reconnect_base_ms: int = int(
        os.getenv("VOICE_RECONNECT_BASE_MS", "500")
    )

    @property
    def voice_input_lock_enabled(self) -> bool:
        """Whether the voice input lock is on (anything but off/0/false/no)."""
        return parse_bool(self.voice_input_lock, True)

    @property
    def database_path(self) -> Path:
        prefix = "sqlite:///"
        if not self.database_url.startswith(prefix):
            raise ValueError(
                "Only SQLite DATABASE_URL values are supported in this demo"
            )
        raw_path = self.database_url[len(prefix) :]
        path = Path(raw_path)
        return path if path.is_absolute() else ROOT / path

    @property
    def llm_backend(self) -> str:
        if self.llm_provider == "azure_openai":
            return "azure_openai"
        if self.llm_provider == "openai":
            return "openai"
        if self.llm_provider == "sarvam":
            return "sarvam"
        if (
            self.azure_openai_api_key
            and self.azure_openai_endpoint
            and self.azure_openai_api_version
            and self.azure_openai_chat_deployment
        ):
            return "azure_openai"
        if self.openai_api_key or self.llm_api_key:
            return "openai"
        return "sarvam"

    @property
    def llm_credentials_configured(self) -> bool:
        if self.llm_backend == "azure_openai":
            return bool(
                self.azure_openai_api_key
                and self.azure_openai_endpoint
                and self.azure_openai_api_version
                and self.azure_openai_chat_deployment
            )
        if self.llm_backend == "openai":
            return bool(self.openai_api_key or self.llm_api_key)
        return bool(self.sarvam_api_key)


settings = Settings()
