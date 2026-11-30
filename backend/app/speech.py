from __future__ import annotations

import asyncio
import base64
import json

import websockets

from .config import settings


_welcome_audio: bytes | None = None
_welcome_lock = asyncio.Lock()


async def synthesize_mp3(text: str, language: str = "hi-IN") -> bytes:
    if not settings.sarvam_api_key:
        raise RuntimeError("SARVAM_API_KEY is required for speech synthesis")
    url = (
        "wss://api.sarvam.ai/text-to-speech/ws"
        f"?model={settings.tts_model}&send_completion_event=true"
    )
    chunks: list[bytes] = []
    async with websockets.connect(
        url,
        additional_headers={"Api-Subscription-Key": settings.sarvam_api_key},
        open_timeout=15,
    ) as socket:
        await socket.send(
            json.dumps(
                {
                    "type": "config",
                    "data": {
                        "target_language_code": language,
                        "speaker": settings.tts_voice_id,
                        "output_audio_codec": "mp3",
                        "speech_sample_rate": 24000,
                        "min_buffer_size": 30,
                        # Match the live call, so the browser-played welcome
                        # sounds like the rest of the conversation.
                        "pace": settings.tts_pace,
                        "model": settings.tts_model,
                    },
                }
            )
        )
        await socket.send(json.dumps({"type": "text", "data": {"text": text}}))
        await socket.send(json.dumps({"type": "flush"}))
        async with asyncio.timeout(30):
            async for raw in socket:
                message = json.loads(raw)
                if message.get("type") == "error":
                    raise RuntimeError(
                        message.get("data", {}).get("message", "Sarvam TTS failed")
                    )
                if message.get("type") == "audio":
                    chunks.append(base64.b64decode(message["data"]["audio"]))
                if (
                    message.get("type") == "event"
                    and message.get("data", {}).get("event_type") == "final"
                ):
                    break
    if not chunks:
        raise RuntimeError("Sarvam TTS returned no welcome audio")
    return b"".join(chunks)


async def get_welcome_audio(text: str) -> bytes:
    """Returns the welcome as MP3, synthesized once per server process.

    The browser plays it the moment the user connects, while the WebRTC
    call and the Sarvam pipeline are still starting.

    Args:
        text: The welcome line, in the default reply style.

    Returns:
        The MP3 bytes.

    Raises:
        RuntimeError: No API key, or Sarvam returned no audio.
    """
    global _welcome_audio
    if _welcome_audio is not None:
        return _welcome_audio
    async with _welcome_lock:
        if _welcome_audio is None:
            language = (
                "en-IN" if settings.default_reply_style == "english" else "hi-IN"
            )
            _welcome_audio = await synthesize_mp3(text, language)
    return _welcome_audio
