from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import websockets

from backend.app.config import settings
from backend.app.database import initialize_database
from backend.app.engine import create_session, delete_session, process_message


@dataclass
class TTSResult:
    audio: bytes
    first_audio_ms: float


async def synthesize(text: str, sample_rate: int = 16000) -> TTSResult:
    url = (
        "wss://api.sarvam.ai/text-to-speech/ws"
        f"?model={settings.tts_model}&send_completion_event=true"
    )
    started = time.perf_counter()
    first_audio_at: float | None = None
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
                        "language_code": "en-IN",
                        "speaker": settings.tts_voice_id,
                        "output_audio_codec": "linear16",
                        "speech_sample_rate": sample_rate,
                        "min_buffer_size": 30,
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
                    raise RuntimeError(message["data"].get("message", "TTS error"))
                if message.get("type") == "audio":
                    if first_audio_at is None:
                        first_audio_at = time.perf_counter()
                    chunks.append(base64.b64decode(message["data"]["audio"]))
                if (
                    message.get("type") == "event"
                    and message.get("data", {}).get("event_type") == "final"
                ):
                    break
    if first_audio_at is None or not chunks:
        raise RuntimeError("TTS returned no audio")
    return TTSResult(
        audio=b"".join(chunks),
        first_audio_ms=(first_audio_at - started) * 1000,
    )


async def transcribe_realtime(audio: bytes) -> dict[str, Any]:
    query = urlencode(
        {
            "language_code": "auto",
            "model": settings.stt_model,
            "stream_type": settings.stt_stream_type,
            "mode": settings.stt_mode,
            "endpointing": "vad",
            "encoding": "linear16",
            "sample_rate": 16000,
            "prefix_padding_ms": 300,
            "silence_duration_ms": 500,
            "min_speech_duration_ms": 250,
            "keyterms": json.dumps(
                ["FormMitra", "Aadhaar", "EPIC", "constituency", "Form 6"]
            ),
        }
    )
    url = f"wss://api.sarvam.ai/speech-to-text-realtime/ws?{query}"
    metrics: dict[str, Any] = {
        "vad_start_ms": None,
        "first_partial_ms": None,
        "final_ms": None,
        "partial_count": 0,
        "transcript": "",
    }
    silence = bytes(16000 * 2 // 2)
    stream = silence[: 1600 * 6] + audio + silence
    speech_audio_started_at: float | None = None
    connected_at = time.perf_counter()
    async with websockets.connect(
        url,
        additional_headers={"Api-Subscription-Key": settings.sarvam_api_key},
        open_timeout=15,
    ) as socket:
        async def sender() -> None:
            nonlocal speech_audio_started_at
            for index in range(0, len(stream), 1600):
                if index == 1600 * 6:
                    speech_audio_started_at = time.perf_counter()
                await socket.send(
                    json.dumps(
                        {
                            "event": "audio_input",
                            "audio": base64.b64encode(stream[index : index + 1600]).decode(),
                        }
                    )
                )
                await asyncio.sleep(0.05)
            await socket.send(json.dumps({"event": "end"}))

        async def receiver() -> None:
            async with asyncio.timeout(45):
                async for raw in socket:
                    message = json.loads(raw)
                    event = message.get("event")
                    baseline = speech_audio_started_at or connected_at
                    elapsed = (time.perf_counter() - baseline) * 1000
                    if event == "vad.speech_start":
                        metrics["vad_start_ms"] = elapsed
                    elif event == "transcript.partial":
                        metrics["partial_count"] += 1
                        if metrics["first_partial_ms"] is None:
                            metrics["first_partial_ms"] = elapsed
                    elif event == "transcript.final":
                        metrics["final_ms"] = elapsed
                        metrics["transcript"] = message.get("text", "")
                        return
                    elif event == "error":
                        raise RuntimeError(
                            f"STT error {message.get('code')}: {message.get('message')}"
                        )

        await asyncio.gather(sender(), receiver())
    return metrics


async def benchmark() -> dict[str, Any]:
    if not settings.sarvam_api_key:
        raise RuntimeError("SARVAM_API_KEY is required")
    initialize_database()
    user_speech = await synthesize("What documents do I need for Form 6?")
    stt = await transcribe_realtime(user_speech.audio)
    if not stt["transcript"]:
        raise RuntimeError("Realtime STT returned no final transcript")
    session = create_session()
    session_id = session["session_id"]
    try:
        agent_started = time.perf_counter()
        response = await asyncio.to_thread(
            process_message,
            session_id,
            message=stt["transcript"],
            turn_id="benchmark-turn",
            idempotency_key="benchmark-turn",
            expected_revision=0,
        )
        agent_ms = (time.perf_counter() - agent_started) * 1000
        first_phrase = response["reply"].split(". ", 1)[0].rstrip(".") + "."
        assistant_speech = await synthesize(first_phrase)
    finally:
        delete_session(session_id)
    return {
        "synthetic_input_tts_first_audio_ms": round(user_speech.first_audio_ms),
        "stt_vad_start_ms": round(stt["vad_start_ms"]) if stt["vad_start_ms"] is not None else None,
        "stt_first_partial_ms": round(stt["first_partial_ms"]) if stt["first_partial_ms"] is not None else None,
        "stt_final_ms": round(stt["final_ms"]) if stt["final_ms"] is not None else None,
        "stt_partial_count": stt["partial_count"],
        "stt_transcript": stt["transcript"],
        "agent_ms": round(agent_ms),
        "assistant_tts_first_audio_ms": round(assistant_speech.first_audio_ms),
        "final_to_first_audio_conservative_ms": round(
            agent_ms + assistant_speech.first_audio_ms
        ),
        "note": "The actual app keeps TTS connected, so this new-connection benchmark is conservative.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    arguments = parser.parse_args()
    result = asyncio.run(benchmark())
    print(json.dumps(result, indent=2) if arguments.json else result)
    if result["stt_vad_start_ms"] is None:
        raise SystemExit("FAILED: Sarvam VAD did not report speech start")
    if result["stt_partial_count"] < 1:
        raise SystemExit("FAILED: Saaras fast mode produced no partial transcript")
    if result["agent_ms"] > 300:
        raise SystemExit("FAILED: deterministic agent exceeded 300 ms")


if __name__ == "__main__":
    main()
