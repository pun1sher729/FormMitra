"""Phase 0 filler measurement: per-stage turn timings and filler TTS first audio.

Runs scripted turns through the real engine (with the configured LLM provider)
against a throwaway SQLite file, then measures Sarvam TTS time to first audio
for the legacy filler phrases on a warm websocket. Prints p50 and p95.
Logs and output contain timings only, never audio or field values.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

_TMP_DB = Path(tempfile.gettempdir()) / "formmitra-filler-measure.sqlite3"
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB.as_posix()}"

import argparse  # noqa: E402
import asyncio  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402
from typing import Any  # noqa: E402

import websockets  # noqa: E402
from loguru import logger  # noqa: E402

from backend.app.config import settings  # noqa: E402
from backend.app.database import initialize_database  # noqa: E402
from backend.app.engine import (  # noqa: E402
    FormMitraError,
    create_session,
    get_state,
    process_message,
    start_application,
)
from backend.app.voice import context_filler  # noqa: E402

POLICY_QUESTIONS = (
    "Is Aadhaar mandatory for Form 6?",
    "What documents do I need as proof of residence?",
    "Can a student use a hostel address?",
    "What photograph is required?",
    "Who is eligible to apply with Form 6?",
)
FILLER_PROBES = (
    "Why is Aadhaar asked for?",
    "Please correct my date",
    "What is left in my draft?",
    "My PIN code is 560068",
    "Aage kya karna hai?",
    "okay",
)

timings: list[dict[str, Any]] = []


def _capture(message: Any) -> None:
    extra = message.record["extra"]
    if extra.get("turn_timing"):
        timings.append(dict(extra))


def _turn(session_id: str, label: str, message: str) -> None:
    turn_id = f"{label}-{uuid.uuid4().hex[:8]}"
    revision = get_state(session_id)["revision"]
    try:
        process_message(
            session_id,
            message=message,
            turn_id=turn_id,
            idempotency_key=turn_id,
            expected_revision=revision,
        )
    except FormMitraError:
        pass


def run_scripted_turns(repeats: int) -> None:
    for index in range(repeats):
        explore = create_session()["session_id"]
        _turn(explore, "policy", POLICY_QUESTIONS[index % len(POLICY_QUESTIONS)])
        _turn(explore, "triage", "I am registering for the first time")
        _turn(explore, "consent", "Yes, start my draft")
        _turn(explore, "field", "constituency.state_ut=Karnataka")
        _turn(explore, "validation", "residence.pin=12")
        _turn(explore, "review", "Please review my draft")

        routed = create_session()["session_id"]
        _turn(routed, "form8", "I am already enrolled and shifted house")

        filling = create_session()["session_id"]
        start_application(
            filling,
            turn_id="start",
            idempotency_key="start",
            expected_revision=0,
            consent=True,
        )
        _turn(filling, "policy_fill", POLICY_QUESTIONS[(index + 1) % len(POLICY_QUESTIONS)])


async def measure_filler_tts(repeats: int) -> list[float]:
    url = (
        "wss://api.sarvam.ai/text-to-speech/ws"
        f"?model={settings.tts_model}&send_completion_event=true"
    )
    results: list[float] = []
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
                        "target_language_code": "hi-IN",
                        "speaker": settings.tts_voice_id,
                        "output_audio_codec": "linear16",
                        "speech_sample_rate": 24000,
                        "min_buffer_size": 30,
                        "pace": 1.0,
                        "model": settings.tts_model,
                    },
                }
            )
        )
        phrases = [context_filler(probe) for probe in FILLER_PROBES]
        for index in range(repeats):
            text = phrases[index % len(phrases)]
            started = time.perf_counter()
            first_audio: float | None = None
            await socket.send(json.dumps({"type": "text", "data": {"text": text}}))
            await socket.send(json.dumps({"type": "flush"}))
            async with asyncio.timeout(30):
                async for raw in socket:
                    message = json.loads(raw)
                    if message.get("type") == "error":
                        raise RuntimeError(message["data"].get("message", "TTS error"))
                    if message.get("type") == "audio" and first_audio is None:
                        first_audio = time.perf_counter()
                    if (
                        message.get("type") == "event"
                        and message.get("data", {}).get("event_type") == "final"
                    ):
                        break
            if first_audio is not None:
                results.append((first_audio - started) * 1000)
    return results


def _percentiles(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    p95_index = max(0, round(0.95 * (len(ordered) - 1)))
    return {
        "n": len(ordered),
        "p50": round(statistics.median(ordered)),
        "p95": round(ordered[p95_index]),
        "max": round(ordered[-1]),
    }


def summarize(filler_ms: list[float]) -> dict[str, Any]:
    rag = [t for t in timings if "rag_lookup" in t["stages"]]
    non_rag = [t for t in timings if "rag_lookup" not in t["stages"]]
    by_label: dict[str, list[float]] = {}
    for t in timings:
        by_label.setdefault(t["turn_id"].rsplit("-", 1)[0], []).append(t["total_ms"])
    return {
        "llm_backend": settings.llm_backend,
        "rag_agent_enabled": settings.rag_agent_enabled,
        "non_rag_turn_total_ms": _percentiles([t["total_ms"] for t in non_rag]),
        "rag_turn_total_ms": _percentiles([t["total_ms"] for t in rag]),
        "rag_decide_ms": _percentiles([t["stages"]["rag_decide"] for t in rag if "rag_decide" in t["stages"]]),
        "rag_tool_ms": _percentiles([t["stages"]["rag_tool"] for t in rag if "rag_tool" in t["stages"]]),
        "rag_compose_ms": _percentiles([t["stages"]["rag_compose"] for t in rag if "rag_compose" in t["stages"]]),
        "rag_without_tool_call": sum("rag_tool" not in t["stages"] for t in rag),
        "by_turn_kind_total_ms": {k: _percentiles(v) for k, v in sorted(by_label.items())},
        "filler_tts_first_audio_warm_ms": _percentiles(filler_ms),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--tts-repeats", type=int, default=20)
    arguments = parser.parse_args()
    _TMP_DB.unlink(missing_ok=True)
    logger.remove()
    logger.add(_capture, level="INFO")
    try:
        initialize_database()
        run_scripted_turns(arguments.repeats)
        filler_ms = (
            asyncio.run(measure_filler_tts(arguments.tts_repeats))
            if settings.sarvam_api_key and arguments.tts_repeats
            else []
        )
    finally:
        _TMP_DB.unlink(missing_ok=True)
    print(json.dumps(summarize(filler_ms), indent=2))


if __name__ == "__main__":
    main()
