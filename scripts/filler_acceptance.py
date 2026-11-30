"""Phase 5 acceptance run for activity-mode fillers against live providers.

Pipeline: FormConversationProcessor (activity) -> SarvamTTSService ->
VoiceLatencyProcessor (telemetry) -> recorder. Uses the configured LLM and
Sarvam TTS, a throwaway SQLite file, and injected transcripts and barge-ins
(UserStartedSpeakingFrame + InterruptionFrame, as Sarvam STT with
should_interrupt=True sends). There is no WebRTC transport, so speaker echo is
out of scope here; test that by hand with speakers and headphones.

Usage: .venv/bin/python -m scripts.filler_acceptance [--rag-turns 8]
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

_TMP_DB = Path(tempfile.gettempdir()) / "formmitra-filler-acceptance.sqlite3"
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB.as_posix()}"
os.environ["VOICE_FILLER_MODE"] = "activity"

import argparse  # noqa: E402
import asyncio  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from typing import Any  # noqa: E402

from loguru import logger  # noqa: E402
from pipecat.frames.frames import (  # noqa: E402
    EndFrame,
    Frame,
    InterruptionFrame,
    OutputTransportMessageUrgentFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline  # noqa: E402
from pipecat.pipeline.worker import PipelineParams, PipelineWorker  # noqa: E402
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor  # noqa: E402
from pipecat.services.sarvam.tts import SarvamTTSService  # noqa: E402
from pipecat.transcriptions.language import Language  # noqa: E402
from pipecat.workers.runner import WorkerRunner  # noqa: E402

from backend.app.config import settings  # noqa: E402
from backend.app.database import initialize_database  # noqa: E402
from backend.app.engine import create_session  # noqa: E402
from backend.app.filler import FillerPolicy  # noqa: E402
from backend.app.voice import (  # noqa: E402
    FormConversationProcessor,
    TurnLatency,
    VoiceLatencyProcessor,
)

POLICY_QUESTIONS = (
    ("Is Aadhaar mandatory for Form 6?", Language.EN_IN),
    ("क्या फॉर्म छह के लिए आधार ज़रूरी है?", Language.HI_IN),
    ("Can a student use a hostel address?", Language.EN_IN),
    ("What photograph is required?", Language.EN_IN),
    ("मुझे कौन से दस्तावेज़ चाहिए?", Language.HI_IN),
    ("Who is eligible to apply with Form 6?", Language.EN_IN),
)
# A real next transcript arrives at least one utterance plus 500 ms of VAD
# silence after the barge-in. Sarvam TTS also reconnects its websocket on an
# interruption while speaking, which this gap absorbs as it would in the app.
USER_UTTERANCE_S = 1.5
DETERMINISTIC_TURNS = (
    "I am registering for the first time",
    "Yes, start my draft",
    "constituency.state_ut=Karnataka",
    "Please review my draft",
)


ENGINE_TIMINGS: dict[str, dict[str, Any]] = {}


def _capture_timing(message: Any) -> None:
    extra = message.record["extra"]
    if extra.get("turn_timing"):
        ENGINE_TIMINGS[extra["turn_id"]] = {
            "total_ms": extra["total_ms"],
            **{k: round(v) for k, v in extra["stages"].items() if k.startswith("rag")},
        }


class Recorder(FrameProcessor):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[tuple[float, str, Any]] = []
        self._contexts_open: set[str] = set()
        self.max_concurrent_contexts = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        now = time.perf_counter()
        if isinstance(frame, TTSStartedFrame):
            self._contexts_open.add(frame.context_id)
            self.max_concurrent_contexts = max(
                self.max_concurrent_contexts, len(self._contexts_open)
            )
        elif isinstance(frame, TTSStoppedFrame):
            self._contexts_open.discard(frame.context_id)
        elif isinstance(frame, TTSAudioRawFrame):
            self.events.append((now, "audio", frame.context_id))
        elif isinstance(frame, InterruptionFrame):
            self._contexts_open.clear()
        elif isinstance(frame, OutputTransportMessageUrgentFrame):
            kind = frame.message.get("type")
            if kind in ("assistant_filler", "filler_metrics", "turn_result"):
                self.events.append((now, kind, frame.message))
        await self.push_frame(frame, direction)

    def messages(self, kind: str) -> list[dict[str, Any]]:
        return [payload for _, name, payload in self.events if name == kind]


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, round(0.95 * (len(ordered) - 1)))]


async def run(rag_turns: int) -> dict[str, Any]:
    initialize_database()
    policy = FillerPolicy.from_settings(settings)
    session_id = create_session()["session_id"]
    conversation = FormConversationProcessor(
        session_id, TurnLatency(), None, filler_mode="activity", filler_policy=policy
    )
    tts = SarvamTTSService(
        api_key=settings.sarvam_api_key,
        sample_rate=24000,
        settings=SarvamTTSService.Settings(
            model=settings.tts_model,
            voice=settings.tts_voice_id,
            language="hi-IN",
            min_buffer_size=30,
            pace=1.0,
        ),
    )
    latency = VoiceLatencyProcessor(TurnLatency(), conversation.telemetry)
    recorder = Recorder()
    worker = PipelineWorker(
        Pipeline([conversation, tts, latency, recorder]),
        params=PipelineParams(audio_out_sample_rate=24000),
    )
    scenarios: dict[str, Any] = {}

    async def say(text: str, language: Language = Language.EN_IN) -> None:
        await worker.queue_frame(
            TranscriptionFrame(text, "user", "now", language=language, finalized=True)
        )

    async def barge_in(then_speak: bool = True) -> float:
        await worker.queue_frames([UserStartedSpeakingFrame(), InterruptionFrame()])
        barged_at = time.perf_counter()
        if then_speak:
            await asyncio.sleep(USER_UTTERANCE_S)
        return barged_at

    async def wait_for(kind: str, count: int, timeout: float = 40) -> None:
        deadline = time.perf_counter() + timeout
        while len(recorder.messages(kind)) < count and time.perf_counter() < deadline:
            await asyncio.sleep(0.05)

    async def drive() -> None:
        await asyncio.sleep(2)
        for index in range(rag_turns):
            text, language = POLICY_QUESTIONS[index % len(POLICY_QUESTIONS)]
            done = len(recorder.messages("filler_metrics"))
            await say(text, language)
            await wait_for("filler_metrics", done + 1)
            await asyncio.sleep(6)
            await barge_in()

        fillers_before = len(recorder.messages("assistant_filler"))
        for text in DETERMINISTIC_TURNS:
            results = len(recorder.messages("turn_result"))
            await say(text)
            await wait_for("turn_result", results + 1, timeout=10)
            await asyncio.sleep(2)
            await barge_in()
        scenarios["deterministic_fillers"] = (
            len(recorder.messages("assistant_filler")) - fillers_before
        )

        done = len(recorder.messages("filler_metrics"))
        fillers = len(recorder.messages("assistant_filler"))
        await say("What documents do I need for Form 6?")
        await wait_for("assistant_filler", fillers + 1, timeout=10)
        await asyncio.sleep(0.9)
        barged_at = await barge_in(then_speak=False)
        await wait_for("filler_metrics", done + 1, timeout=5)
        await asyncio.sleep(8)
        scenarios["barge_in_during_filler"] = {
            "metrics": recorder.messages("filler_metrics")[-1],
            "fillers_after": [
                p for t, n, p in recorder.events if n == "assistant_filler" and t > barged_at
            ],
        }

        done = len(recorder.messages("filler_metrics"))
        await say("Can a student use a hostel address?")
        await wait_for("filler_metrics", done + 1)
        await asyncio.sleep(0.5)
        barged_at = await barge_in(then_speak=False)
        await asyncio.sleep(6)
        scenarios["barge_in_during_answer"] = {
            "fillers_after": [
                p for t, n, p in recorder.events if n == "assistant_filler" and t > barged_at
            ],
            "audio_after_s": round(
                max(
                    (t - barged_at for t, n, _ in recorder.events if n == "audio"),
                    default=0,
                ),
                2,
            ),
        }
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), drive())

    metrics = recorder.messages("filler_metrics")
    answered = [
        m for m in metrics if m["stop_reason"] == "answer_ready" and m["op"] == "rag"
    ]
    generic = [m for m in metrics if m["op"] == "generic"]
    first_audio = [
        m["rag_start_to_first_filler_audio_ms"]
        for m in answered
        if m["rag_start_to_first_filler_audio_ms"] is not None
    ]
    langs = {
        (m["lang"], tuple(clip.split(".")[2] for clip in m["clip_ids"]))
        for m in metrics
    }
    return {
        "filler_schedule_s": list(policy.schedule_s),
        "rag_turns_answered": len(answered),
        "rag_start_to_first_filler_audio_ms": {
            "values": first_audio,
            "p95": _p95(first_audio),
        },
        "late_fillers": sum(m["late_filler"] for m in answered),
        "answers_behind_filler": sum(m["answer_behind_filler"] for m in answered),
        "answer_wait_ms": [m["answer_wait_ms"] for m in answered],
        "filler_counts": [m["filler_count"] for m in answered],
        "generic_turns": [
            {k: m[k] for k in ("filler_count", "answer_wait_ms", "first_answer_audio_ms")}
            for m in generic
        ],
        "rag_turns": [
            {
                k: m[k]
                for k in (
                    "lang", "filler_fire_ms", "first_filler_audio_ms", "answer_ready_ms",
                    "first_answer_audio_ms", "answer_wait_ms", "answer_behind_filler",
                    "late_filler",
                )
            }
            | {"engine": ENGINE_TIMINGS.get(m["turn_id"])}
            for m in answered
        ],
        "clip_languages_match_turn": all(
            all(lang == turn_lang for lang in clip_langs) for turn_lang, clip_langs in langs
        ),
        "max_concurrent_tts_contexts": recorder.max_concurrent_contexts,
        **scenarios,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rag-turns", type=int, default=8)
    arguments = parser.parse_args()
    logger.remove()
    logger.add(_capture_timing, level="INFO")
    _TMP_DB.unlink(missing_ok=True)
    try:
        result = asyncio.run(run(arguments.rag_turns))
    finally:
        _TMP_DB.unlink(missing_ok=True)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
