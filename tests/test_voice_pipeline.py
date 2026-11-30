from __future__ import annotations

import asyncio
import dataclasses
import re
import time
from typing import Any

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    OutputTransportMessageUrgentFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from backend.app import turn_control, voice
from backend.app.database import initialize_database
from backend.app.activity import Activity, Op
from backend.app.engine import (
    FormMitraError,
    create_session,
    get_state,
    preview_updates,
    process_message,
    start_application,
)
from backend.app.filler import FillerController, FillerPolicy, SpeechQueue, SpeechState
from backend.app.filler_clips import CLIPS, Clip, pick_clip, turn_language
from backend.app.filler_metrics import FillerTelemetry
from backend.app.voice import (
    FormConversationProcessor,
    TurnLatency,
    VoiceLatencyProcessor,
    context_filler,
    split_for_tts,
)


def test_long_reply_is_split_into_short_speakable_phrases() -> None:
    text = (
        "Form 6 lists age proof, ordinary-residence proof, and a recent photograph. "
        "This deliberately long explanation contains several clauses, so the first "
        "audio phrase can be queued without waiting for the entire response to synthesize."
    )
    phrases = split_for_tts(text, max_chars=90)
    assert len(phrases) >= 3
    assert all(phrase and len(phrase) <= 90 for phrase in phrases)
    assert " ".join(phrases).replace("  ", " ")


def test_partial_speech_produces_preview_without_committing() -> None:
    session = create_session()
    candidates = preview_updates(
        "My name is Ravi Kiran and born 2001-06-08",
        "name.english_first_middle",
    )
    assert {candidate["field_id"] for candidate in candidates} == {
        "name.english_first_middle",
        "name.english_surname",
        "dob.date",
    }
    assert all(candidate["committed"] is False for candidate in candidates)
    assert get_state(session["session_id"])["values"] == {}


def test_superseded_async_generation_rolls_back_field_writes() -> None:
    session = create_session()
    session_id = session["session_id"]
    start_application(
        session_id,
        turn_id="start",
        idempotency_key="start",
        expected_revision=0,
        consent=True,
    )
    checks = iter((True, False))

    with pytest.raises(FormMitraError, match="newer voice turn"):
        process_message(
            session_id,
            message="constituency.state_ut=Karnataka",
            turn_id="superseded",
            idempotency_key="superseded",
            expected_revision=0,
            is_current=lambda: next(checks),
        )

    state = get_state(session_id)
    assert state["revision"] == 0
    assert "constituency.state_ut" not in state["values"]


@pytest.mark.parametrize(
    ("transcript", "expected"),
    [
        ("Why is Aadhaar asked for?", "reviewed guidance"),
        ("Please correct my date", "correction safely"),
        ("What is left in my draft?", "saved draft"),
        ("My PIN code is 560068", "detail carefully"),
        ("Aage kya karna hai?", "reviewed guidance"),
    ],
)
def test_fillers_are_context_aware_and_non_committal(
    transcript: str, expected: str
) -> None:
    filler = context_filler(transcript)
    assert expected in filler
    assert "saved successfully" not in filler.casefold()
    assert "government records" not in filler.casefold()


FAST_POLICY = FillerPolicy(
    schedule_s=(0.02, 0.2, 0.4), max_fillers=5, transition_gap_s=0.05
)


@dataclasses.dataclass
class _Rig:
    processor: FormConversationProcessor
    sent: list[Any]
    gate: asyncio.Event


def _rig(
    mode: str, policy: FillerPolicy | None = None, session_id: str = "test"
) -> _Rig:
    """Mimics Pipecat: queue_frame feeds process_frame through a FIFO pump.

    Clearing `gate` holds queued frames before the processor's queue boundary.
    """
    processor = FormConversationProcessor(
        session_id,
        TurnLatency(),
        None,
        filler_mode=mode,
        filler_policy=policy,
        speech_state=SpeechState(pending_timeout_s=0.02),
        # These tests predate the input lock (stream 06) and check barge-in.
        gate=turn_control.LockingTurnGate(lock_mode="off"),
    )
    rig = _Rig(processor, [], asyncio.Event())
    rig.gate.set()
    inbox: asyncio.Queue[tuple[Any, Any]] = asyncio.Queue()

    async def record(frame: Any, direction: Any = None, callback: Any = None) -> None:
        rig.sent.append(frame)

    async def enqueue(
        frame: Any, direction: Any = FrameDirection.DOWNSTREAM, callback: Any = None
    ) -> None:
        await inbox.put((frame, direction))

    async def pump() -> None:
        while True:
            frame, direction = await inbox.get()
            await rig.gate.wait()
            await processor.process_frame(frame, direction)

    processor.push_frame = record  # type: ignore[method-assign]
    processor.queue_frame = enqueue  # type: ignore[method-assign]
    processor.create_task = (  # type: ignore[method-assign]
        lambda coroutine, name=None: asyncio.get_running_loop().create_task(coroutine)
    )
    rig.pump = asyncio.get_running_loop().create_task(pump())  # type: ignore[attr-defined]
    return rig


def _processor(
    mode: str, policy: FillerPolicy | None = None, session_id: str = "test"
) -> tuple[FormConversationProcessor, list[Any]]:
    rig = _rig(mode, policy, session_id)
    return rig.processor, rig.sent


def _spoken(sent: list[Any]) -> list[str]:
    return [frame.text for frame in sent if isinstance(frame, TTSSpeakFrame)]


def _fillers(sent: list[Any]) -> list[dict[str, Any]]:
    return [
        frame.message
        for frame in sent
        if isinstance(frame, OutputTransportMessageUrgentFrame)
        and frame.message["type"] == "assistant_filler"
    ]


def _fake_rag_engine(
    monkeypatch: pytest.MonkeyPatch,
    *,
    seconds: float,
    error: FormMitraError | None = None,
) -> None:
    def fake_process_message(
        session_id: str, *, message: str, turn_id: str, on_activity: Any, **_: Any
    ) -> dict[str, Any]:
        on_activity(Activity(turn_id, Op.RAG, "started"))
        time.sleep(seconds / 2)
        on_activity(Activity(turn_id, Op.RAG, "composing"))
        time.sleep(seconds / 2)
        if error is not None:
            raise error
        return {
            "reply": "Aadhaar is optional.",
            "revision": 0,
            "changes": [],
            "state": {"active_field": None},
            "source": None,
        }

    monkeypatch.setattr(voice, "get_state", lambda _session_id: {"revision": 0})
    monkeypatch.setattr(voice, "process_message", fake_process_message)


def _controller(
    policy: FillerPolicy = FAST_POLICY, is_current: Any = lambda: True
) -> tuple[FillerController, list[tuple[str, int, Op]]]:
    spoken: list[tuple[str, int, Op]] = []
    used: list[Clip] = []

    async def speak(text: str, tier: int, op: Op) -> None:
        spoken.append((text, tier, op))

    def pick(step: Any, subject: Any, from_subject: Any) -> str | None:
        clip = pick_clip(
            step,
            subject,
            "en",
            from_subject=from_subject,
            used_this_turn=tuple(used),
        )
        if clip is None:
            return None
        used.append(clip)
        return clip.text

    controller = FillerController(
        turn_id="t1",
        policy=policy,
        is_current=is_current,
        speak=speak,
        pick=pick,
    )
    return controller, spoken


def test_deterministic_field_turn_before_first_slot_plays_no_filler() -> None:
    session_id = create_session()["session_id"]
    start_application(
        session_id,
        turn_id="start",
        idempotency_key="start",
        expected_revision=0,
        consent=True,
    )

    async def scenario() -> list[Any]:
        processor, sent = _processor("activity", FAST_POLICY, session_id)
        await processor._handle_final_transcript("constituency.state_ut=Karnataka")
        await asyncio.sleep(0.4)
        assert processor._filler is not None
        assert processor._filler.stop_reason == "answer_ready"
        return sent

    sent = asyncio.run(scenario())
    assert _fillers(sent) == []
    assert any(isinstance(frame, TTSSpeakFrame) for frame in sent)


def test_rag_turn_answered_before_first_slot_plays_no_filler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_rag_engine(monkeypatch, seconds=0.0)

    async def scenario() -> list[Any]:
        processor, sent = _processor(
            "activity",
            dataclasses.replace(FAST_POLICY, schedule_s=(0.15, 0.3, 0.45)),
        )
        await processor._handle_final_transcript("Is Aadhaar mandatory?")
        await asyncio.sleep(0.3)
        return sent

    assert _fillers(asyncio.run(scenario())) == []


def test_slow_rag_turn_plays_ack_then_doing_until_answer_ready() -> None:
    async def scenario() -> list[tuple[str, int, Op]]:
        controller, spoken = _controller(
            dataclasses.replace(FAST_POLICY, schedule_s=(0.05, 0.15, 0.4))
        )
        controller.start()
        controller.on_activity(Activity("t1", Op.RAG, "started"))
        await asyncio.sleep(0.1)
        assert len(spoken) == 1
        controller.on_activity(Activity("t1", Op.RAG, "composing"))
        await asyncio.sleep(0.12)
        controller.answer_ready()
        await asyncio.sleep(0.4)
        return spoken

    spoken = asyncio.run(scenario())
    assert [(tier, op) for _, tier, op in spoken] == [(0, Op.RAG), (1, Op.RAG)]
    assert spoken[0][0] != spoken[1][0]
    assert "Form six" in spoken[1][0]


def test_filler_cap_limits_the_turn_even_with_slots_left() -> None:
    async def scenario() -> list[tuple[str, int, Op]]:
        controller, spoken = _controller(
            dataclasses.replace(
                FAST_POLICY, schedule_s=(0.03, 0.06, 0.09), max_fillers=2
            )
        )
        controller.start()
        controller.on_activity(Activity("t1", Op.RAG, "started"))
        await asyncio.sleep(0.3)
        return spoken

    spoken = asyncio.run(scenario())
    assert len(spoken) == 2
    assert len({text for text, _, _ in spoken}) == 2


def test_stale_generation_never_plays_a_filler() -> None:
    async def scenario() -> list[tuple[str, int, Op]]:
        controller, spoken = _controller(is_current=lambda: False)
        controller.start()
        controller.on_activity(Activity("t1", Op.RAG, "started"))
        await asyncio.sleep(0.1)
        return spoken

    assert asyncio.run(scenario()) == []


def test_barge_in_cancels_pending_activity_filler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_rag_engine(monkeypatch, seconds=0.2)

    async def scenario() -> tuple[list[Any], str | None]:
        processor, sent = _processor(
            "activity",
            dataclasses.replace(FAST_POLICY, schedule_s=(0.1, 0.2, 0.3)),
        )
        await processor._handle_final_transcript("Is Aadhaar mandatory?")
        await asyncio.sleep(0.03)
        await processor.process_frame(
            UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.35)
        assert processor._filler is not None
        return sent, processor._filler.stop_reason

    sent, reason = asyncio.run(scenario())
    assert _fillers(sent) == []
    assert reason == "barge_in"


def test_engine_exception_cancels_remaining_fillers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_rag_engine(
        monkeypatch,
        seconds=0.04,
        error=FormMitraError("RAG_AGENT_FAILED", "Guidance is unavailable."),
    )

    async def scenario() -> tuple[list[Any], str | None]:
        processor, sent = _processor("activity", FAST_POLICY)
        await processor._handle_final_transcript("Is Aadhaar mandatory?")
        await asyncio.sleep(0.3)
        assert processor._filler is not None
        return sent, processor._filler.stop_reason

    sent, reason = asyncio.run(scenario())
    fillers = _fillers(sent)
    assert [filler["tier"] for filler in fillers] == [1]
    assert fillers[0]["op"] == "generic"
    assert reason == "error"
    speak_frames = [frame for frame in sent if isinstance(frame, TTSSpeakFrame)]
    assert speak_frames[0].text == fillers[0]["text"]
    assert speak_frames[0].append_to_context is False


def test_off_mode_speaks_no_filler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_rag_engine(monkeypatch, seconds=0.15)
    monkeypatch.setattr(
        voice,
        "settings",
        dataclasses.replace(voice.settings, voice_filler_delay_ms=20),
    )

    async def scenario() -> list[Any]:
        processor, sent = _processor("off")
        await processor._handle_final_transcript("Why is Aadhaar asked for?")
        await asyncio.sleep(0.3)
        return sent

    assert _fillers(asyncio.run(scenario())) == []


def test_legacy_mode_keeps_single_keyword_filler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_rag_engine(monkeypatch, seconds=0.15)
    monkeypatch.setattr(
        voice,
        "settings",
        dataclasses.replace(voice.settings, voice_filler_delay_ms=20),
    )

    async def scenario() -> list[Any]:
        processor, sent = _processor("legacy")
        await processor._handle_final_transcript("Why is Aadhaar asked for?")
        await asyncio.sleep(0.3)
        assert processor._filler is None
        return sent

    fillers = _fillers(asyncio.run(scenario()))
    assert fillers == [
        {
            "type": "assistant_filler",
            "generation": 0,
            "text": context_filler("Why is Aadhaar asked for?"),
            "delay_ms": 20,
        }
    ]


def test_answer_queues_behind_released_filler_outside_llm_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_rag_engine(monkeypatch, seconds=0.08)

    async def scenario() -> list[Any]:
        rig = _rig("activity", FAST_POLICY)
        await rig.processor._handle_final_transcript("Is Aadhaar mandatory?")
        await asyncio.sleep(0.25)
        return rig.sent

    sent = asyncio.run(scenario())
    spoken = _spoken(sent)
    fillers = _fillers(sent)
    assert [filler["tier"] for filler in fillers] == [1]
    assert spoken[0] == fillers[0]["text"]
    assert spoken[1:] == split_for_tts("Aadhaar is optional.")
    message_at = sent.index(
        next(f for f in sent if isinstance(f, OutputTransportMessageUrgentFrame)
             and f.message["type"] == "assistant_filler")
    )
    assert isinstance(sent[message_at + 1], TTSSpeakFrame)
    assert all(
        frame.append_to_context is False
        for frame in sent
        if isinstance(frame, TTSSpeakFrame)
    )


def test_unstarted_filler_is_dropped_when_answer_becomes_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_rag_engine(monkeypatch, seconds=0.06)

    async def scenario() -> list[Any]:
        rig = _rig("activity", FAST_POLICY)
        rig.gate.clear()
        await rig.processor._handle_final_transcript("Is Aadhaar mandatory?")
        await asyncio.sleep(0.15)
        assert rig.processor._filler is not None
        assert len(rig.processor._filler.spoken) == 1
        rig.gate.set()
        await asyncio.sleep(0.05)
        return rig.sent

    sent = asyncio.run(scenario())
    assert _fillers(sent) == []
    assert _spoken(sent) == split_for_tts("Aadhaar is optional.")
    result = next(
        f.message for f in sent
        if isinstance(f, OutputTransportMessageUrgentFrame)
        and f.message["type"] == "turn_result"
    )
    assert result["latency"]["filler_emitted"] is False


def test_generation_change_drops_queued_speech_from_old_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_rag_engine(monkeypatch, seconds=0.0)

    async def scenario() -> list[Any]:
        rig = _rig(
            "activity",
            dataclasses.replace(FAST_POLICY, schedule_s=(1.0, 2.0, 3.0)),
        )
        rig.gate.clear()
        await rig.processor._handle_final_transcript("Is Aadhaar mandatory?")
        await asyncio.sleep(0.05)
        await rig.processor.process_frame(
            UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        rig.gate.set()
        await asyncio.sleep(0.05)
        return rig.sent

    assert _spoken(asyncio.run(scenario())) == []


def test_next_filler_waits_for_bot_playback_to_finish() -> None:
    async def scenario() -> list[tuple[float, int]]:
        speech = SpeechState()
        spoken: list[tuple[float, int]] = []
        loop = asyncio.get_running_loop()
        started = loop.time()

        async def speak(text: str, tier: int, op: Op) -> None:
            spoken.append((loop.time() - started, tier))

        controller = FillerController(
            turn_id="t1",
            policy=dataclasses.replace(
                FAST_POLICY, schedule_s=(0.03, 0.2, 0.3), max_fillers=2
            ),
            is_current=lambda: True,
            speak=speak,
            pick=lambda step, subject, previous: f"line {step}",
            wait_idle=speech.wait_idle,
        )
        speech.on_bot_started()
        controller.start()
        controller.on_activity(Activity("t1", Op.RAG, "started"))
        await asyncio.sleep(0.08)
        assert spoken == []
        speech.on_bot_stopped()
        await asyncio.sleep(0.02)
        assert len(spoken) == 1
        speech.on_bot_started()
        await asyncio.sleep(0.18)  # Slot 2 (0.2 s) is due but must wait.
        assert len(spoken) == 1
        speech.on_bot_stopped()
        await asyncio.sleep(0.03)
        controller.cancel("test")
        return spoken

    spoken = asyncio.run(scenario())
    assert [tier for _, tier in spoken] == [0, 1]
    assert spoken[0][0] >= 0.08
    assert spoken[1][0] >= 0.28


def test_released_speech_without_playback_does_not_block_forever() -> None:
    async def scenario() -> float:
        speech = SpeechState(pending_timeout_s=0.05)
        loop = asyncio.get_running_loop()
        speech.mark_released("filler")
        started = loop.time()
        await asyncio.wait_for(speech.wait_idle(), 1)
        return loop.time() - started

    assert 0.04 <= asyncio.run(scenario()) < 0.5


def test_bot_speaking_frames_drive_speech_state() -> None:
    async def scenario() -> list[bool]:
        rig = _rig("activity", FAST_POLICY)
        state = rig.processor._speech_state
        observed = [state.idle]
        await rig.processor.process_frame(
            BotStartedSpeakingFrame(), FrameDirection.UPSTREAM
        )
        observed.append(state.idle)
        await rig.processor.process_frame(
            BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM
        )
        observed.append(state.idle)
        return observed

    assert asyncio.run(scenario()) == [True, False, True]


def test_speech_queue_drops_by_generation_and_kind() -> None:
    queue = SpeechQueue()
    old_filler = queue.queue_filler(1, "old filler")
    old_answer = queue.queue_answer(1, ["old answer"])[0]
    filler = queue.queue_filler(2, "filler")
    answer = queue.queue_answer(2, ["answer"])[0]

    assert queue.cancel_unstarted(2) == 1
    assert queue.cancel_generation(2) == 2
    assert queue.mark_started(filler) is None
    assert queue.mark_started(old_filler) is None
    assert queue.mark_started(old_answer) is None
    released = queue.mark_started(answer)
    assert released is not None and released.kind == "answer"
    assert queue.mark_started(answer) is None


OUTCOME_CLAIMS = re.compile(
    r"\b(done|saved|updated|submitted|complete[d]?|finished|found|ready|"
    r"ho gaya|ho gayi|save|submit|mil gaya|pura|tayaar hai)\b",
    re.IGNORECASE,
)


def test_clip_library_has_no_outcome_claims_and_stays_short() -> None:
    for clip in CLIPS:
        assert not OUTCOME_CLAIMS.search(clip.text), clip.id
        # Spec 07 table lines run up to about 19 words ("taking longer").
        assert len(clip.text.split()) <= 20, clip.id
        assert not re.search(r"\d", clip.text), clip.id


def test_ack_has_two_variants_per_language() -> None:
    for lang in ("en", "hi"):
        texts = {c.text for c in CLIPS if (c.step, c.lang) == ("ack", lang)}
        assert len(texts) == 2, lang


def test_session_recent_clips_rotate_across_turns() -> None:
    recent: list[str] = []
    picked = []
    for _ in range(3):
        clip = pick_clip("ack", None, "en", session_recent=tuple(recent))
        assert clip is not None
        recent.append(clip.id)
        picked.append(clip.id)
    assert picked[0] != picked[1]
    assert picked[2] == picked[0]


@pytest.mark.parametrize(
    ("stt_language", "transcript", "expected"),
    [
        ("hi-IN", "What documents do I need?", "hi"),
        ("en-IN", "What documents do I need?", "en"),
        (None, "मुझे कौन से दस्तावेज़ चाहिए?", "hi"),
        (None, "Mujhe kaun se documents chahiye?", "hi"),
        (None, "What documents do I need?", "en"),
        ("ta-IN", "What documents do I need?", "en"),
        ("mr-IN", "मला कोणती कागदपत्रे लागतील?", "hi"),
    ],
)
def test_turn_language_prefers_stt_then_script_then_keywords(
    stt_language: str | None, transcript: str, expected: str
) -> None:
    assert turn_language(stt_language, transcript) == expected


def test_language_switch_between_turns_changes_clip_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipecat.transcriptions.language import Language

    _fake_rag_engine(monkeypatch, seconds=0.06)

    async def scenario() -> list[dict[str, Any]]:
        rig = _rig("activity", FAST_POLICY)
        await rig.processor._handle_final_transcript(
            "Is Aadhaar mandatory?", Language.EN_IN
        )
        await asyncio.sleep(0.15)
        await rig.processor._handle_final_transcript(
            "क्या आधार ज़रूरी है?", Language.HI_IN
        )
        await asyncio.sleep(0.15)
        return _fillers(rig.sent)

    fillers = asyncio.run(scenario())
    assert [(filler["lang"], filler["clip_id"]) for filler in fillers] == [
        ("en", "generic.ack.en.1"),
        ("hi", "generic.ack.hi.1"),
    ]


def _metrics(sent: list[Any]) -> list[dict[str, Any]]:
    return [
        frame.message
        for frame in sent
        if isinstance(frame, OutputTransportMessageUrgentFrame)
        and frame.message["type"] == "filler_metrics"
    ]


async def _play_through_tts(
    speech: list[TTSSpeakFrame], telemetry: FillerTelemetry, seconds: float = 0.5
) -> list[Any]:
    """Simulated TTS: one started frame and one audio chunk per speak frame, in order."""
    processor = VoiceLatencyProcessor(TurnLatency(), telemetry)
    out: list[Any] = []

    async def record(frame: Any, direction: Any = None, callback: Any = None) -> None:
        out.append(frame)

    processor.push_frame = record  # type: ignore[method-assign]
    for index, _ in enumerate(speech):
        context_id = f"ctx-{index}"
        await processor.process_frame(
            TTSStartedFrame(context_id=context_id), FrameDirection.DOWNSTREAM
        )
        audio = TTSAudioRawFrame(bytes(int(seconds * 48000)), 24000, 1)
        audio.context_id = context_id
        await processor.process_frame(audio, FrameDirection.DOWNSTREAM)
    return out


def test_assistant_filler_event_carries_ui_contract_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_rag_engine(monkeypatch, seconds=0.08)

    async def scenario() -> list[dict[str, Any]]:
        rig = _rig("activity", FAST_POLICY)
        await rig.processor._handle_final_transcript("Is Aadhaar mandatory?", "en-IN")
        await asyncio.sleep(0.25)
        return _fillers(rig.sent)

    filler = asyncio.run(scenario())[0]
    assert set(filler) == {
        "type", "generation", "text", "delay_ms", "turn_id", "tier",
        "op", "phase", "clip_id", "lang", "mode",
    }
    assert (filler["op"], filler["phase"], filler["lang"]) == (
        "generic", "started", "en"
    )
    assert filler["clip_id"] == "generic.ack.en.1"


def test_answer_audio_emits_turn_metrics_attributed_by_speech_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_rag_engine(monkeypatch, seconds=0.08)

    async def scenario() -> tuple[list[Any], list[Any]]:
        rig = _rig("activity", FAST_POLICY)
        await rig.processor._handle_final_transcript("Is Aadhaar mandatory?", "en-IN")
        await asyncio.sleep(0.25)
        speech = [f for f in rig.sent if isinstance(f, TTSSpeakFrame)]
        return rig.sent, await _play_through_tts(speech, rig.processor.telemetry)

    sent, out = asyncio.run(scenario())
    assert _metrics(sent) == []
    [metrics] = _metrics(out)
    assert metrics["turn_id"].startswith("voice-1-")
    assert (metrics["op"], metrics["lang"], metrics["stop_reason"]) == (
        "rag", "en", "answer_ready",
    )
    assert metrics["filler_count"] == 1
    assert metrics["clip_ids"] == ["generic.ack.en.1"]
    assert 15 <= metrics["filler_fire_ms"][0] < 80
    assert metrics["first_filler_audio_ms"] <= metrics["first_answer_audio_ms"]
    assert metrics["rag_start_to_first_filler_audio_ms"] is not None
    # The fake answer lands ~60 ms after the filler: it queues behind it, and that
    # gap is the "grace too short" signal.
    assert metrics["answer_behind_filler"] is True
    assert metrics["late_filler"] is True
    assert metrics["barge_in_during_filler"] is False
    assert not any(isinstance(value, str) and "Aadhaar" in value for value in metrics.values())


def test_error_turn_emits_metrics_once_with_error_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_rag_engine(
        monkeypatch,
        seconds=0.04,
        error=FormMitraError("RAG_AGENT_FAILED", "Guidance is unavailable."),
    )

    async def scenario() -> list[dict[str, Any]]:
        rig = _rig("activity", FAST_POLICY)
        await rig.processor._handle_final_transcript("Is Aadhaar mandatory?")
        await asyncio.sleep(0.2)
        await rig.processor.process_frame(
            UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        return _metrics(rig.sent)

    [metrics] = asyncio.run(scenario())
    assert metrics["stop_reason"] == "error"
    assert metrics["filler_count"] == 1
    assert metrics["first_answer_audio_ms"] is None


def test_telemetry_flags_late_filler_answer_wait_and_barge_in_during_filler() -> None:
    telemetry = FillerTelemetry()
    telemetry.start_turn("t1", now=0.0, lang="en")
    telemetry.rag_started("t1", now=0.01)
    telemetry.released("filler", "t1", now=1.0, clip_id="rag.first.en.1")
    telemetry.answer_ready("t1", now=1.2, reason="answer_ready")
    telemetry.released("answer", "t1", now=1.2)
    telemetry.tts_started("ctx-filler")
    assert telemetry.audio("ctx-filler", seconds=2.0, now=1.3) is None
    telemetry.tts_started("ctx-answer")
    snapshot = telemetry.audio("ctx-answer", seconds=3.0, now=1.9)

    assert snapshot is not None
    assert snapshot["late_filler"] is True
    assert snapshot["answer_behind_filler"] is True
    assert snapshot["answer_wait_ms"] == 700
    assert snapshot["rag_start_to_first_filler_audio_ms"] == 1290
    assert telemetry.finish("t1") is None

    telemetry.start_turn("t2", now=10.0, lang="hi")
    telemetry.released("filler", "t2", now=10.5)
    telemetry.tts_started("ctx-2")
    telemetry.audio("ctx-2", seconds=2.0, now=10.6)
    assert telemetry.barge_in(now=11.0) == "filler"
    assert telemetry.finish("t2", "barge_in")["barge_in_during_filler"] is True

    telemetry.start_turn("t3", now=20.0, lang="en")
    telemetry.released("answer", "t3", now=20.1)
    telemetry.tts_started("ctx-3")
    telemetry.audio("ctx-3", seconds=1.0, now=20.2)
    assert telemetry.barge_in(now=20.5) == "answer"


def test_ui_events_are_sent_after_turn_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event = {
        "type": "agent_action",
        "turn_id": "t",
        "tool": "propose_field_values",
        "status": "ok",
    }

    def fake_process_message(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "reply": "Thanks.",
            "revision": 1,
            "changes": [],
            "state": {"active_field": None},
            "source": None,
            "ui_events": [event],
        }

    monkeypatch.setattr(voice, "get_state", lambda _id: {"revision": 0})
    monkeypatch.setattr(voice, "process_message", fake_process_message)

    async def scenario() -> list[Any]:
        rig = _rig("activity", FAST_POLICY)
        await rig.processor._handle_final_transcript("Goa")
        await asyncio.sleep(0.1)
        return rig.sent

    sent = asyncio.run(scenario())
    types = [
        f.message["type"]
        for f in sent
        if isinstance(f, OutputTransportMessageUrgentFrame)
    ]
    assert types.index("agent_action") > types.index("turn_result")


@pytest.mark.parametrize("mode", ["legacy", "activity"])
def test_streamed_reply_sentences_are_spoken_once_before_the_turn_ends(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    initialize_database()
    spoken_before_return: list[list[str]] = []

    def fake_process_message(
        *_args: Any, on_reply_sentence: Any, **_kwargs: Any
    ) -> dict[str, Any]:
        on_reply_sentence("Form 6 is for new voters.")
        spoken_before_return.append(_spoken(rig.sent))
        return {
            "reply": "Form 6 is for new voters. Which state do you live in?",
            "revision": 1,
            "changes": [],
            "state": {"active_field": None},
            "source": None,
        }

    monkeypatch.setattr(voice, "get_state", lambda _id: {"revision": 0})
    monkeypatch.setattr(voice, "process_message", fake_process_message)

    async def scenario() -> list[Any]:
        nonlocal rig
        rig = _rig(mode, FAST_POLICY)
        await rig.processor._handle_final_transcript("what is Form 6")
        await asyncio.sleep(0.2)
        return rig.sent

    rig: Any = None
    sent = asyncio.run(scenario())
    # The first sentence reached TTS while the agent was still running.
    assert spoken_before_return == [["Form 6 is for new voters."]]
    assert _spoken(sent) == [
        "Form 6 is for new voters.",
        "Which state do you live in?",
    ]


def test_mic_gate_silences_user_audio_while_the_bot_speaks() -> None:
    from pipecat.frames.frames import InputAudioRawFrame

    async def scenario() -> list[bytes]:
        gate = voice.BotSpeechMicGate(tail_s=0.0)
        heard: list[bytes] = []

        async def record(frame: Any, direction: Any = None) -> None:
            if isinstance(frame, InputAudioRawFrame):
                heard.append(frame.audio)

        gate.push_frame = record  # type: ignore[method-assign]
        up = FrameDirection.UPSTREAM
        down = FrameDirection.DOWNSTREAM

        def audio() -> InputAudioRawFrame:
            return InputAudioRawFrame(b"\x01\x02", 16000, 1)

        await gate.process_frame(audio(), down)
        await gate.process_frame(BotStartedSpeakingFrame(), up)
        await gate.process_frame(audio(), down)
        await gate.process_frame(BotStoppedSpeakingFrame(), up)
        await gate.process_frame(audio(), down)
        return heard

    heard = asyncio.run(scenario())
    assert heard == [b"\x01\x02", b"\x00\x00", b"\x01\x02"]
