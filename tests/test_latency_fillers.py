"""Stream 07 section 1.1: fixed filler schedule and tool-aware wording."""

from __future__ import annotations

import asyncio
import heapq
import itertools
import re
import time
from typing import Any

import pytest
from pipecat.frames.frames import (
    OutputTransportMessageUrgentFrame,
    TTSSpeakFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from backend.app import voice
from backend.app.activity import Activity, Op
from backend.app.filler import FillerController, FillerPolicy, SpeechState
from backend.app.filler_clips import CLIPS, Clip, pick_clip
from backend.app.turn_control import LockingTurnGate
from backend.app.voice import FormConversationProcessor, TurnLatency

SUBJECTS = ("policy_docs", "form_record", None)
OUTCOME_WORDS = re.compile(
    r"\b(saved?|done|updated?|found|ho gaya|ho gayi|save kar diya)\b",
    re.IGNORECASE,
)


class FakeClock:
    """Virtual time for the event loop: no real sleeping."""

    def __init__(self) -> None:
        self.now = 0.0
        self._waiters: list[tuple[float, int, asyncio.Future[None]]] = []
        self._ids = itertools.count()

    def time(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[None] = loop.create_future()
        heapq.heappush(
            self._waiters, (self.now + max(0.0, delay), next(self._ids), future)
        )
        await future

    async def _yield(self) -> None:
        for _ in range(20):
            await asyncio.sleep(0)

    async def advance_to(self, target: float) -> None:
        await self._yield()
        while self._waiters and self._waiters[0][0] <= target:
            deadline, _, future = heapq.heappop(self._waiters)
            if future.done():
                continue
            self.now = max(self.now, deadline)
            future.set_result(None)
            await self._yield()
        self.now = max(self.now, target)
        await self._yield()


class Harness:
    """A controller on a fake clock. Each line "plays" for `play_s` seconds."""

    def __init__(
        self, *, max_fillers: int = 5, play_s: float = 0.0, lang: str = "en"
    ) -> None:
        self.clock = FakeClock()
        self.play_s = play_s
        self.play_until = 0.0
        self.times: list[float] = []
        self.clips: list[Clip] = []
        self.controller = FillerController(
            turn_id="t1",
            policy=FillerPolicy(max_fillers=max_fillers),
            is_current=lambda: True,
            speak=self._speak,
            pick=lambda step, subject, previous: self._pick(
                step, subject, previous, lang
            ),
            wait_idle=self._wait_idle,
            clock=self.clock.time,
            sleep=self.clock.sleep,
        )

    def _pick(self, step: Any, subject: Any, previous: Any, lang: Any) -> Any:
        clip = pick_clip(
            step,
            subject,
            lang,
            from_subject=previous,
            used_this_turn=tuple(self.clips),
        )
        if clip is None:
            return None
        self.clips.append(clip)
        return clip.text

    async def _speak(self, text: str, tier: int, op: Op) -> None:
        self.times.append(self.clock.now)
        self.play_until = self.clock.now + self.play_s

    async def _wait_idle(self) -> None:
        while self.clock.now < self.play_until:
            await self.clock.sleep(self.play_until - self.clock.now)

    def activity(self, op: Op) -> None:
        self.controller.on_activity(Activity("t1", op, "started"))

    async def at(self, seconds: float) -> None:
        await self.clock.advance_to(seconds)

    def steps(self) -> list[tuple[str, Any]]:
        return [(clip.step, clip.subject) for clip in self.clips]


def _run(scenario: Any) -> Any:
    return asyncio.run(scenario())


# 1. Clip table ---------------------------------------------------------------


@pytest.mark.parametrize("lang", ["en", "hi"])
def test_every_step_has_clips_without_outcome_words(lang: Any) -> None:
    for subject in SUBJECTS:
        for step in ("doing", "still"):
            assert pick_clip(step, subject, lang) is not None, (step, subject)
    assert pick_clip("ack", None, lang) is not None
    for source, target in (
        ("policy_docs", "form_record"),
        ("form_record", "policy_docs"),
    ):
        assert pick_clip("transition", target, lang, from_subject=source)
    spec_clips = [clip for clip in CLIPS if clip.lang == lang]
    assert spec_clips
    for clip in spec_clips:
        assert not OUTCOME_WORDS.search(clip.text), clip.id


def test_spec_table_lines_are_present_verbatim() -> None:
    texts = {clip.text for clip in CLIPS}
    assert "Going through the Form six guidance documents." in texts
    assert "Checking your form details." in texts
    assert "Form six ki guidance documents dekh rahe hain." in texts
    assert (
        "I've checked your form details, "
        "now I'm looking at the guidance documents."
        in texts
    )
    assert (
        "Guidance documents dekh liye, "
        "ab aapke form ki details check kar rahe hain."
    ) in texts


# 2. Schedule -----------------------------------------------------------------


def test_slow_turn_gets_fillers_at_3_6_and_9_seconds() -> None:
    async def scenario() -> list[float]:
        h = Harness()
        h.controller.start()
        await h.at(1.0)
        h.activity(Op.RAG)
        await h.at(10.0)
        h.controller.answer_ready()
        await h.at(15.0)
        return h.times

    assert _run(scenario) == [3.0, 6.0, 9.0]


def test_answer_at_5_seconds_keeps_only_the_first_filler() -> None:
    async def scenario() -> list[float]:
        h = Harness()
        h.controller.start()
        await h.at(5.0)
        h.controller.answer_ready()
        await h.at(15.0)
        return h.times

    assert _run(scenario) == [3.0]


def test_answer_at_2_seconds_plays_no_filler() -> None:
    async def scenario() -> list[float]:
        h = Harness()
        h.controller.start()
        await h.at(2.0)
        h.controller.answer_ready()
        await h.at(15.0)
        return h.times

    assert _run(scenario) == []


def test_slot_due_while_a_filler_plays_waits_for_it() -> None:
    async def scenario() -> list[float]:
        h = Harness(play_s=3.5)
        h.controller.start()
        await h.at(8.0)
        return h.times

    # The 3 s line plays until 6.5 s; the 6 s slot follows right after it.
    assert _run(scenario) == [3.0, 6.5]


# 3. Slot 2 wording ------------------------------------------------------------


@pytest.mark.parametrize(
    ("op", "subject", "needle"),
    [
        (Op.RAG, "policy_docs", "Form six guidance documents"),
        (Op.FORM_TOOL, "form_record", "your form details"),
        (None, None, "Still working on it"),
    ],
)
def test_slot_two_names_the_running_subject(
    op: Op | None, subject: Any, needle: str
) -> None:
    async def scenario() -> Harness:
        h = Harness()
        h.controller.start()
        if op is not None:
            await h.at(1.0)
            h.activity(op)
        await h.at(6.5)
        return h

    h = _run(scenario)
    assert h.steps()[:2] == [("ack", None), ("doing", subject)]
    assert needle in h.clips[1].text


# 4. Still vs transition at slot 3 --------------------------------------------


def test_same_subject_at_9_seconds_is_a_still_line() -> None:
    async def scenario() -> Harness:
        h = Harness()
        h.controller.start()
        await h.at(1.0)
        h.activity(Op.RAG)
        await h.at(9.5)
        return h

    h = _run(scenario)
    assert h.steps()[2] == ("still", "policy_docs")
    assert "still going through the guidance documents" in h.clips[2].text


def test_change_before_9_seconds_makes_slot_three_a_transition() -> None:
    async def scenario() -> Harness:
        h = Harness()
        h.controller.start()
        await h.at(1.0)
        h.activity(Op.RAG)
        await h.at(7.0)
        h.activity(Op.FORM_TOOL)
        await h.at(9.5)
        return h

    h = _run(scenario)
    assert h.steps() == [
        ("ack", None),
        ("doing", "policy_docs"),
        ("transition", "form_record"),
    ]
    assert h.clips[2].from_subject == "policy_docs"
    assert h.times == [3.0, 6.0, 9.0]


def test_no_transition_before_slot_two() -> None:
    async def scenario() -> Harness:
        h = Harness()
        h.controller.start()
        await h.at(1.0)
        h.activity(Op.RAG)
        await h.at(2.0)
        h.activity(Op.FORM_TOOL)
        await h.at(6.5)
        return h

    h = _run(scenario)
    # Slot 2 simply names the current subject.
    assert h.steps() == [("ack", None), ("doing", "form_record")]


def test_tool_starting_after_generic_slot_two_is_named_with_doing() -> None:
    async def scenario() -> Harness:
        h = Harness()
        h.controller.start()
        await h.at(6.5)
        h.activity(Op.RAG)
        await h.at(9.5)
        return h

    h = _run(scenario)
    assert h.steps() == [
        ("ack", None),
        ("doing", None),
        ("doing", "policy_docs"),
    ]


# Schedule validation ---------------------------------------------------------


class _Settings:
    def __init__(self, schedule: str, cap: int = 5) -> None:
        self.voice_filler_schedule_s = schedule
        self.voice_filler_max = cap


@pytest.mark.parametrize(
    "raw",
    ["", " , ", "nan", "inf", "3,inf", "abc", "3,x", "0,3", "-1", "6,3", "3,3"],
)
def test_bad_schedule_is_rejected_with_the_setting_name(raw: str) -> None:
    with pytest.raises(ValueError, match="VOICE_FILLER_SCHEDULE_S"):
        FillerPolicy.from_settings(_Settings(raw))


def test_default_schedule_parses() -> None:
    policy = FillerPolicy.from_settings(_Settings("3, 6,9"))
    assert policy.schedule_s == (3.0, 6.0, 9.0)


# 5. Transition after all slots -----------------------------------------------


def test_change_after_all_slots_waits_two_seconds_after_last_filler() -> None:
    async def scenario() -> tuple[Harness, list[float]]:
        h = Harness(play_s=1.0)
        h.controller.start()
        await h.at(1.0)
        h.activity(Op.RAG)
        await h.at(9.5)
        assert len(h.times) == 3
        h.activity(Op.FORM_TOOL)  # The 9 s line finishes playing at 10 s.
        await h.at(11.5)
        before = len(h.times)
        await h.at(12.5)
        return h, [float(before), float(len(h.times))]

    h, counts = _run(scenario)
    assert counts == [3.0, 4.0]
    assert h.times[3] == 12.0
    assert h.steps()[3] == ("transition", "form_record")
    assert h.clips[3].from_subject == "policy_docs"


def test_transitions_respect_the_turn_cap() -> None:
    async def scenario() -> Harness:
        h = Harness(max_fillers=4)
        h.controller.start()
        await h.at(1.0)
        h.activity(Op.RAG)
        await h.at(9.5)
        h.activity(Op.FORM_TOOL)
        await h.at(12.0)
        h.activity(Op.RAG)
        await h.at(30.0)
        return h

    h = _run(scenario)
    assert len(h.clips) == 4


# 6. Same subject twice -------------------------------------------------------


def test_two_rag_calls_in_a_row_are_not_a_transition() -> None:
    async def scenario() -> Harness:
        h = Harness()
        h.controller.start()
        await h.at(1.0)
        h.activity(Op.RAG)
        await h.at(5.0)
        h.activity(Op.RAG)
        await h.at(30.0)
        return h

    h = _run(scenario)
    assert [step for step, _ in h.steps()] == ["ack", "doing", "still"]


def test_generic_activity_does_not_reset_the_subject() -> None:
    async def scenario() -> Harness:
        h = Harness()
        h.controller.start()
        await h.at(1.0)
        h.activity(Op.RAG)
        await h.at(2.0)
        h.activity(Op.GENERIC)
        await h.at(6.5)
        return h

    assert _run(scenario).steps()[1] == ("doing", "policy_docs")


# 7. No repeats within a turn -------------------------------------------------


@pytest.mark.parametrize("lang", ["en", "hi"])
def test_no_line_repeats_within_a_turn(lang: str) -> None:
    async def scenario() -> Harness:
        h = Harness(max_fillers=8, lang=lang)
        h.controller.start()
        await h.at(1.0)
        h.activity(Op.RAG)
        await h.at(9.5)
        for index, op in enumerate((Op.FORM_TOOL, Op.RAG, Op.FORM_TOOL)):
            h.activity(op)
            await h.at(12.0 + 3 * index)
        await h.at(40.0)
        return h

    h = _run(scenario)
    texts = [clip.text for clip in h.clips]
    assert len(texts) == len(set(texts))
    # The third change repeats policy->form wording, which is skipped.
    assert len(texts) == 5


def test_pick_returns_none_when_every_line_was_used() -> None:
    first = pick_clip("doing", "policy_docs", "en")
    assert first is not None
    used = (first,)
    assert pick_clip("doing", "policy_docs", "en", used_this_turn=used) is None


# 12. Fillers never signal answer audio ---------------------------------------


class _SpyGate(LockingTurnGate):
    def __init__(self) -> None:
        super().__init__()
        self.answer_audio: list[str] = []

    def on_answer_audio_started(self, turn_id: str) -> None:
        self.answer_audio.append(turn_id)
        super().on_answer_audio_started(turn_id)


def test_fillers_released_during_the_lock_do_not_call_answer_audio_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(voice, "get_state", lambda _id: {"revision": 0})

    def fake_process_message(*_a: Any, **_k: Any) -> dict[str, Any]:
        time.sleep(0.3)
        return {
            "reply": "Noted.",
            "revision": 0,
            "changes": [],
            "state": {"active_field": None, "awaiting": None},
            "source": None,
        }

    monkeypatch.setattr(voice, "process_message", fake_process_message)

    async def scenario() -> _SpyGate:
        gate = _SpyGate()
        processor = FormConversationProcessor(
            "lf",
            TurnLatency(),
            None,
            filler_mode="activity",
            speech_state=SpeechState(pending_timeout_s=0.02),
            gate=gate,
        )

        async def record(*_a: Any, **_k: Any) -> None:
            return None

        processor.push_frame = record  # type: ignore[method-assign]
        processor.queue_frame = record  # type: ignore[method-assign]
        processor.create_task = (  # type: ignore[method-assign]
            lambda coroutine, name=None: asyncio.get_running_loop().create_task(
                coroutine
            )
        )
        await processor._handle_final_transcript("Is Aadhaar mandatory?")
        turn_id = processor._last_turn_id
        assert gate.locked and turn_id is not None
        generation = processor._active_generation
        queue = processor._speech_queue
        key = queue.queue_filler(
            generation,
            "Working on your request.",
            {"type": "assistant_filler", "turn_id": turn_id},
            turn_id,
        )
        frame = TTSSpeakFrame("Working on your request.")
        frame.metadata[voice.SPEECH_KEY] = key
        await processor._release_speech(frame, FrameDirection.DOWNSTREAM)
        assert gate.locked and gate.answer_audio == []
        key = queue.queue_answer(generation, ["Noted."], turn_id)[0]
        frame = TTSSpeakFrame("Noted.")
        frame.metadata[voice.SPEECH_KEY] = key
        await processor._release_speech(frame, FrameDirection.DOWNSTREAM)
        assert gate.answer_audio == [turn_id]
        await asyncio.sleep(0.4)
        return gate

    _run(scenario)


# Stream 07 sections 1.2 and 1.3: shared clients, prewarm, cached speech ------


@pytest.fixture(autouse=True)
def _database() -> None:
    from backend.app.database import initialize_database

    initialize_database()


def _patch_settings(
    monkeypatch: pytest.MonkeyPatch, module: Any, **changes: Any
) -> None:
    import dataclasses

    monkeypatch.setattr(
        module, "settings", dataclasses.replace(module.settings, **changes)
    )


def test_model_factory_uses_shared_clients_with_keepalive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.app import llm

    seen: dict[str, Any] = {}

    class FakeChat:
        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)

    monkeypatch.setattr(llm, "ChatOpenAI", FakeChat)
    monkeypatch.setattr(llm, "_http_client", None)
    monkeypatch.setattr(llm, "_http_async_client", None)
    _patch_settings(
        monkeypatch,
        llm,
        llm_provider="openai",
        openai_api_key="k",
        llm_keepalive_s=77.0,
    )
    llm.get_chat_model()
    first = seen["http_client"]
    assert isinstance(first, llm.httpx.Client)
    assert isinstance(seen["http_async_client"], llm.httpx.AsyncClient)
    assert first._transport._pool._keepalive_expiry == 77.0
    llm.get_chat_model()
    assert seen["http_client"] is first


def test_cut_short_response_body_is_drained_on_close() -> None:
    from backend.app import llm

    class Body(llm.httpx.SyncByteStream):
        def __init__(self) -> None:
            self.chunks = [b"data: hi\n\n", b"data: [DONE]\n\n", b"0\r\n\r\n"]
            self.read: list[bytes] = []
            self.closed = False

        def __iter__(self) -> Any:
            while self.chunks:
                chunk = self.chunks.pop(0)
                self.read.append(chunk)
                yield chunk

        def close(self) -> None:
            self.closed = True

    cut = Body()
    stream = llm._DrainOnClose(cut)
    for chunk in stream:
        if b"[DONE]" in chunk:
            break  # Where the OpenAI SDK stops reading.
    stream.close()
    assert cut.read[-1] == b"0\r\n\r\n" and cut.closed
    full = Body()
    stream = llm._DrainOnClose(full)
    assert list(stream) == full.read
    full.chunks = [b"next response"]  # Must not be read on close.
    stream.close()
    assert full.chunks == [b"next response"] and full.closed


def test_prewarm_is_rate_limited(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app import llm

    heads: list[str] = []

    class FakeClient:
        def head(self, url: str, **_kwargs: Any) -> None:
            heads.append(url)

    now = [100.0]
    monkeypatch.setattr(llm, "_last_prewarm", None)
    monkeypatch.setattr(llm, "_clock", lambda: now[0])
    monkeypatch.setattr(llm, "shared_http_client", lambda: FakeClient())
    _patch_settings(
        monkeypatch,
        llm,
        llm_provider="openai",
        openai_api_key="k",
        llm_prewarm_on_partial=True,
    )
    llm.prewarm()
    now[0] += 5
    llm.prewarm()
    assert len(heads) == 1
    now[0] += 20
    llm.prewarm()
    assert len(heads) == 2


def test_prewarm_off_or_failing_never_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.app import llm

    class Boom:
        def head(self, *_a: Any, **_k: Any) -> None:
            raise llm.httpx.ConnectError("down")

    monkeypatch.setattr(llm, "_last_prewarm", None)
    monkeypatch.setattr(llm, "shared_http_client", lambda: Boom())
    _patch_settings(
        monkeypatch,
        llm,
        llm_provider="openai",
        openai_api_key="k",
        llm_prewarm_on_partial=True,
    )
    llm.prewarm()
    monkeypatch.setattr(llm, "_last_prewarm", None)
    _patch_settings(monkeypatch, llm, llm_prewarm_on_partial=False)
    llm.prewarm()
    assert llm._last_prewarm is None


def test_split_for_tts_caps_at_a_sentence_boundary() -> None:
    sentence = "This is a sentence of moderate length for the cap test."
    text = " ".join([sentence] * 10)
    phrases = voice.split_for_tts(text)
    spoken = " ".join(phrases)
    assert len(spoken) <= 320
    assert spoken.endswith(".")
    assert spoken == " ".join([sentence] * (len(spoken) // 56 + 1))[
        : len(spoken)
    ]
    short = "Aadhaar is optional. You can skip it."
    assert " ".join(voice.split_for_tts(short)) == short


def test_split_for_tts_cuts_one_endless_sentence_at_a_word() -> None:
    text = "word " * 200
    spoken = " ".join(voice.split_for_tts(text))
    assert len(spoken) <= 320 and spoken.endswith("word.")


def test_cache_key_depends_on_all_four_parts() -> None:
    from backend.app.filler_clips import cache_key

    base = cache_key("a", "v", "en-IN", "m")
    assert base == cache_key("a", "v", "en-IN", "m")
    assert len({
        base,
        cache_key("b", "v", "en-IN", "m"),
        cache_key("a", "w", "en-IN", "m"),
        cache_key("a", "v", "hi-IN", "m"),
        cache_key("a", "v", "en-IN", "n"),
    }) == 5


def test_cached_speech_hit_and_miss(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from backend.app import filler_clips

    monkeypatch.setattr(filler_clips, "AUDIO_CACHE_DIR", tmp_path)
    monkeypatch.setattr(filler_clips, "_audio_memo", {})
    _patch_settings(monkeypatch, filler_clips, tts_audio_cache=True)
    assert filler_clips.cached_speech("Hello there.", "en") is None
    filler_clips.cache_path("Hello there.", "en").write_bytes(b"\x01\x02" * 8)
    # The miss is remembered until the process restarts.
    assert filler_clips.cached_speech("Hello there.", "en") is None
    filler_clips._audio_memo.clear()
    assert filler_clips.cached_speech("Hello there.", "en") == b"\x01\x02" * 8
    assert filler_clips.cached_speech("Hello there.", "hi") is None
    _patch_settings(monkeypatch, filler_clips, tts_audio_cache=False)
    assert filler_clips.cached_speech("Hello there.", "en") is None


def _release_frames(
    monkeypatch: pytest.MonkeyPatch, audio: bytes | None
) -> list[Any]:
    monkeypatch.setattr(voice, "get_state", lambda _id: {"revision": 0})
    monkeypatch.setattr(
        voice, "cached_speech", lambda _text, _lang: audio
    )
    pushed: list[Any] = []

    async def scenario() -> None:
        processor = FormConversationProcessor(
            "cs", TurnLatency(), None, filler_mode="activity"
        )

        async def record(frame: Any, *_a: Any, **_k: Any) -> None:
            pushed.append(frame)

        processor.push_frame = record  # type: ignore[method-assign]
        key = processor._speech_queue.queue_filler(
            processor._active_generation,
            "Working on your request.",
            {"type": "assistant_filler", "turn_id": "t"},
            "t",
        )
        frame = TTSSpeakFrame("Working on your request.")
        frame.metadata[voice.SPEECH_KEY] = key
        await processor._release_speech(frame, FrameDirection.DOWNSTREAM)

    _run(scenario)
    return [
        frame
        for frame in pushed
        if not isinstance(frame, OutputTransportMessageUrgentFrame)
    ]


def test_cached_hit_is_not_sent_to_live_tts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.app.speech_cache import CachedSpeechFrame

    pushed = _release_frames(monkeypatch, b"\x00\x01" * 100)
    assert [type(frame) for frame in pushed] == [CachedSpeechFrame]
    assert not any(isinstance(frame, TTSSpeakFrame) for frame in pushed)


def test_cache_miss_falls_back_to_live_tts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pushed = _release_frames(monkeypatch, None)
    assert len(pushed) == 1 and isinstance(pushed[0], TTSSpeakFrame)


def _release_real_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    kind: str,
    text: str,
    lang: str | None,
    sent_language: str,
) -> list[Any]:
    """Releases one queued line through the real cache lookup."""
    from backend.app import filler_clips

    monkeypatch.setattr(filler_clips, "AUDIO_CACHE_DIR", tmp_path)
    monkeypatch.setattr(filler_clips, "_audio_memo", {})
    _patch_settings(monkeypatch, filler_clips, tts_audio_cache=True)
    for line_lang in ("en", "hi"):
        filler_clips.cache_path(text, line_lang).write_bytes(
            line_lang.encode() * 8
        )
    monkeypatch.setattr(voice, "get_state", lambda _id: {"revision": 0})
    pushed: list[Any] = []

    async def scenario() -> None:
        processor = FormConversationProcessor(
            "cs", TurnLatency(), None, filler_mode="activity"
        )
        processor._tts_language_sent = sent_language

        async def record(frame: Any, *_a: Any, **_k: Any) -> None:
            pushed.append(frame)

        processor.push_frame = record  # type: ignore[method-assign]
        generation = processor._active_generation
        if kind == "filler":
            key = processor._speech_queue.queue_filler(
                generation,
                text,
                {"type": "assistant_filler", "turn_id": "t"},
                "t",
                lang,
            )
        else:
            key = processor._speech_queue.queue_silence(
                "silence_nudge", generation, text, lang
            )
        frame = TTSSpeakFrame(text)
        frame.metadata[voice.SPEECH_KEY] = key
        await processor._release_speech(frame, FrameDirection.DOWNSTREAM)

    _run(scenario)
    return [
        frame
        for frame in pushed
        if not isinstance(frame, OutputTransportMessageUrgentFrame)
    ]


@pytest.mark.parametrize(
    ("lang", "sent", "expected"),
    [
        ("en", "hi-IN", b"en" * 8),
        ("hi", "en-IN", b"hi" * 8),
        ("hinglish", "en-IN", b"hi" * 8),
        ("en", "en-IN", b"en" * 8),
    ],
)
def test_cache_lookup_uses_the_lines_own_language(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    lang: str,
    sent: str,
    expected: bytes,
) -> None:
    from backend.app.speech_cache import CachedSpeechFrame

    pushed = _release_real_cache(
        monkeypatch, tmp_path, "filler", "One moment.", lang, sent
    )
    assert len(pushed) == 1 and isinstance(pushed[0], CachedSpeechFrame)
    assert pushed[0].audio == expected


def test_cached_filler_emits_no_transcript_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from backend.app.speech_cache import CachedSpeechFrame

    pushed = _release_real_cache(
        monkeypatch, tmp_path, "filler", "One moment.", "en", "en-IN"
    )
    assert isinstance(pushed[0], CachedSpeechFrame)
    assert pushed[0].emit_text is False


def test_cached_silence_line_emits_transcript_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from backend.app.speech_cache import CachedSpeechFrame

    pushed = _release_real_cache(
        monkeypatch, tmp_path, "silence", "Are you there?", "en", "hi-IN"
    )
    assert isinstance(pushed[0], CachedSpeechFrame)
    assert pushed[0].emit_text is True and pushed[0].text == "Are you there?"


def _expand(frame: Any) -> list[Any]:
    from backend.app.speech_cache import CachedSpeechProcessor

    pushed: list[Any] = []

    async def scenario() -> None:
        processor = CachedSpeechProcessor()

        async def record(out: Any, *_a: Any, **_k: Any) -> None:
            pushed.append(out)

        processor.push_frame = record  # type: ignore[method-assign]
        processor._FrameProcessor__started = True  # type: ignore[attr-defined]
        await processor.process_frame(frame, FrameDirection.DOWNSTREAM)

    _run(scenario)
    return pushed


def test_cached_speech_processor_text_frame_only_when_requested() -> None:
    from pipecat.frames.frames import TTSTextFrame

    from backend.app.speech_cache import CachedSpeechFrame

    spoken = _expand(
        CachedSpeechFrame(audio=b"\x00" * 8, text="Bye.", emit_text=True)
    )
    texts = [f for f in spoken if isinstance(f, TTSTextFrame)]
    assert [f.text for f in texts] == ["Bye."]
    assert texts[0].append_to_context is False
    silent = _expand(CachedSpeechFrame(audio=b"\x00" * 8, text="Hold on."))
    assert not any(isinstance(f, TTSTextFrame) for f in silent)


def test_cached_speech_processor_brackets_audio_frames() -> None:
    from pipecat.frames.frames import (
        TTSAudioRawFrame,
        TTSStartedFrame,
        TTSStoppedFrame,
    )

    from backend.app.speech_cache import (
        CHUNK_BYTES,
        CachedSpeechFrame,
        CachedSpeechProcessor,
    )

    pushed: list[Any] = []

    async def scenario() -> None:
        processor = CachedSpeechProcessor()

        async def record(frame: Any, *_a: Any, **_k: Any) -> None:
            pushed.append(frame)

        processor.push_frame = record  # type: ignore[method-assign]
        processor._FrameProcessor__started = True  # type: ignore[attr-defined]
        await processor.process_frame(
            CachedSpeechFrame(audio=b"\x00" * (CHUNK_BYTES * 2 + 10)),
            FrameDirection.DOWNSTREAM,
        )

    _run(scenario)
    kinds = [type(frame) for frame in pushed]
    assert kinds[0] is TTSStartedFrame and kinds[-1] is TTSStoppedFrame
    audio = [f for f in pushed if isinstance(f, TTSAudioRawFrame)]
    assert len(audio) == 3
    assert all(f.sample_rate == 24000 and f.num_channels == 1 for f in audio)
    assert len({f.context_id for f in pushed}) == 1


def test_cap_reply_keeps_question_and_cuts_a_long_first_sentence() -> None:
    first = " ".join(["word"] * 80) + "."
    assert len(first) > 300
    capped = voice.cap_reply(f"{first} What is your name?")
    assert len(capped) <= 320 and capped.endswith(" What is your name?")
    assert capped != "What is your name?"


def test_cap_reply_hard_cut_never_exceeds_the_cap() -> None:
    assert len(voice.cap_reply("x" * 400)) <= 320
    assert len(voice.cap_reply("word " * 100)) <= 320


def test_cap_reply_question_longer_than_the_cap() -> None:
    question = " ".join(["why"] * 150) + "?"
    capped = voice.cap_reply(f"Short answer. {question}")
    assert len(capped) <= 320 and capped.startswith("Short answer.")


def test_split_for_tts_splits_on_danda_without_space() -> None:
    assert voice.split_for_tts("यह ठीक है।अब आगे बढ़ें।") == [
        "यह ठीक है।",
        "अब आगे बढ़ें।",
    ]


def test_split_for_tts_empty_text_gives_no_phrases() -> None:
    assert voice.split_for_tts("") == []
    assert voice.split_for_tts("   ") == []


def test_fixed_lines_cover_fillers_silence_and_completion() -> None:
    from backend.app.fixed_speech import (
        PHRASE_REPLY_KEYS,
        WHOLE_REPLY_KEYS,
        fixed_lines,
    )
    from backend.app.replies import REPLIES

    lines = set(fixed_lines())
    for clip in CLIPS:
        assert (clip.text, clip.lang) in lines
    for key in WHOLE_REPLY_KEYS:
        assert (REPLIES[key]["en"], "en") in lines
        assert (REPLIES[key]["hinglish"], "hi") in lines
    for key in PHRASE_REPLY_KEYS:
        for reply_lang, lang in (("en", "en"), ("hinglish", "hi")):
            for phrase in voice.split_for_tts(REPLIES[key][reply_lang]):
                assert (phrase, lang) in lines
    spoken = {text for text, _lang in lines}
    assert REPLIES["session.ended.user"]["en"] not in spoken
    assert REPLIES["complete.ready"]["en"] not in spoken or (
        len(voice.split_for_tts(REPLIES["complete.ready"]["en"])) == 1
    )
    assert not any("{" in text for text, _lang in lines)


def test_render_script_skips_without_key_and_writes_clips(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, capsys: Any
) -> None:
    from scripts import render_audio_cache

    _patch_settings(monkeypatch, render_audio_cache, sarvam_api_key="")
    monkeypatch.setattr("sys.argv", ["render_audio_cache"])
    assert render_audio_cache.main() == 0
    assert "skipping" in capsys.readouterr().out

    calls: list[tuple[str, str, int]] = []

    async def fake(text: str, language: str, rate: int) -> bytes:
        calls.append((text, language, rate))
        if len(calls) == 2:
            raise RuntimeError("boom")
        return b"\x00\x00"

    counts = _run(
        lambda: render_audio_cache.render_all(fake, cache_dir=tmp_path)
    )
    assert counts["failed"] == 1 and counts["rendered"] == len(calls) - 1
    assert {rate for _t, _l, rate in calls} == {24000}
    again = _run(
        lambda: render_audio_cache.render_all(fake, cache_dir=tmp_path)
    )
    assert again["skipped"] == counts["rendered"]


def test_cap_reply_keeps_final_question():
    text = ('Fact one is here. ' * 30) + 'Which date is right?'
    out = voice.cap_reply(text)
    assert len(out) <= 320
    assert out.endswith('Which date is right?')


def test_cap_reply_keeps_submitted_sentence():
    text = ('Detail line here. ' * 30) + 'Form submitted ho gaya.'
    out = voice.cap_reply(text)
    assert len(out) <= 320
    assert out.endswith('submitted ho gaya.')


def test_split_for_tts_splits_on_danda():
    assert voice.split_for_tts('Pehla vaakya\u0964 Doosra vaakya\u0964') == [
        'Pehla vaakya\u0964',
        'Doosra vaakya\u0964',
    ]


def test_cache_key_keeps_normal_pace_keys_and_splits_other_paces() -> None:
    from backend.app.filler_clips import cache_key

    base = cache_key("a", "v", "en-IN", "m")
    assert cache_key("a", "v", "en-IN", "m", 1.0) == base
    assert cache_key("a", "v", "en-IN", "m", 1.15) != base


def test_fixed_lines_include_field_prompts() -> None:
    from backend.app import domain
    from backend.app.fixed_speech import fixed_lines
    from backend.app.replies import field_prompt

    lines = set(fixed_lines())
    for field in domain.FIELDS:
        if field.manual_only:
            continue
        for phrase in voice.split_for_tts(field_prompt(field.field_id)):
            assert (phrase, "en") in lines
