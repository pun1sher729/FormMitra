"""Tests for stream 04: per-turn language."""

from __future__ import annotations

import asyncio
import dataclasses
from typing import Any

import pytest

from backend.app import domain
from backend.app import engine
from backend.app import language
from backend.app import replies
from backend.app.database import connect
from backend.app.database import initialize_database
from backend.app.language import TurnLanguagePolicy
from backend.app.voice_hooks import TurnLanguage


@pytest.fixture(autouse=True)
def _database() -> None:
    initialize_database()


@pytest.fixture(autouse=True)
def _deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        engine,
        "settings",
        dataclasses.replace(engine.settings, form_agent_enabled=False),
    )


def _accept(policy: TurnLanguagePolicy, text: str, stt: Any = None) -> str:
    lang = policy.on_final(text, stt)
    policy.commit(lang)
    return lang.style


def test_detects_english_hinglish_and_devanagari() -> None:
    policy = TurnLanguagePolicy()
    assert _accept(policy, "I want to register as a voter") == "english"
    assert _accept(policy, "mujhe form bharna hai") == "hinglish"
    assert _accept(policy, "मुझे फॉर्म भरना है") == "hindi_devanagari"
    assert _accept(policy, "some words here", "en-IN") == "english"
    assert _accept(policy, "some words here", "hi-IN") == "hinglish"


def test_hinglish_markers_survive_punctuation() -> None:
    assert language.detect("Haan, pehli baar hai.", "en-IN") == (
        "hinglish",
        "markers",
    )


@pytest.mark.parametrize(
    "text", ["Yes, start my draft.", "Yeah, go ahead.", "Yes."]
)
def test_stock_agreement_carries_no_language(text: str) -> None:
    assert language.detect(text, "en-IN") is None


def test_new_session_starts_in_the_configured_style(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        engine,
        "settings",
        dataclasses.replace(engine.settings, default_reply_style="hinglish"),
    )
    state = engine.create_session()
    assert state["response_style"] == "hinglish"
    assert state["response_language"] == "hi-IN"


def test_no_signal_turn_keeps_previous_language() -> None:
    policy = TurnLanguagePolicy()
    _accept(policy, "mujhe batao kya chahiye")
    for text in ("yes", "560068", "Ravi Kiran", "okay"):
        lang = policy.on_final(text, "en-IN")
        assert lang.style == "hinglish"
        assert lang.source == "sticky"
        policy.commit(lang)


def test_explicit_request_locks_the_language() -> None:
    policy = TurnLanguagePolicy()
    assert _accept(policy, "Hindi mein samjhao") == "hinglish"
    assert policy.current().source == "explicit"
    assert _accept(policy, "I would like to continue with my form") == (
        "hinglish"
    )
    assert _accept(policy, "Speak in English") == "english"
    assert _accept(policy, "mujhe batao kya chahiye") == "english"
    assert _accept(policy, "English please") == "english"
    assert _accept(policy, "Hindi mein bolo") == "hinglish"


def test_explicit_request_in_devanagari() -> None:
    assert (
        language.explicit_request("हिंदी में बताओ") == "hindi_devanagari"
    )


def test_follow_turn_off_keeps_first_detected_language() -> None:
    policy = TurnLanguagePolicy(follow_turn=False)
    assert _accept(policy, "mujhe batao kya chahiye") == "hinglish"
    assert _accept(policy, "I want to go on with the form") == "hinglish"
    assert _accept(policy, "Speak in English") == "english"


def test_on_final_has_no_side_effects_for_ignored_speech() -> None:
    policy = TurnLanguagePolicy()
    _accept(policy, "I want to register as a voter")
    policy.on_final("Hindi mein bolo", None)
    policy.on_final("mujhe batao kya chahiye", None)
    assert policy.current().style == "english"
    assert policy.on_final("I need some help here", None).style == "english"


def test_text_turn_runs_policy_and_emits_language_changed_once() -> None:
    session_id = engine.create_session()["session_id"]

    def say(text: str, n: int, **kwargs: Any) -> dict[str, Any]:
        return engine.process_message(
            session_id,
            message=text,
            turn_id=f"t{n}",
            idempotency_key=f"t{n}",
            expected_revision=0,
            **kwargs,
        )

    def changes(result: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            e for e in result["ui_events"] if e["type"] == "language_changed"
        ]

    assert changes(say("What documents are needed?", 1)) == []
    switched = changes(say("mujhe batao kya chahiye", 2))
    assert [e["style"] for e in switched] == ["hinglish"]
    assert switched[0]["tts"] == "hi-IN"
    assert switched[0]["response"] == "hi-IN"
    assert changes(say("mera naam kya hai", 3)) == []
    locked = changes(say("Speak in English", 4))
    assert locked[0]["source"] == "explicit"
    assert locked[0]["locked"] is True
    with connect() as db:
        row = db.execute(
            "SELECT response_language, language_locked FROM sessions "
            "WHERE id=?",
            (session_id,),
        ).fetchone()
    assert (row["response_language"], row["language_locked"]) == ("en-IN", 1)


def test_reply_hinglish_and_fallback() -> None:
    assert replies.reply("confirm.ask", "hinglish", heard="x").startswith(
        "Maine suna"
    )
    assert "Form six" in replies.reply("start_consent_question", "hinglish")
    assert replies.reply("empty_supervisor_prompt", "hinglish") == (
        replies.REPLIES["empty_supervisor_prompt"]["en"]
    )


def test_field_prompt_follows_style() -> None:
    assert replies.field_prompt("dob.date", "english") == (
        domain.FIELD_MAP["dob.date"].prompt
    )
    assert replies.field_prompt("dob.date", "hinglish") != (
        domain.FIELD_MAP["dob.date"].prompt
    )
    assert set(replies.FIELD_PROMPTS_HI) == set(domain.FIELD_MAP)


def test_report_keys_missing_hinglish(capsys: pytest.CaptureFixture) -> None:
    """Warns (never fails) so other streams can merge first."""
    missing = sorted(
        key
        for key, text in replies.REPLIES.items()
        if "hinglish" not in text and key not in replies.UNTRANSLATED_KEYS
    )
    if missing:
        print(f"WARNING: keys without a hinglish reply: {missing}")


class _FakeProcessor:
    def __init__(self) -> None:
        self._language = TurnLanguagePolicy()
        self.frames: list[Any] = []

    async def queue_frame(self, frame: Any) -> None:
        self.frames.append(frame)


def test_apply_tts_language_sends_only_on_change() -> None:
    processor = _FakeProcessor()
    english = language.turn_language_for("english", "stt")
    hindi = language.turn_language_for("hinglish", "markers")

    async def run() -> None:
        await language.apply_tts_language(processor, english)
        await language.apply_tts_language(processor, english)
        await language.apply_tts_language(processor, hindi)
        await language.apply_tts_language(processor, hindi)

    asyncio.run(run())
    sent = [frame.delta.language for frame in processor.frames]
    assert sent == ["en-IN", "hi-IN"]
    assert processor._language.current().style == "hinglish"


def test_canonical_value_is_identical_across_languages() -> None:
    values = []
    for text, lang in (
        ("My pin code is 560068", None),
        (
            "mera pin code hai 560068",
            language.turn_language_for("hinglish", "markers"),
        ),
    ):
        session_id = engine.create_session()["session_id"]
        engine.start_application(
            session_id,
            turn_id="start",
            idempotency_key="start",
            expected_revision=0,
            consent=True,
        )
        with connect() as db:
            db.execute(
                "UPDATE sessions SET active_field='residence.pin' "
                "WHERE id=?",
                (session_id,),
            )
        state = engine.get_state(session_id)
        engine.process_message(
            session_id,
            message=text,
            turn_id="t1",
            idempotency_key="t1",
            expected_revision=state["revision"],
            language=lang,
        )
        with connect() as db:
            row = db.execute(
                "SELECT value_json FROM field_values WHERE session_id=? "
                "AND field_id='residence.pin'",
                (session_id,),
            ).fetchone()
            cand = db.execute(
                "SELECT value_json FROM field_candidates WHERE "
                "session_id=? AND field_id='residence.pin'",
                (session_id,),
            ).fetchone()
        values.append((row or cand)["value_json"])
    assert values[0] == values[1]


def _session() -> str:
    return engine.create_session()["session_id"]


def _say(session_id: str, text: str, n: int, **kwargs: Any) -> dict[str, Any]:
    return engine.process_message(
        session_id,
        message=text,
        turn_id=f"x{n}",
        idempotency_key=f"x{n}",
        expected_revision=kwargs.pop("revision", 0),
        **kwargs,
    )


def _events(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [e for e in result["ui_events"] if e["type"] == "language_changed"]


def test_short_stt_code_alone_does_not_flip() -> None:
    policy = TurnLanguagePolicy()
    _accept(policy, "mujhe batao kya chahiye")
    assert policy.on_final("yes", "en-IN").style == "hinglish"
    policy = TurnLanguagePolicy()
    assert policy.on_final("Ravi", "hi-IN").style == "english"
    assert policy.on_final("haan", "hi-IN").style == "hinglish"


def test_hinglish_copy_never_says_submit() -> None:
    texts = [
        t
        for translations in replies.REPLIES.values()
        for lang, t in translations.items()
        if lang == "hinglish"
    ] + list(replies.FIELD_PROMPTS_HI.values())
    assert not [t for t in texts if "submit" in t.casefold()]


def test_failed_turn_does_not_persist_language() -> None:
    session_id = _session()
    with pytest.raises(engine.FormMitraError):
        _say(session_id, "mujhe batao kya chahiye", 1, revision=999)
    state = engine.get_state(session_id)
    assert state["response_style"] == "english"
    result = _say(session_id, "mujhe batao kya chahiye", 2)
    assert [e["style"] for e in _events(result)] == ["hinglish"]


def test_persist_skips_unknown_session() -> None:
    lang = language.turn_language_for("hinglish", "markers")
    assert language.persist("no-such-session", "t", lang) == []


def test_style_is_durable_and_exposed_in_state() -> None:
    session_id = _session()
    _say(session_id, "mujhe batao", 1,
         language=language.turn_language_for("hindi_devanagari", "script"))
    state = engine.get_state(session_id)
    assert state["response_style"] == "hindi_devanagari"
    assert state["response_language"] == "hi-IN"
    assert state["language_locked"] is False
    policy = language.build(engine.settings, session_id)
    assert policy.current().style == "hindi_devanagari"


def test_lock_alone_emits_event_with_unchanged_style() -> None:
    session_id = _session()
    result = _say(session_id, "Speak in English", 1)
    [event] = _events(result)
    assert (event["style"], event["source"], event["locked"]) == (
        "english",
        "explicit",
        True,
    )
    assert _events(_say(session_id, "English please", 2)) == []
    assert engine.get_state(session_id)["language_locked"] is True


def test_client_language_sets_style_without_locking() -> None:
    session_id = _session()
    lang = language.turn_language_for("hinglish", "client")
    [event] = _events(_say(session_id, "hello there friend", 1, language=lang))
    assert event["source"] == "client" and event["locked"] is False
    assert engine.get_state(session_id)["language_locked"] is False
    assert _events(_say(session_id, "I want to continue please", 2)) != []


def test_filler_language_follows_policy_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.app import voice
    from backend.app.voice import FormConversationProcessor
    from backend.app.voice import TurnLatency

    seen: list[str] = []

    async def scenario(text: str, stt: Any) -> None:
        processor = FormConversationProcessor(
            "fl", TurnLatency(), None, filler_mode="activity"
        )

        async def record(*_a: Any, **_k: Any) -> None:
            return None

        processor.push_frame = record  # type: ignore[method-assign]
        processor.queue_frame = record  # type: ignore[method-assign]
        processor.create_task = (  # type: ignore[method-assign]
            lambda coro, name=None: asyncio.get_running_loop().create_task(
                _close(coro)
            )
        )
        monkeypatch.setattr(
            processor,
            "_start_activity_filler",
            lambda _tid, _gen, lang: seen.append(lang),
        )
        await processor._handle_final_transcript(text, stt)

    async def _close(coro: Any) -> None:
        coro.close()

    asyncio.run(scenario("Ravi", "hi-IN"))
    asyncio.run(scenario("mujhe batao kya hai", None))
    assert seen == ["en", "hi"]
    assert voice.FormConversationProcessor is FormConversationProcessor


def test_switch_turn_state_uses_new_language() -> None:
    session_id = _session()
    engine.start_application(
        session_id,
        turn_id="start",
        idempotency_key="start",
        expected_revision=0,
        consent=True,
    )
    before = engine.get_state(session_id)
    result = _say(
        session_id, "mujhe batao kya chahiye", 1, revision=before["revision"]
    )
    pending = before["pending_field"] or before["active_field"]
    assert before["next_question"] == replies.field_prompt(pending, "english")
    hindi = replies.field_prompt(pending, "hinglish")
    assert result["next_question"] == hindi
    assert result["state"]["next_question"] == hindi
    assert result["state"]["response_style"] == "hinglish"
    assert result["response_style"] == "hinglish"


def test_client_language_ignored_when_locked() -> None:
    session_id = _session()
    _say(session_id, "Speak in English", 1)
    lang = language.turn_language_for("hinglish", "client")
    result = _say(session_id, "hello there friend", 2, language=lang)
    assert _events(result) == []
    state = engine.get_state(session_id)
    assert state["response_style"] == "english"
    assert state["language_locked"] is True
