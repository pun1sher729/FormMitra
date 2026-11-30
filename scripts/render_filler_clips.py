"""Render filler clips to WAV for the Phase 4 listening test.

English clips are rendered with the app's pinned `hi-IN` TTS language and with
`en-IN` (the per-utterance switch candidate); Hindi clips with `hi-IN`. Each
render is round-tripped through Sarvam realtime STT as an automated
intelligibility proxy. This proxy does not replace a human listening test.

Usage: .venv/bin/python -m scripts.render_filler_clips [--out DIR] [--html-only]
Open DIR/index.html in a browser to listen (audio is embedded).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import difflib
import json
import re
import wave
from pathlib import Path
from urllib.parse import urlencode

import websockets

from backend.app.config import settings
from backend.app.filler_clips import CLIPS

SAMPLE_RATE = 16000


async def synthesize(
    text: str, language: str, sample_rate: int = SAMPLE_RATE
) -> bytes:
    url = (
        "wss://api.sarvam.ai/text-to-speech/ws"
        f"?model={settings.tts_model}&send_completion_event=true"
    )
    chunks: list[bytes] = []
    async with websockets.connect(
        url, additional_headers={"Api-Subscription-Key": settings.sarvam_api_key}
    ) as socket:
        await socket.send(json.dumps({"type": "config", "data": {
            "target_language_code": language,
            "speaker": settings.tts_voice_id,
            "output_audio_codec": "linear16",
            "speech_sample_rate": sample_rate,
            "min_buffer_size": 30,
            "pace": settings.tts_pace,
            "model": settings.tts_model,
        }}))
        await socket.send(json.dumps({"type": "text", "data": {"text": text}}))
        await socket.send(json.dumps({"type": "flush"}))
        async with asyncio.timeout(30):
            async for raw in socket:
                message = json.loads(raw)
                if message.get("type") == "error":
                    raise RuntimeError(message["data"].get("message", "TTS error"))
                if message.get("type") == "audio":
                    chunks.append(base64.b64decode(message["data"]["audio"]))
                if message.get("type") == "event" and message["data"].get("event_type") == "final":
                    break
    return b"".join(chunks)


async def transcribe(audio: bytes) -> tuple[str, str | None]:
    query = urlencode({
        "language_code": "auto",
        "model": settings.stt_model,
        "stream_type": settings.stt_stream_type,
        "mode": "translit",
        "endpointing": "vad",
        "encoding": "linear16",
        "sample_rate": SAMPLE_RATE,
        "silence_duration_ms": 500,
        "min_speech_duration_ms": 250,
        "prefix_padding_ms": 300,
    })
    silence = bytes(SAMPLE_RATE)
    stream = silence + audio + silence * 2
    async with websockets.connect(
        f"wss://api.sarvam.ai/speech-to-text-realtime/ws?{query}",
        additional_headers={"Api-Subscription-Key": settings.sarvam_api_key},
    ) as socket:
        async def send() -> None:
            for index in range(0, len(stream), 3200):
                chunk = base64.b64encode(stream[index : index + 3200]).decode()
                await socket.send(json.dumps({"event": "audio_input", "audio": chunk}))
                await asyncio.sleep(0.1)

        sender = asyncio.create_task(send())
        finals: list[str] = []
        language: str | None = None
        try:
            async with asyncio.timeout(len(stream) / (2 * SAMPLE_RATE) + 3):
                async for raw in socket:
                    message = json.loads(raw)
                    if message.get("event") == "transcript.final":
                        finals.append(message.get("text", ""))
                        language = language or message.get("language")
                    if message.get("event") == "error":
                        raise RuntimeError(message.get("message", "STT error"))
        except TimeoutError:
            pass
        finally:
            sender.cancel()
    return " ".join(finals), language


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"[\w']+", text.casefold()))


def write_wav(path: Path, audio: bytes) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(audio)


async def render(out: Path) -> list[dict[str, object]]:
    out.mkdir(parents=True, exist_ok=True)
    jobs: dict[tuple[str, str], str] = {}
    for clip in CLIPS:
        for language in (("hi-IN", "en-IN") if clip.lang == "en" else ("hi-IN",)):
            jobs.setdefault((clip.text, language), clip.id)
    rows: list[dict[str, object]] = []
    for (text, language), clip_id in jobs.items():
        audio = await synthesize(text, language)
        name = f"{clip_id}.{language}.wav"
        write_wav(out / name, audio)
        heard, heard_language = await transcribe(audio)
        rows.append({
            "file": name,
            "clip_id": clip_id,
            "tts_language": language,
            "text": text,
            "duration_s": round(len(audio) / (2 * SAMPLE_RATE), 2),
            "stt_text": heard,
            "stt_language": heard_language,
            "similarity": round(
                difflib.SequenceMatcher(None, _normalize(text), _normalize(heard)).ratio(), 2
            ),
        })
    (out / "report.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    return rows


def write_html(out: Path, rows: list[dict[str, object]]) -> Path:
    """Self-contained player page (audio embedded as base64) for the listening test."""
    import html

    by_clip: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_clip.setdefault(str(row["clip_id"]), []).append(row)
    sections = []
    for clip_id, renders in by_clip.items():
        players = []
        for row in renders:
            audio = base64.b64encode((out / str(row["file"])).read_bytes()).decode()
            players.append(
                f"<div><b>{row['tts_language']}</b> ({row['duration_s']}s, "
                f"STT similarity {row['similarity']})<br>"
                f'<audio controls preload="none" src="data:audio/wav;base64,{audio}"></audio>'
                f"<br><small>STT heard: {html.escape(str(row['stt_text']))}</small></div>"
            )
        sections.append(
            f"<section><h3>{clip_id}</h3><p>{html.escape(str(renders[0]['text']))}</p>"
            f"<div class=row>{''.join(players)}</div></section>"
        )
    page = out / "index.html"
    page.write_text(
        "<!doctype html><meta charset=utf-8><title>FormMitra filler clips</title>"
        "<style>body{font-family:sans-serif;max-width:900px;margin:2em auto}"
        "section{border-bottom:1px solid #ddd;padding:.5em 0}"
        ".row{display:flex;gap:2em;flex-wrap:wrap}</style>"
        "<h1>FormMitra filler clips: listening test</h1>"
        "<p>English clips: compare hi-IN (current app setting) with en-IN. "
        "Hindi clips: check naturalness.</p>" + "".join(sections),
        encoding="utf-8",
    )
    return page


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/filler_clips_preview"))
    parser.add_argument(
        "--html-only",
        action="store_true",
        help="Rebuild index.html from an existing report.json without calling Sarvam",
    )
    arguments = parser.parse_args()
    if arguments.html_only:
        rows = json.loads((arguments.out / "report.json").read_text())
        print(write_html(arguments.out, rows))
        return
    if not settings.sarvam_api_key:
        raise SystemExit("SARVAM_API_KEY is required")
    rows = asyncio.run(render(arguments.out))
    for row in rows:
        print(
            f"{row['file']:<34} {row['duration_s']:>5}s  sim={row['similarity']:<4} "
            f"stt[{row['stt_language']}]: {row['stt_text']}"
        )
    print(write_html(arguments.out, rows))


if __name__ == "__main__":
    main()
