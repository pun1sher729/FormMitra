"""Compares saaras:v4 `transcribe` and `codemix` modes on code-mixed speech.

Synthesizes each utterance with Sarvam TTS, sends the audio to Sarvam STT in
both modes, and appends an "STT mode comparison" section to
docs/audio-benchmark.md. Needs SARVAM_API_KEY. Set `STT_MODE` in .env.example
to the winner.

Usage:
    python -m scripts.benchmark_stt_modes
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import httpx

from backend.app.config import ROOT, settings
from backend.app.speech import synthesize_mp3

STT_URL = "https://api.sarvam.ai/speech-to-text"
MODES = ("transcribe", "codemix")
# (spoken text, canonical values that must appear in the transcript)
UTTERANCES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Mera naam Ravi Kiran hai and my PIN is five six zero zero six eight",
     ("ravi kiran", "560068")),
    ("Mujhe voter list me naam add karna hai, but first tell me if I qualify",
     ("voter list",)),
    ("Meri date of birth hai twelve March nineteen ninety", ("12", "1990")),
    ("My mobile number is nine eight seven six five four three two one zero",
     ("9876543210",)),
    ("Mera address hai flat number forty two, MG Road, Bengaluru",
     ("42", "mg road")),
    ("Kya Aadhaar zaroori hai for Form six?", ("aadhaar", "form")),
    ("Haan, mera surname Sharma hai", ("sharma",)),
    ("Please check mera email, ravi dot kiran at example dot com",
     ("ravi", "example")),
    ("Mujhe pehli baar voter registration karna hai", ("voter",)),
    ("Meri state Karnataka hai and district Bengaluru Urban",
     ("karnataka", "bengaluru")),
)


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Word-level edit distance divided by the reference length."""
    ref, hyp = _words(reference), _words(hypothesis)
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(
                row[j] + 1, row[j - 1] + 1, prev + (r != h)
            )
    return row[-1] / max(len(ref), 1)


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def values_match(transcript: str, values: tuple[str, ...]) -> bool:
    """True when every canonical value appears in the transcript."""
    lowered = transcript.casefold()
    return all(
        (_digits(v) in _digits(transcript)) if v.isdigit() else v in lowered
        for v in values
    )


async def transcribe(
    client: httpx.AsyncClient, audio: bytes, mode: str
) -> str:
    """Transcribes one clip with the given STT mode."""
    response = await client.post(
        STT_URL,
        headers={"api-subscription-key": settings.sarvam_api_key},
        files={"file": ("utterance.mp3", audio, "audio/mpeg")},
        data={"model": settings.stt_model, "mode": mode},
        timeout=60,
    )
    response.raise_for_status()
    return response.json().get("transcript", "")


async def main() -> None:
    """Runs the comparison and appends the results to the benchmark doc."""
    totals = {m: {"wer": 0.0, "match": 0} for m in MODES}
    async with httpx.AsyncClient() as client:
        for text, values in UTTERANCES:
            audio = await synthesize_mp3(text, "en-IN")
            for mode in MODES:
                heard = await transcribe(client, audio, mode)
                totals[mode]["wer"] += word_error_rate(text, heard)
                totals[mode]["match"] += values_match(heard, values)
                print(f"[{mode}] {heard}")
    n = len(UTTERANCES)
    lines = [
        "",
        "## STT mode comparison",
        "",
        f"Model `{settings.stt_model}`, {n} synthesized code-mixed "
        "utterances.",
        "",
        "| Mode | Mean WER | Field-value exact match |",
        "| --- | --- | --- |",
    ]
    for mode in MODES:
        lines.append(
            f"| {mode} | {totals[mode]['wer'] / n:.3f} | "
            f"{totals[mode]['match']}/{n} |"
        )
    winner = min(
        MODES, key=lambda m: (totals[m]["wer"], -totals[m]["match"])
    )
    lines += ["", f"Winner: `{winner}`. Set `STT_MODE={winner}`.", ""]
    print("\n".join(lines))
    path = Path(ROOT) / "docs" / "audio-benchmark.md"
    if "## STT mode comparison" in path.read_text(encoding="utf-8"):
        print(f"{path} already has the section; not appending.")
        return
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


if __name__ == "__main__":
    asyncio.run(main())
