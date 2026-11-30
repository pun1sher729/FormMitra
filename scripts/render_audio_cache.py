"""Pre-renders fixed spoken lines into `backend/app/audio_cache/`.

Renders the filler clips and the fixed silence, completion and session-ended
lines in English and Hinglish as 24 kHz mono 16-bit PCM, keyed by
`(text, voice, language, model)`. Existing clips are skipped. Without
`SARVAM_API_KEY` the script logs and exits cleanly, and the runtime speaks
every line through live TTS.

Usage: .venv/Scripts/python.exe -m scripts.render_audio_cache [--force]
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path

from backend.app.config import settings
from backend.app.filler_clips import (
    AUDIO_CACHE_DIR,
    CACHE_SAMPLE_RATE,
    cache_path,
    tts_code,
)
from backend.app.fixed_speech import fixed_lines

Synthesizer = Callable[[str, str, int], Awaitable[bytes]]


async def render_all(
    synthesize: Synthesizer,
    cache_dir: Path = AUDIO_CACHE_DIR,
    force: bool = False,
) -> dict[str, int]:
    """Renders every fixed line that is not cached yet.

    Args:
        synthesize: Coroutine `(text, tts_language, sample_rate) -> pcm`.
        cache_dir: Directory the clips are written to.
        force: Re-render clips that already exist.

    Returns:
        Counts under `rendered`, `skipped` and `failed`.
    """
    counts = {"rendered": 0, "skipped": 0, "failed": 0}
    cache_dir.mkdir(parents=True, exist_ok=True)
    for text, lang in fixed_lines():
        path = cache_dir / cache_path(text, lang).name
        if path.exists() and not force:
            counts["skipped"] += 1
            continue
        try:
            audio = await synthesize(text, tts_code(lang), CACHE_SAMPLE_RATE)
        except Exception as error:  # Keep going; a miss falls back to live.
            print(f"failed: {text[:50]!r}: {error}", file=sys.stderr)
            counts["failed"] += 1
            continue
        if not audio:
            counts["failed"] += 1
            continue
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        temporary.write_bytes(audio)
        os.replace(temporary, path)
        counts["rendered"] += 1
    return counts


def main() -> int:
    """Runs the render; returns the process exit code."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    if not settings.sarvam_api_key:
        print("SARVAM_API_KEY is not set; skipping audio cache render.")
        return 0
    from scripts.render_filler_clips import synthesize

    counts = asyncio.run(
        render_all(synthesize, force=arguments.force)
    )
    print(counts)
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())