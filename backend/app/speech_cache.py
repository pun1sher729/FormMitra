"""Plays pre-rendered speech from the audio cache.

`FormConversationProcessor` emits a `CachedSpeechFrame` instead of a
`TTSSpeakFrame` when a fixed line has cached audio. The frame passes through
the TTS service untouched, and `CachedSpeechProcessor` (placed right after
it) turns it into `TTSStartedFrame`, `TTSAudioRawFrame` chunks and
`TTSStoppedFrame`, the same frames real TTS produces, plus a
`TTSTextFrame` (the UI transcript source) for every line except fillers.
Bot-speaking state and latency metrics therefore behave as for live speech.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from pipecat.frames.frames import (
    DataFrame,
    Frame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from .filler_clips import CACHE_SAMPLE_RATE

CHUNK_BYTES = CACHE_SAMPLE_RATE * 2 // 10  # 100 ms of 16-bit mono PCM.


@dataclass
class CachedSpeechFrame(DataFrame):
    """Pre-rendered speech for one line, as 24 kHz mono 16-bit PCM."""

    audio: bytes = b""
    text: str = ""
    emit_text: bool = False


class CachedSpeechProcessor(FrameProcessor):
    """Expands `CachedSpeechFrame`s into TTS audio frames."""

    async def process_frame(
        self, frame: Frame, direction: FrameDirection
    ) -> None:
        """Pushes audio frames for a cached line; forwards everything else.

        Args:
            frame: The incoming frame.
            direction: Frame direction.
        """
        await super().process_frame(frame, direction)
        if not isinstance(frame, CachedSpeechFrame):
            await self.push_frame(frame, direction)
            return
        context_id = str(uuid.uuid4())
        await self.push_frame(TTSStartedFrame(context_id=context_id))
        if frame.emit_text and frame.text:
            # The UI transcript is built from TTS text frames (RTVI
            # bot-output), so non-filler cached lines must send theirs.
            text_frame = TTSTextFrame(
                text=frame.text, text_type="sentence", context_id=context_id
            )
            text_frame.append_to_context = False
            text_frame.will_be_spoken = True
            await self.push_frame(text_frame)
        audio = frame.audio
        for start in range(0, len(audio), CHUNK_BYTES):
            await self.push_frame(
                TTSAudioRawFrame(
                    audio=audio[start : start + CHUNK_BYTES],
                    sample_rate=CACHE_SAMPLE_RATE,
                    num_channels=1,
                    context_id=context_id,
                )
            )
        await self.push_frame(TTSStoppedFrame(context_id=context_id))