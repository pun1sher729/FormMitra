# TTS cost (stream 07, section 1.3)

## Prices

Source: <https://docs.sarvam.ai/api/getting-started/pricing>, checked
29 Nov 2026 (VERIFIED-FINDINGS F9). Prices are in rupees (₹).

| Item | Pay as you go | Pro |
| --- | --- | --- |
| Bulbul v4 Flash TTS | ₹2.00 / 1,000 chars | ₹1.85 |
| Bulbul v3 TTS | ₹3.00 / 1,000 chars | ₹2.85 |
| Speech-to-text (realtime) | ₹0.49 / minute | ₹0.45 |
| Transliteration | ₹2.00 / 1,000 chars | ₹2.00 |

Free signup credit is ₹100 and never expires. At ₹2 per 1,000 characters
that is about 50,000 characters, roughly 8 to 12 full demo runs.

There is no cheaper Sarvam TTS model: v4 Flash is the cheapest and the
fastest. Cost only comes down by speaking fewer characters. Switching to a
non-Sarvam TTS provider is out of scope for Round 2. The app keeps
`TTS_MODEL=bulbul:v4-flash`.

## What was changed

1. **Cached audio for fixed lines.** `backend/app/audio_cache/` holds 24 kHz
   mono 16-bit PCM, keyed by `(text, voice, language, model)`. It covers:
   - the filler clips (`filler_clips.CLIPS`), English and Hinglish;
   - the silence lines that take no parameter, spoken whole, and the
     completion and goodbye lines, as the phrases they are spoken in, English
     and Hinglish (see `fixed_speech.py`). The session-ended line is only
     shown in the UI, never spoken, so it is not rendered.
   The conversation processor swaps a cache hit for a `CachedSpeechFrame`,
   and `CachedSpeechProcessor` (after the TTS service) turns it into
   `TTSStartedFrame`, `TTSAudioRawFrame` and `TTSStoppedFrame`. A missing
   clip falls back to live TTS. Fixed lines that include a variable, such as
   the nudge that names the pending field, are always spoken live. The fixed
   field prompts are not cached either: they are joined into longer replies,
   so a phrase-level hit would not line up with what is spoken.
   Render with `python -m scripts.render_audio_cache` (needs
   `SARVAM_API_KEY`; without it the script logs and exits). Turn it off with
   `TTS_AUDIO_CACHE=false`.
2. **Reply cap.** `split_for_tts` ends every reply at a sentence boundary
   within 320 characters (`voice.REPLY_MAX_CHARS`).

The welcome message is already a cached mp3 served by
`/api/voice/welcome.mp3`, so it never goes through live TTS in a call.

## Characters pre-rendered

Counted from the code (`fixed_speech.fixed_lines()`):

| Group | Lines | Characters |
| --- | --- | --- |
| Filler clips (en + hi) | 20 | 1,110 |
| Silence lines (whole) and completion phrases, en + hi | 16 | 1,171 |
| Total rendered | 36 | 2,281 |

Rendering all 36 entries once costs about ₹4.56 at the pay-as-you-go rate
(2,281 chars × ₹2 / 1,000). Each play of a cached line then costs ₹0.

## Per-journey character count

**Not yet measured from logs.** The target is 4,000 characters or fewer per
journey. To measure it, run a full journey with `LOG_LEVEL=DEBUG` and sum the
length of every `TTSSpeakFrame` text that was not served from the cache
(cache hits no longer reach the TTS service). Record the totals here:

| Run | Live TTS chars | Cached lines played | Notes |
| --- | --- | --- | --- |
| _pending live run_ | | | |

## Savings from the cache and the cap (estimate)

These are estimates, not measurements.

- A slow turn can speak up to five fillers, about 55 characters each, so
  about 275 characters saved per slow turn.
- A completed journey speaks the completion line (about 170 characters), the
  goodbye (about 70) and possibly a silence nudge or disconnect line (about
  115 to 150 each). That is roughly 250 to 400 characters saved per journey.
- A reply that would have run past 320 characters is cut, so no single answer
  can cost more than ₹0.64.

Replace these with measured numbers after the live run above.

## Recommendation

Keep Bulbul v4 Flash. Render the cache once per voice and model change (the
key includes both, so a change simply misses and falls back to live TTS until
re-rendered). Keep the 320-character cap and the two-sentence prompt rule.
