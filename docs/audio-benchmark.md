# Audio benchmark

## 27 November 2026 provider round trip

Command:

```console
.venv\Scripts\python -m scripts.benchmark_voice_pipeline --json
```

The test synthesized “What documents do I need for Form 6?”, streamed its 16 kHz linear PCM audio in real-time 50 ms chunks to Saaras v4, observed Sarvam server VAD and partial/final transcripts, passed the final transcript through the FormMitra agent, and synthesized the first response phrase with Bulbul v4 Flash. It did not save the generated audio.

Observed on the developer machine and network:

| Measurement | Observed |
| --- | ---: |
| Input TTS first audio | 662 ms |
| STT VAD speech start | 561 ms from speech audio feed |
| STT first partial | 704 ms |
| STT final | 4,372 ms |
| STT partial events | 23 |
| Final transcript | “What documents do I need for Form six?” |
| Deterministic agent | 6 ms |
| Response TTS first audio (new connection) | 567 ms |
| Final transcript to first response audio, conservative | 572 ms |

The production pipeline keeps STT and TTS WebSockets open during the voice session, so the benchmark’s new response-TTS connection is conservative. End-of-turn remains dominated by speech duration plus server endpointing; partials are used only for safe read-only prefetch and captions. They never commit fields or approve export.

These figures are one synthetic clean-speech run, not p50/p95 production claims. A complete public benchmark still needs 30-50 permitted or synthetic utterances and five voice-only journeys across fan noise, traffic, TV speech, code mixing, pauses, corrections, and overlapping speakers.

## Turn-start strategy for barge-in (stream 06, F2)

Chosen configuration: option (c), speech *and* N words, built as one
`LockAwareStartStrategy(ExternalUserTurnStartStrategy)` rather than a
`StrategyMode.ALL` list with `MinWordsUserTurnStartStrategy`.

- Bot silent: a speech-start proposal starts the turn at once (no added
  delay).
- Bot speaking: the proposal is held until the interim transcript has
  `VOICE_INTERRUPT_MIN_WORDS` words (default 2) that are not all backchannel
  words ("hmm", "haan ji"). "No, change the year" interrupts; "hmm" does not.
- Dropped entirely while the input lock is held or the silence nudge plays;
  starts at once while the silence-disconnect message plays.
- `VOICE_INTERRUPT_MIN_WORDS=1` restores instant barge-in (option a).

Why not a literal ALL list: it delays every turn start until the first
interim word, and a stored External decision can go stale across utterances.

**Live measurement is pending** (no microphone in the build environment). To
fill in: speak "hmm" and "no, change the year" over a bot reply and record
interruption-to-stop time (target under about 1 s; the first STT partial is
about 0.7 s after speech start).
