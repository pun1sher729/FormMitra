# Architecture

Browser React UI -> SmallWebRTC -> Pipecat Saaras v4 realtime STT -> deterministic conversation/form engine -> revisioned SQLite -> Bulbul v4 Flash TTS -> browser audio.

HTTP text fallback reaches the same engine. Only finalized turns can reach the field normalizers. Only the backend commits fields. The UI is a passive mirror of canonical state.

The primary conversation path is completion-first: connect and spoken welcome -> new-versus-existing voter triage -> explicit “yes, start my draft” consent -> deterministic next-field collection -> validation -> review -> draft export approval. A generic or background “yes” does not start the draft. Questions during collection temporarily invoke the RAG graph, after which the engine repeats the pending field prompt.

Policy Q&A uses a LangGraph ReAct loop created by the current LangChain `create_agent` harness. It registers exactly one tool: `retrieve_form6_faq`. The tool performs local lexical retrieval over `knowledge/form6_faq_chunks.md`, where each level-2 Markdown section is loaded as exactly one chunk. The model may explain retrieved text but has no write, export, submission, web-search, or identity tool. Form extraction and mutations remain deterministic outside the graph.

Every mutation carries a turn ID, idempotency key, and expected revision. Corrections create a new revision, revoke prior approval, and stale prior documents. Export requires a successful review and an explicit approval scoped to the exact revision.

The voice runtime uses Sarvam server VAD as the only authoritative endpointing path. Browser WebRTC still provides acoustic echo cancellation and noise suppression. Partial STT is display-only.

Finalized voice turns run in processor-owned asynchronous tasks. A 650 ms delayed task may enqueue one context-aware filler while a slow turn runs. The filler describes only the local action—checking reviewed guidance, a correction, the saved draft, or a detail—and never claims a successful save or government lookup. Completion or barge-in cancels any pending filler. Responses are split into short TTS phrases, and all late results are fenced by generation.

The WebRTC data channel carries separate `value_candidate` and `turn_result` events. The UI renders partial interpretations in amber with “waiting for final speech and validation,” then replaces them only from the canonical committed state in `turn_result`. Newly committed fields animate in green, the mobile form tab shows a new-answer badge, and `active_field` highlights what FormMitra is asking next.
