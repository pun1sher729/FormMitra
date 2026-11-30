from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, AsyncIterator, Literal

from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pipecat.transports.smallwebrtc.connection import IceServer
from pipecat.transports.smallwebrtc.request_handler import (
    IceCandidate,
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from loguru import logger
from pydantic import BaseModel, Field

from .config import ROOT, settings
from .database import initialize_database
from .domain import FORM_ID, PORTAL_URL, form_definition, sources_available
from .engine import (
    FormMitraError,
    approve_export,
    create_session,
    delete_session,
    document_path,
    get_agent_config,
    get_state,
    list_events,
    form_preview,
    prepare_review,
    process_message,
    resume_if_ended,
    start_application,
    update_supervisor_prompt,
)
from . import language, official_form, session_lifecycle, turn_control
from .replies import reply
from .voice import run_voice_session
from .voice import WELCOME_MESSAGE
from .speech import get_welcome_audio
from .rag_agent import agent_architecture, faq_topic_ids, registered_tool_names

# A local demo needs no STUN: gathering STUN candidates on every network
# adapter (VPN, virtual) can stall each call's offer for about 5 seconds.
small_webrtc_handler = SmallWebRTCRequestHandler(
    ice_servers=[
        IceServer(urls=[url])
        for url in settings.webrtc_stun_urls.split(",")
        if url.strip()
    ]
)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
    # Fail fast on bad silence timings instead of inside the first call.
    session_lifecycle.validate_silence_times(
        settings.voice_silence_nudge_s, settings.voice_silence_disconnect_s
    )
    initialize_database()
    warmup = None
    if settings.sarvam_api_key:
        # Render the welcome now, so the first click plays it at once.
        warmup = asyncio.create_task(_warm_welcome_audio())
    yield
    if warmup is not None and not warmup.done():
        warmup.cancel()
    await small_webrtc_handler.close()


async def _warm_welcome_audio() -> None:
    try:
        await get_welcome_audio(WELCOME_MESSAGE)
    except Exception as error:  # The endpoint retries on the first request.
        logger.warning("Could not pre-render the welcome audio: {}", error)


app = FastAPI(
    title="FormMitra API",
    version="0.1.0",
    description="Independent voice-first ECI Form 6 draft demonstration",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


class Mutation(BaseModel):
    turn_id: str = Field(min_length=1, max_length=100)
    idempotency_key: str = Field(min_length=1, max_length=160)
    expected_revision: int = Field(ge=0)


class MessageRequest(Mutation):
    message: str = Field(min_length=1, max_length=3000)
    language: Literal["english", "hinglish", "hindi_devanagari"] | None = None


class ConsentRequest(Mutation):
    consent: bool = True


class ApprovalRequest(Mutation):
    approved: bool = True


class SupervisorPromptRequest(Mutation):
    supervisor_prompt: str = Field(min_length=1, max_length=6000)


class EndRequest(BaseModel):
    reason: Literal["user_ended"] = "user_ended"


class OfferRequestData(BaseModel):
    session_id: str
    # The browser already played the cached welcome; do not speak it again.
    welcome_played: bool = False


class OfferRequest(BaseModel):
    sdp: str
    type: str
    pc_id: str | None = None
    restart_pc: bool = False
    session_id: str | None = None
    request_data: OfferRequestData | None = Field(default=None, alias="requestData")


class IceCandidateRequest(BaseModel):
    candidate: str
    sdp_mid: str
    sdp_mline_index: int


class OfferPatchRequest(BaseModel):
    pc_id: str
    candidates: list[IceCandidateRequest]


@app.exception_handler(FormMitraError)
async def formmitra_error(_: Request, error: FormMitraError) -> JSONResponse:
    return JSONResponse(
        status_code=error.status_code,
        content={
            "code": error.code,
            "message": error.message,
            "field_id": error.field_id,
            "retryable": error.retryable,
            "request_id": str(uuid.uuid4()),
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, error: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "code": "INVALID_REQUEST",
            "message": "The request did not match the typed API contract.",
            "retryable": False,
            "request_id": str(uuid.uuid4()),
            "details": error.errors(),
        },
    )


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "database": "ready",
        "sources": "ready" if sources_available() else "missing",
        "voice": "configured" if settings.sarvam_api_key else "credentials_required",
        "voice_live": bool(settings.sarvam_api_key),
        "voice_available": bool(settings.sarvam_api_key),
        # The page shows this when it plays the cached welcome audio.
        "welcome_text": WELCOME_MESSAGE,
        "voice_pipeline": "async_streaming",
        "stt_partial_prefetch": True,
        "durable_writes_from_partial_stt": False,
        "context_fillers": True,
        "voice_filler_delay_ms": settings.voice_filler_delay_ms,
        "voice_filler_mode": settings.voice_filler_mode,
        "agent": "langgraph_react" if settings.rag_agent_enabled else "retrieval_only",
        "agent_provider": settings.llm_backend,
        "agent_credentials": (
            "configured" if settings.llm_credentials_configured else "missing"
        ),
        "agent_tools": list(registered_tool_names()),
        "detail": None if settings.sarvam_api_key else "Add SARVAM_API_KEY to enable live voice.",
        "raw_audio_logging": False,
    }


@app.get("/api/voice/welcome.mp3")
async def welcome_audio() -> Response:
    if not settings.sarvam_api_key:
        raise FormMitraError(
            "VOICE_CREDENTIALS_REQUIRED",
            "Welcome audio needs a backend SARVAM_API_KEY.",
            status_code=503,
        )
    audio = await get_welcome_audio(WELCOME_MESSAGE)
    return Response(
        content=audio,
        media_type="audio/mpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@app.get("/api/services")
def services() -> dict[str, Any]:
    return {
        "services": [
            {
                "form_id": FORM_ID,
                "agency": "Election Commission of India",
                "title": "Form 6 - New voters",
                "writable": True,
                "scope": "Independent draft only",
            }
        ],
        "faq_topics": faq_topic_ids(),
        "official_portal": PORTAL_URL,
    }


@app.get("/api/agent/architecture")
def architecture() -> dict[str, Any]:
    return agent_architecture()


@app.get("/api/forms/{form_id}")
def form(form_id: str) -> dict[str, Any]:
    if form_id != FORM_ID:
        raise FormMitraError("FORM_NOT_SUPPORTED", "Only the reviewed ECI Form 6 demo is writable.", status_code=404)
    return form_definition()


@app.post("/api/sessions", status_code=201)
def new_session() -> dict[str, Any]:
    return create_session()


@app.get("/api/sessions/{session_id}")
def session_state(session_id: str) -> dict[str, Any]:
    return get_state(session_id)


@app.get("/api/sessions/{session_id}/agent-config")
def session_agent_config(session_id: str) -> dict[str, Any]:
    return get_agent_config(session_id)


@app.post("/api/sessions/{session_id}/supervisor-prompt")
def supervisor_prompt(
    session_id: str, body: SupervisorPromptRequest
) -> dict[str, Any]:
    return update_supervisor_prompt(session_id, **body.model_dump())


def _reject_if_voice_turn_running(session_id: str) -> None:
    if turn_control.voice_turn_in_progress(session_id):
        raise FormMitraError(
            "TURN_IN_PROGRESS",
            reply("turn_in_progress"),
            status_code=409,
            retryable=True,
        )


@app.post("/api/sessions/{session_id}/messages")
def message(session_id: str, body: MessageRequest) -> dict[str, Any]:
    _reject_if_voice_turn_running(session_id)
    fields = body.model_dump()
    style = fields.pop("language")
    turn_language = (
        language.turn_language_for(style, "client") if style else None
    )
    return process_message(session_id, language=turn_language, **fields)


@app.post("/api/sessions/{session_id}/consent-start")
def consent_start(session_id: str, body: ConsentRequest) -> dict[str, Any]:
    _reject_if_voice_turn_running(session_id)
    return start_application(session_id, **body.model_dump())


@app.post("/api/sessions/{session_id}/review")
def review(session_id: str, body: Mutation) -> dict[str, Any]:
    _reject_if_voice_turn_running(session_id)
    return prepare_review(session_id, **body.model_dump())


@app.post("/api/sessions/{session_id}/approve-export")
def approve(session_id: str, body: ApprovalRequest) -> dict[str, Any]:
    _reject_if_voice_turn_running(session_id)
    return approve_export(session_id, **body.model_dump())


@app.post("/api/sessions/{session_id}/end")
def end_session(
    session_id: str, body: EndRequest | None = None
) -> dict[str, Any]:
    reason = body.reason if body else "user_ended"
    event = session_lifecycle.end_session(session_id, reason)
    state = get_state(session_id)
    # A finished draft stays ready: no "paused" card for it.
    events = [] if state.get("completed_at") else [event]
    return {**state, "ok": True, "ui_events": events}


@app.get("/api/sessions/{session_id}/draft.pdf")
def download_pdf(session_id: str) -> FileResponse:
    path = document_path(session_id, "pdf")
    return FileResponse(path, media_type="application/pdf", filename="formmitra-form6-draft.pdf")


@app.get("/api/sessions/{session_id}/form-preview")
def form_preview_view(session_id: str) -> dict[str, Any]:
    return form_preview(session_id)


@app.get("/api/official-form/pages/{number}.png")
def official_form_page(number: int) -> FileResponse:
    if not 1 <= number <= len(official_form.PAGE_IMAGES):
        raise FormMitraError(
            "PAGE_NOT_FOUND", "The official form has two pages.", status_code=404
        )
    return FileResponse(
        official_form.PAGE_IMAGES[number - 1],
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/api/sessions/{session_id}/draft.json")
def download_json(session_id: str) -> FileResponse:
    path = document_path(session_id, "json")
    return FileResponse(path, media_type="application/json", filename="formmitra-form6-draft.json")


@app.get("/api/sessions/{session_id}/events")
async def events(session_id: str, after: int = 0) -> StreamingResponse:
    async def stream() -> AsyncIterator[str]:
        cursor = after
        for _ in range(30):
            items = list_events(session_id, cursor)
            for event in items:
                cursor = event["event_id"]
                yield f"id: {cursor}\nevent: {event['type']}\ndata: {json.dumps(event)}\n\n"
            await asyncio.sleep(1)
        yield "event: close\ndata: {}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.delete("/api/sessions/{session_id}", status_code=204)
def remove_session(session_id: str) -> None:
    delete_session(session_id)


@app.post("/api/offer")
async def offer(body: OfferRequest, background_tasks: BackgroundTasks) -> dict[str, Any]:
    if not settings.sarvam_api_key:
        raise FormMitraError(
            "VOICE_CREDENTIALS_REQUIRED",
            "Live voice needs a backend SARVAM_API_KEY. The text fallback remains available.",
            status_code=503,
        )
    session_id = body.session_id or (
        body.request_data.session_id if body.request_data else None
    )
    if not session_id:
        raise FormMitraError(
            "VOICE_SESSION_REQUIRED",
            "The WebRTC offer did not include a FormMitra session.",
            status_code=422,
        )
    get_state(session_id)
    # A user who ended the session (or went silent) and reconnects continues.
    await asyncio.to_thread(
        resume_if_ended, session_id, turn_id=f"offer-{uuid.uuid4().hex[:8]}"
    )

    welcome_played = bool(
        body.request_data and body.request_data.welcome_played
    )

    async def start_voice_pipeline(connection: Any) -> None:
        background_tasks.add_task(
            run_voice_session, connection, session_id, welcome_played
        )

    answer = await small_webrtc_handler.handle_web_request(
        request=SmallWebRTCRequest(
            sdp=body.sdp,
            type=body.type,
            pc_id=body.pc_id,
            restart_pc=body.restart_pc,
            request_data={"session_id": session_id},
        ),
        webrtc_connection_callback=start_voice_pipeline,
    )
    if answer is None:
        raise FormMitraError(
            "WEBRTC_ANSWER_FAILED",
            "The voice connection did not produce an SDP answer.",
            status_code=503,
            retryable=True,
        )
    return {
        **answer,
        "session_id": session_id,
        "ice_config": {"iceServers": [{"urls": "stun:stun.l.google.com:19302"}]},
    }


@app.patch("/api/offer")
async def offer_ice_candidates(body: OfferPatchRequest) -> dict[str, str]:
    await small_webrtc_handler.handle_patch_request(
        SmallWebRTCPatchRequest(
            pc_id=body.pc_id,
            candidates=[
                IceCandidate(
                    candidate=candidate.candidate,
                    sdp_mid=candidate.sdp_mid,
                    sdp_mline_index=candidate.sdp_mline_index,
                )
                for candidate in body.candidates
            ],
        )
    )
    return {"status": "success"}


frontend = ROOT / "frontend" / "dist"
if frontend.exists():
    app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
