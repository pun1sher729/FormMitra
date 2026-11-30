import { Fragment, FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { PipecatClient, type BotOutputData, type UserInputData } from "@pipecat-ai/client-js";
import { SmallWebRTCTransport } from "@pipecat-ai/small-webrtc-transport";
import { ApiError, api, mutationMetadata, sessionId } from "./api";
import { AgentActivity, clearAgentActivity } from "./components/AgentActivity";
import { ClarificationCard, clearClarifications } from "./components/ClarificationCard";
import { ConfirmationCard } from "./components/ConfirmationCard";
import { InputLockIndicator, LOCK_REASON_ID } from "./components/InputLockIndicator";
import { FillerCaption, isFillerText } from "./components/FillerCaption";
import { DeclarationCard } from "./components/DeclarationCard";
import { FormProgress } from "./components/FormProgress";
import { FormPreviewView } from "./components/FormPreviewView";
import { Icon } from "./components/Icon";
import { LatencyReadout } from "./components/LatencyReadout";
import { ReviewPanel } from "./components/ReviewPanel";
import { TransliterationCard } from "./components/TransliterationCard";
import { SilenceNotice } from "./components/SilenceNotice";
import { SessionEndedCard } from "./components/SessionEndedCard";
import { captionLang, t, useResponseStyle, type StringKey } from "./i18n";
import { LOCK_MESSAGE, useInputLock } from "./inputLock";
import { emitServerEvent, type LiveCandidateEvent, type ServerEvent } from "./events";
import { SessionContext, type VoiceState } from "./session";
import type {
  AgentArchitecture,
  AgentConfig,
  ConversationMessage,
  FieldStatus,
  FormField,
  HealthResponse,
  SessionResponse,
  SessionStage,
  SourceReference,
} from "./types";

type LiveCandidate = LiveCandidateEvent;
// Placeholder until /api/health returns the server's welcome text.
const WELCOME_MESSAGE = "Namaste, I am FormMitra. I help you understand government forms and prepare your Form 6 draft. This is not an official government portal. Let's begin. Are you registering as a voter for the first time, or are you already enrolled and need a shift or correction?";

/** True for (a sentence of) the spoken welcome, which is already shown. */
function isWelcomeText(text: string, welcome: string): boolean {
  const spoken = text.trim();
  return spoken.length > 0 && welcome.includes(spoken);
}

const QUICK_QUESTIONS: Array<{ icon: string; key?: StringKey; label?: string; prompt: string; hinglishOnly?: boolean }> = [
  { icon: "◎", key: "quick.eligible", prompt: "Who is eligible to register using Form 6?" },
  { icon: "⌂", key: "quick.documents", prompt: "Which documents should I keep ready for Form 6?" },
  { icon: "§", key: "quick.aadhaar", prompt: "Is Aadhaar required for Form 6?", hinglishOnly: true },
  { icon: "◷", key: "quick.duration", prompt: "How long does Form 6 verification usually take?" },
  { icon: "↗", key: "quick.moved", prompt: "I recently moved. Should I use Form 6?" },
];

const DEFAULT_FIELDS: FormField[] = [
  { key: "name", label: "Full name", value: null, section: "About you" },
  { key: "relative_name", label: "Relative’s name", value: null, section: "About you" },
  { key: "date_of_birth", label: "Date of birth", value: null, section: "Eligibility" },
  { key: "gender", label: "Gender", value: null, section: "Eligibility" },
  { key: "address", label: "Current residential address", value: null, section: "Residence" },
  { key: "constituency", label: "Assembly constituency", value: null, section: "Residence" },
  { key: "mobile", label: "Mobile number", value: null, section: "Contact" },
  { key: "email", label: "Email address", value: null, section: "Contact" },
];

const DEFAULT_SOURCE: SourceReference = {
  title: "Form 6 — Application for inclusion of name in electoral roll",
  publisher: "Election Commission of India",
  description: "Reference material used to explain the form and its requirements.",
};

function readableError(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status === 409) return "This session changed elsewhere. We refreshed it—please try again.";
    if (error.status === 503) return "The assistant provider is temporarily unavailable. Text mode may still work.";
    return error.message;
  }
  if (error instanceof DOMException && error.name === "NotAllowedError") {
    return "Microphone access was blocked. Allow it in your browser settings or continue by typing.";
  }
  return error instanceof Error ? error.message : "Something went wrong. Please try again.";
}

const FIELD_STATUSES: readonly string[] = [
  "unfilled", "candidate", "requires_confirmation", "confirmed", "invalid",
  "not_applicable", "manually_required",
];

/** Maps backend statuses (CONTRACTS section 2 or legacy) to FieldStatus. */
function normalizeStatus(status: unknown): FieldStatus | undefined {
  if (status === "complete") return "confirmed";
  if (status === "missing") return "unfilled";
  if (status === "needs_review") return "invalid";
  return typeof status === "string" && FIELD_STATUSES.includes(status)
    ? status as FieldStatus
    : undefined;
}

function normalizeFields(data?: SessionResponse): FormField[] {
  const raw = data?.form?.fields ?? data?.fields;
  if (!raw) return DEFAULT_FIELDS;
  if (Array.isArray(raw)) {
    return raw.map((field, index) => ({
      key: field.key || `field-${index}`,
      label: field.label || field.key || `Field ${index + 1}`,
      value: field.value == null ? null : String(field.value),
      ...(normalizeStatus(field.status) ? { status: normalizeStatus(field.status) as FieldStatus } : {}),
      ...(field.section ? { section: field.section } : {}),
      ...(field.group ? { group: field.group } : {}),
      ...(field.required_if ? { required_if: field.required_if } : {}),
      ...(field.item || (field as { official_item?: string }).official_item
        ? { item: field.item ?? (field as { official_item?: string }).official_item as string }
        : {}),
      ...(typeof field.required === "boolean" ? { required: field.required } : {}),
    }));
  }
  return Object.entries(raw).map(([key, value]) => {
    if (value && typeof value === "object" && !Array.isArray(value)) {
      const item = value as Record<string, unknown>;
      return {
        key,
        label: String(item.label ?? key.replaceAll("_", " ")),
        value: item.value == null ? null : String(item.value),
        ...(normalizeStatus(item.status) ? { status: normalizeStatus(item.status) as FieldStatus } : {}),
        ...(typeof item.section === "string" ? { section: item.section } : {}),
      };
    }
    return { key, label: key.replaceAll("_", " "), value: value == null ? null : String(value) };
  });
}

// Quiet time after the last phrase before a voice reply's bubble is closed.
const REPLY_CLOSE_MS = 1500;
/** Matches the server's echo tail before it listens again. */
const MIC_RESUME_MS = 300;
const THINKING_SAFETY_MS = 30_000;

/** Adds one spoken phrase, joining it to the open reply's bubble. */
export function appendBotOutput(
  messages: ConversationMessage[],
  text: string,
  replyGroup: number | undefined,
): ConversationMessage[] {
  const last = messages.at(-1);
  if (last?.role === "assistant" && replyGroup !== undefined && last.replyGroup === replyGroup) {
    if (last.content.endsWith(text)) return messages;
    return [...messages.slice(0, -1), { ...last, content: `${last.content} ${text}` }];
  }
  if (last?.role === "assistant" && last.content === text) return messages;
  return [...messages, { role: "assistant", content: text, ...(replyGroup !== undefined ? { replyGroup } : {}) }];
}

function responseMessages(data: SessionResponse): ConversationMessage[] {
  const messages = data.messages ?? data.transcript;
  if (messages?.length) return messages;
  const text = data.assistant_message ?? data.message;
  return text ? [{ role: "assistant", content: text }] : [];
}

export function App() {
  const [session, setSession] = useState<SessionResponse>();
  const [messages, setMessages] = useState<ConversationMessage[]>([]);
  const [health, setHealth] = useState<HealthResponse>();
  // The server pre-renders the welcome; playing it on click hides the few
  // seconds the WebRTC call and the Sarvam pipeline need to start.
  const welcomeAudioRef = useRef<HTMLAudioElement | null>(null);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  // A voice turn is being worked on: shows the thinking dots until the
  // answer starts playing (fillers may be off, so this is the only cue).
  const [agentThinking, setAgentThinkingState] = useState(false);
  const thinkingTimerRef = useRef<number | undefined>(undefined);
  const setAgentThinking = useCallback((thinking: boolean) => {
    window.clearTimeout(thinkingTimerRef.current);
    setAgentThinkingState(thinking);
    if (thinking) {
      // Safety net: a turn that ends without a result must not spin forever.
      thinkingTimerRef.current = window.setTimeout(() => setAgentThinkingState(false), THINKING_SAFETY_MS);
    }
  }, []);
  const [notice, setNotice] = useState<string>();
  const [voiceState, setVoiceState] = useState<VoiceState>("idle");
  const [liveCaption, setLiveCaption] = useState("");
  const [activeTab, setActiveTab] = useState<"chat" | "form">("chat");
  const [consent, setConsent] = useState(false);
  const [liveCandidates, setLiveCandidates] = useState<Record<string, LiveCandidate>>({});
  const [recentlyUpdated, setRecentlyUpdated] = useState<string[]>([]);
  const [architecture, setArchitecture] = useState<AgentArchitecture>();
  const [agentConfig, setAgentConfig] = useState<AgentConfig>();
  const [promptDraft, setPromptDraft] = useState("");
  const [promptSaving, setPromptSaving] = useState(false);
  const [promptMessage, setPromptMessage] = useState<string>();
  const [audioPlaybackEnabled, setAudioPlaybackEnabled] = useState(false);
  const [botAudioLevel, setBotAudioLevel] = useState(0);
  const [micMuted, setMicMuted] = useState(false);
  // The server stops listening while the bot speaks (plus a short echo tail).
  const [micPaused, setMicPaused] = useState(false);
  const micPauseTimerRef = useRef<number | undefined>(undefined);
  const welcomeSpeakingRef = useRef(false);
  // The welcome the server sent (its language follows the session).
  const welcomeTextRef = useRef(WELCOME_MESSAGE);
  const { locked: inputLocked, lock: lockInput, clear: clearInputLock } = useInputLock();
  const clientRef = useRef<PipecatClient | undefined>(undefined);
  const botAudioRef = useRef<HTMLAudioElement>(null);
  const transcriptEndRef = useRef<HTMLDivElement>(null);
  const recentTimerRef = useRef<number | undefined>(undefined);
  // A voice reply is spoken in phrases; this groups them into one bubble.
  // Open from the first phrase until the bot is quiet with no turn pending.
  const replyRef = useRef({ group: 0, open: false, pending: false, closeTimer: undefined as number | undefined });

  const replyStyle = useResponseStyle(session);
  const id = session ? sessionId(session) : undefined;
  const revision = session?.revision ?? 0;
  // The draft is generated: the session is over and takes no more input.
  const draftDone = Boolean(session?.completed_at);
  // The starter questions only help before the conversation begins.
  const hasUserTurn = messages.some((message) => message.role === "user");
  // Read inside the voice callbacks, which outlive a render.
  const draftDoneRef = useRef(draftDone);
  draftDoneRef.current = draftDone;
  const fields = useMemo(() => normalizeFields(session), [session]);
  // Required-only counts, matching the backend's percentage.
  const requiredFields = fields.filter((field) => field.required !== false);
  const completed = session?.progress?.complete
    ?? requiredFields.filter((field) => field.value && (!field.status || field.status === "confirmed")).length;
  const requiredTotal = session?.progress?.required ?? requiredFields.length;
  const computedProgress = Math.round((completed / Math.max(requiredTotal, 1)) * 100);
  const progress = Math.min(100, Math.max(0, session?.form?.completion_percent ?? session?.completion_percent ?? computedProgress));
  const stage = (session?.stage ?? session?.status ?? "explore") as SessionStage;
  const exportReady = Boolean(session?.export_approved || stage === "approved");
  const source = session?.source ?? session?.sources?.[0] ?? DEFAULT_SOURCE;
  const activeField = fields.find((field) => field.key === session?.active_field);
  const candidateCount = Object.keys(liveCandidates).length;
  const formActivity = candidateCount
    ? "Interpreting your latest answer…"
    : recentlyUpdated.length
      ? `${recentlyUpdated.length} ${recentlyUpdated.length === 1 ? "answer" : "answers"} saved just now`
      : voiceState === "listening" && activeField
        ? `Listening for ${activeField.label}`
        : voiceState === "speaking"
          ? "Form synced — FormMitra is responding"
          : stage === "collecting"
            ? "Ready for your next answer"
            : "Confirmed answers will appear here";

  const markCommitted = useCallback((fieldIds: string[]) => {
    if (!fieldIds.length) return;
    setRecentlyUpdated(fieldIds);
    if (recentTimerRef.current) window.clearTimeout(recentTimerRef.current);
    recentTimerRef.current = window.setTimeout(() => setRecentlyUpdated([]), 2400);
  }, []);

  const mergeSession = useCallback((next: SessionResponse) => {
    setSession((current) => {
      const merged: SessionResponse = { ...current, ...next, form: { ...current?.form, ...next.form } };
      // Only prepare_review returns issues; a newer revision makes old ones stale.
      if (!("issues" in next) && next.revision !== undefined && next.revision !== current?.revision) {
        delete merged.issues;
      }
      return merged;
    });
    markCommitted(next.changes?.map((change) => change.field_id) ?? []);
    const incoming = responseMessages(next);
    if (incoming.length) {
      setMessages((current) => {
        if (next.messages?.length || next.transcript?.length) return incoming;
        return [...current, ...incoming];
      });
    }
  }, [markCommitted]);

  // Adds the welcome bubble once, before any other message.
  const showWelcome = useCallback(() => {
    const text = welcomeTextRef.current;
    setMessages((current) => current.some((message) => message.role === "assistant" && message.content === text)
      ? current
      : [{ role: "assistant", content: text }, ...current]);
  }, []);

  const handleServerMessage = useCallback((incoming: unknown) => {
    if (!incoming || typeof incoming !== "object") return;
    const outer = incoming as Record<string, unknown>;
    const nested = outer.data;
    const event = (
      nested && typeof nested === "object" && "type" in nested
        ? nested
        : outer
    ) as Record<string, unknown>;
    const applyEvent = () => {
    if (event.type === "value_candidate" && Array.isArray(event.updates)) {
      const candidates = Object.fromEntries(
        (event.updates as LiveCandidate[]).map((candidate) => [candidate.field_id, candidate]),
      );
      setLiveCandidates(candidates);
      return;
    }
    if (event.type === "transcript_final") {
      // An accepted user turn: the next spoken phrases form one reply.
      const reply = replyRef.current;
      window.clearTimeout(reply.closeTimer);
      replyRef.current = { group: reply.group + 1, open: true, pending: true, closeTimer: undefined };
      setAgentThinking(true);
    }
    if (event.type === "turn_result") {
      setAgentThinking(false);
      replyRef.current.pending = false;
      setLiveCandidates({});
      const next = event.state;
      if (next && typeof next === "object") {
        mergeSession({
          ...(next as SessionResponse),
          changes: Array.isArray(event.changes)
            ? event.changes as NonNullable<SessionResponse["changes"]>
            : [],
        });
      }
      return;
    }
    if (event.type === "assistant_welcome" && typeof event.text === "string") {
      welcomeTextRef.current = event.text;
      showWelcome();
      return;
    }
    if (event.type === "error") {
      setAgentThinking(false);
      replyRef.current.pending = false;
      setLiveCandidates({});
    }
    };
    applyEvent();
    if (typeof event.type === "string") emitServerEvent(event as ServerEvent);
  }, [mergeSession, setAgentThinking, showWelcome]);

  useEffect(() => {
    let active = true;
    Promise.allSettled([api.health(), api.createSession(), api.agentArchitecture()]).then(([healthResult, sessionResult, architectureResult]) => {
      if (!active) return;
      if (healthResult.status === "fulfilled") {
        setHealth(healthResult.value);
        const providerState = healthResult.value.provider_status ?? healthResult.value.status;
        if (healthResult.value.voice_available === false || providerState === "error" || providerState === "unavailable") {
          setNotice(healthResult.value.detail ?? "Voice is temporarily unavailable. You can continue using text.");
        }
      } else setNotice("The service is waking up. You can explore the interface while we reconnect.");
      if (sessionResult.status === "fulfilled") mergeSession(sessionResult.value);
      else setNotice(readableError(sessionResult.reason));
      if (architectureResult.status === "fulfilled") setArchitecture(architectureResult.value);
    });
    return () => {
      active = false;
      if (recentTimerRef.current) window.clearTimeout(recentTimerRef.current);
    };
  }, [mergeSession]);

  useEffect(() => {
    if (!id) return;
    let active = true;
    void api.getAgentConfig(id).then((config) => {
      if (!active) return;
      setAgentConfig(config);
      setPromptDraft(config.supervisor_prompt);
    }).catch((error) => {
      if (active) setPromptMessage(readableError(error));
    });
    return () => { active = false; };
  }, [id]);

  useEffect(() => {
    transcriptEndRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [messages, liveCaption]);

  const ensureSession = useCallback(async () => {
    if (id) return id;
    const created = await api.createSession();
    mergeSession(created);
    const createdId = sessionId(created);
    if (!createdId) throw new Error("The session service did not return an ID.");
    return createdId;
  }, [id, mergeSession]);

  const sendMessage = useCallback(async (text: string) => {
    const message = text.trim();
    if (!message || busy || inputLocked || draftDone) return;
    clearAgentActivity();
    setBusy(true);
    setNotice(undefined);
    setInput("");
    setMessages((current) => [...current, { role: "user", content: message }]);
    try {
      const activeId = await ensureSession();
      const result = await api.sendMessage(activeId, {
        message,
        ...mutationMetadata(revision),
      });
      mergeSession(result);
      clearClarifications();
      for (const uiEvent of result.ui_events ?? []) emitServerEvent(uiEvent);
    } catch (error) {
      if (error instanceof ApiError && error.status === 409 && error.code === "TURN_IN_PROGRESS") {
        lockInput(3000); // Short-lived: an input_locked event re-arms the full timeout.
        setInput(message);
        setMessages((current) => current.slice(0, -1));
        return;
      }
      setNotice(readableError(error));
      if (error instanceof ApiError && error.status === 409 && id) {
        try { mergeSession(await api.getSession(id)); } catch { /* Keep the actionable original error. */ }
      }
    } finally {
      setBusy(false);
    }
  }, [busy, draftDone, ensureSession, id, inputLocked, lockInput, mergeSession, revision]);

  /** Resets per-call UI that must not outlive the connection. */
  const resetCallUi = useCallback(() => {
    welcomeAudioRef.current?.pause();
    if (botAudioRef.current) {
      botAudioRef.current.pause();
      botAudioRef.current.srcObject = null;
    }
    setMicMuted(false);
    window.clearTimeout(micPauseTimerRef.current);
    setMicPaused(false);
    setAgentThinking(false);
    setLiveCaption("");
    setBotAudioLevel(0);
  }, [setAgentThinking]);

  const stopVoice = useCallback(async () => {
    const client = clientRef.current;
    clientRef.current = undefined;
    if (client) await client.disconnect().catch(() => undefined);
    setVoiceState("idle");
    resetCallUi();
    setAudioPlaybackEnabled(false);
  }, [resetCallUi]);

  const endCall = useCallback(async () => {
    if (id) await api.endSession(id).catch(() => undefined);
    await stopVoice();
    // The server event may be lost with the closing connection.
    if (!session?.completed_at) {
      emitServerEvent({ type: "session_ending", reason: "user_ended", text: "" });
    }
    // Refetch so the mode badge and stage show the paused state.
    if (id) {
      try { mergeSession(await api.getSession(id)); } catch { /* Keep the local state. */ }
    }
  }, [id, mergeSession, session?.completed_at, stopVoice]);

  useEffect(() => {
    if (health?.welcome_text) welcomeTextRef.current = health.welcome_text;
  }, [health?.welcome_text]);

  useEffect(() => {
    if (health?.voice_available === false) return;
    const audio = new Audio("/api/voice/welcome.mp3");
    audio.preload = "auto";
    welcomeAudioRef.current = audio;
    return () => {
      audio.pause();
      if (welcomeAudioRef.current === audio) welcomeAudioRef.current = null;
    };
  }, [health?.voice_available]);

  const toggleMute = useCallback(() => {
    const client = clientRef.current;
    if (!client) return;
    const muted = !micMuted;
    client.enableMic(!muted);
    try {
      client.sendClientMessage("mic_muted", { muted });
    } catch {
      // The local mute still applies; the server watchdog just keeps running.
    }
    setMicMuted(muted);
  }, [micMuted]);

  const startVoice = useCallback(async () => {
    if (draftDone || (voiceState !== "idle" && voiceState !== "error")) return;
    setNotice(undefined);
    resetCallUi();
    setVoiceState("connecting");
    const botAudio = botAudioRef.current;
    if (!botAudio) {
      setVoiceState("error");
      setNotice("The browser audio player is not ready. Please reload and try again.");
      return;
    }
    // The welcome arrives from the server, in the session's language.
    // Until the user's first words, bot output may be the spoken welcome.
    welcomeSpeakingRef.current = true;
    try {
      if (health?.voice_available === false) {
        throw new Error(health.detail ?? "Voice is temporarily unavailable. Please continue by typing.");
      }
      // Start the cached welcome inside the click (before any await), so
      // the browser allows the sound. Only a fresh session hears it.
      const fresh = !session || (session.mode === "EXPLORE" && !session.revision);
      const welcomeAudio = fresh ? welcomeAudioRef.current : null;
      let welcomePlayback: Promise<boolean> = Promise.resolve(false);
      if (welcomeAudio) {
        welcomeAudio.currentTime = 0;
        welcomePlayback = welcomeAudio.play().then(() => true, () => false);
        setMicPaused(true);
      }
      const activeId = await ensureSession();
      const client = new PipecatClient({
        transport: new SmallWebRTCTransport(),
        enableMic: true,
        enableCam: false,
        callbacks: {
          onTrackStarted: (track, participant) => {
            if (track.kind !== "audio" || participant?.local || clientRef.current !== client) return;
            const stream = new MediaStream([track]);
            botAudio.srcObject = stream;
            void botAudio.play().catch((error: unknown) => {
              if (botAudio.srcObject !== stream) return;
              setAudioPlaybackEnabled(false);
              setNotice(error instanceof DOMException && error.name === "NotAllowedError"
                ? "Voice audio was blocked. Allow sound for this site, then end and reconnect the voice agent."
                : `Voice audio could not play: ${error instanceof Error ? error.message : String(error)}`);
            });
          },
          onTrackStopped: (track) => {
            const stream = botAudio.srcObject;
            if (!(stream instanceof MediaStream) || !stream.getAudioTracks().includes(track)) return;
            botAudio.pause();
            botAudio.srcObject = null;
          },
          onTransportStateChanged: (state) => {
            if (state === "error") setVoiceState("error");
            else if (state === "ready" || state === "connected") setVoiceState("listening");
            else if (state === "disconnected") {
              setVoiceState("idle");
              resetCallUi();
              setAudioPlaybackEnabled(false);
            }
          },
          onUserStartedSpeaking: () => {
            replyRef.current.open = false;
            setVoiceState("listening");
            setLiveCandidates({});
          },
          onBotStartedSpeaking: () => {
            window.clearTimeout(replyRef.current.closeTimer);
            window.clearTimeout(micPauseTimerRef.current);
            setAgentThinking(false);
            setMicPaused(true);
            setVoiceState("speaking");
          },
          onBotStoppedSpeaking: () => {
            window.clearTimeout(micPauseTimerRef.current);
            micPauseTimerRef.current = window.setTimeout(() => setMicPaused(false), MIC_RESUME_MS);
            const reply = replyRef.current;
            if (!reply.pending) {
              // Phrases of one reply play back to back; once the bot stays
              // quiet, later speech (a silence nudge) starts a new bubble.
              window.clearTimeout(reply.closeTimer);
              reply.closeTimer = window.setTimeout(() => { reply.open = false; }, REPLY_CLOSE_MS);
            }
            setVoiceState("listening");
            setBotAudioLevel(0);
            void api.getSession(activeId).then(mergeSession).catch(() => undefined);
          },
          onClientBotAudioLevel: (level) => setBotAudioLevel(level),
          onUserInput: (data: UserInputData) => {
            // The session is over: drop anything heard while the call ends.
            if (draftDoneRef.current) return;
            welcomeSpeakingRef.current = false;
            setLiveCaption(data.final ? "" : data.text);
            if (data.final && data.text.trim()) {
              setMessages((current) => [...current, { role: "user", content: data.text }]);
            }
          },
          onBotOutput: (data: BotOutputData) => {
            // The spoken welcome is already in the history as text.
            if (welcomeSpeakingRef.current && isWelcomeText(data.text, welcomeTextRef.current)) {
              setLiveCaption(data.text);
              showWelcome();
              return;
            }
            // Spoken fillers show in FillerCaption, never in the history.
            if (data.text.trim() && !isFillerText(data.text)) {
              setLiveCaption(data.text);
              const reply = replyRef.current;
              window.clearTimeout(reply.closeTimer);
              if (!reply.open) {
                reply.group += 1;
                reply.open = true;
              }
              const text = data.text.trim();
              const group = reply.group;
              setMessages((current) => appendBotOutput(current, text, group));
            }
          },
          onServerMessage: handleServerMessage,
          onError: () => {
            setVoiceState("error");
            setNotice("The voice provider could not continue. Your draft is safe—use text mode or retry.");
          },
          onMessageError: () => {
            setNotice("A voice message was not understood. Please try again or type it below.");
          },
        },
      });
      clientRef.current = client;
      await client.initDevices();
      const speakers = await client.getAllSpeakers();
      const preferredSpeaker = speakers.find((speaker) => speaker.deviceId === "default") ?? speakers[0];
      if (preferredSpeaker) {
        client.updateSpeaker(preferredSpeaker.deviceId);
        if (typeof botAudio.setSinkId === "function") await botAudio.setSinkId(preferredSpeaker.deviceId);
      }
      setAudioPlaybackEnabled(true);
      // A failed play falls back to the server speaking the welcome.
      const welcomePlayed = await welcomePlayback;
      // The server's welcome message can arrive before the client is ready
      // and be dropped, so show the text the clip is saying right away.
      if (welcomePlayed) showWelcome();
      const welcomeStillPlaying = () => Boolean(welcomePlayed && welcomeAudio && !welcomeAudio.ended && !welcomeAudio.paused);
      if (!welcomePlayed) setMicPaused(false);
      // Keep the mic off while the welcome plays, so it is not transcribed.
      if (welcomeStillPlaying()) {
        client.enableMic(false);
        welcomeAudio?.addEventListener("ended", () => {
          setMicPaused(false);
          if (clientRef.current === client) client.enableMic(true);
        }, { once: true });
      }
      await client.connect({
        webrtcRequestParams: {
          endpoint: "/api/offer",
          requestData: { session_id: activeId, welcome_played: welcomePlayed },
        },
      });
      // Connecting may re-enable the mic; the welcome may still be playing.
      if (welcomeStillPlaying()) client.enableMic(false);
    } catch (error) {
      resetCallUi();
      clientRef.current = undefined;
      setVoiceState("error");
      setAudioPlaybackEnabled(false);
      setNotice(readableError(error));
    }
  }, [draftDone, ensureSession, handleServerMessage, health, mergeSession, resetCallUi, session, showWelcome, voiceState]);

  useEffect(() => {
    const botAudio = botAudioRef.current;
    return () => {
      if (botAudio) {
        botAudio.pause();
        botAudio.srcObject = null;
      }
      void clientRef.current?.disconnect();
    };
  }, []);

  // Voice stopped or lost: drop any lock so the text box is not stuck.
  useEffect(() => {
    if (voiceState === "idle" || voiceState === "error") clearInputLock();
  }, [voiceState, clearInputLock]);

  async function runAction(action: "consent" | "review" | "approve") {
    if (!id || busy) return;
    setBusy(true);
    setNotice(undefined);
    try {
      let result: SessionResponse;
      if (action === "consent") result = await api.startConsent(id, mutationMetadata(revision));
      else if (action === "review") result = await api.review(id, mutationMetadata(revision));
      else result = await api.approveExport(id, mutationMetadata(revision));
      mergeSession(result);
      for (const uiEvent of result.ui_events ?? []) emitServerEvent(uiEvent);
      if (action === "consent") setActiveTab("form");
    } catch (error) {
      setNotice(readableError(error));
    } finally {
      setBusy(false);
    }
  }

  async function resetSession() {
    if (id) await api.deleteSession(id).catch(() => undefined);
    await stopVoice();
    setSession(undefined);
    setLiveCandidates({});
    setRecentlyUpdated([]);
    setAgentConfig(undefined);
    setPromptDraft("");
    setPromptMessage(undefined);
    setConsent(false);
    setMessages([]);
    setNotice(undefined);
    try { mergeSession(await api.createSession()); } catch (error) { setNotice(readableError(error)); }
  }

  async function saveSupervisorPrompt(prompt = promptDraft) {
    if (!id || !prompt.trim() || promptSaving) return;
    setPromptSaving(true);
    setPromptMessage(undefined);
    try {
      const updated = await api.updateSupervisorPrompt(
        id,
        prompt.trim(),
        mutationMetadata(revision),
      );
      setAgentConfig((current) => ({
        ...current,
        ...updated,
        fixed_boundaries: current?.fixed_boundaries ?? "",
      }));
      setPromptDraft(updated.supervisor_prompt);
      setPromptMessage(
        updated.is_custom
          ? "Custom supervisor prompt saved for this session."
          : "Default supervisor prompt restored.",
      );
    } catch (error) {
      setPromptMessage(readableError(error));
    } finally {
      setPromptSaving(false);
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    void sendMessage(input);
  }

  const sessionState = useMemo(
    () => ({ session, stage, voiceState, sendMessage, inputLocked, startVoice, busy }),
    [session, stage, voiceState, sendMessage, inputLocked, startVoice, busy],
  );

  const voiceLabel = voiceState === "connecting"
    ? "Connecting…"
    : voiceState === "speaking"
      ? "Voice connected"
      : voiceState === "listening"
        ? "Voice connected"
        : voiceState === "error"
          ? "Reconnect voice agent"
          : "Connect voice agent";

  return (
    <SessionContext.Provider value={sessionState}>
    <div className="app-shell">
      <audio ref={botAudioRef} autoPlay className="sr-only" aria-hidden="true" />
      <div className="disclosure" role="note">
        <Icon name="shield" size={17} />
        <strong>Independent demo</strong>
        <span aria-hidden="true">•</span>
        <span>Not a government website</span>
        <span aria-hidden="true">•</span>
        <span>No application is submitted</span>
      </div>

      <header className="site-header">
        <a className="brand" href="#" aria-label="FormMitra home">
          <span className="brand-mark"><Icon name="spark" size={20} /></span>
          <span><strong>FormMitra</strong><small>Your form companion</small></span>
        </a>
        <nav aria-label="Primary navigation">
          <button className="text-button" type="button" onClick={() => setActiveTab("chat")}>Explore</button>
          <button className="session-reset" type="button" onClick={() => void resetSession()}><Icon name="trash" size={16} /> Start over</button>
          <span className={`service-dot ${health?.status === "ok" || health?.status === "healthy" ? "online" : ""}`} title="Service status" />
        </nav>
      </header>

      {/* slot:banner */}
      <main>
        <section className="intro" aria-labelledby="page-title">
          <div>
            <p className="eyebrow"><span /> Voice-first civic guidance</p>
            <h1 id="page-title">Forms feel simpler<br />with a <em>mitra.</em></h1>
            <p className="lede">Understand Form 6 in plain language, ask questions by voice, and prepare a private draft to review at your own pace.</p>
          </div>
          <aside className="privacy-note">
            <Icon name="shield" />
            <div><strong>Your draft stays a draft</strong><p>We help you prepare and export. You decide what happens next.</p></div>
          </aside>
        </section>

        <div className="mobile-tabs" role="tablist" aria-label="Workspace views">
          <button role="tab" aria-selected={activeTab === "chat"} onClick={() => setActiveTab("chat")}>Conversation</button>
          <button className={recentlyUpdated.length ? "has-update" : ""} role="tab" aria-selected={activeTab === "form"} onClick={() => setActiveTab("form")}>Form 6 draft <span>{recentlyUpdated.length ? `${recentlyUpdated.length} new` : `${progress}%`}</span></button>
        </div>

        {notice && <div className="notice" role="alert"><span>!</span><p>{notice}</p><button type="button" aria-label="Dismiss message" onClick={() => setNotice(undefined)}>×</button></div>}

        <div className="workspace">
          <section className={`conversation-card ${activeTab !== "chat" ? "mobile-hidden" : ""}`} aria-labelledby="conversation-heading">
            <div className="card-heading">
              <div><p className="kicker">{stage === "collecting" ? "Filling form live" : stage === "review" ? "Reviewing your draft" : stage === "paused" ? "Paused — answers saved" : "Guided Form 6 start"}</p><h2 id="conversation-heading">Let’s complete your Form 6</h2></div>
              <span className={`voice-status ${voiceState}`}><i />{voiceState === "idle" ? "Ready" : voiceState}</span>
            </div>
            {/* slot:conversation-header */}
            <p className="chat-intro">Connect the voice agent and I’ll check whether Form 6 fits, then guide you through the draft one question at a time.</p>

            <div className="transcript" aria-live="polite" aria-label="Conversation transcript">
              {messages.map((message, index) => (
                <div className={`message ${message.role}`} key={message.id ?? `${message.role}-${index}`}>
                  {message.role === "assistant" && <span className="avatar"><Icon name="spark" size={15} /></span>}
                  <div><small>{message.role === "assistant" ? "FormMitra" : "You"}</small><p lang={captionLang(message.content)}>{message.content}</p></div>
                </div>
              ))}
              {(busy || agentThinking) && <div className="message assistant"><span className="avatar"><Icon name="spark" size={15} /></span><div><small>FormMitra</small><p className="typing"><i /><i /><i /><span className="sr-only">Thinking</span></p></div></div>}
              {liveCaption && <div className="live-caption"><span>Live caption</span><span lang={captionLang(liveCaption)}>{liveCaption}</span></div>}
              {/* slot:conversation-feed */}
              {/* Keyed by session so cards never outlive "Start over". */}
              <Fragment key={id ?? "no-session"}>
                <FillerCaption />
                <AgentActivity />
                <ConfirmationCard />
                <ClarificationCard />
                <TransliterationCard />
              </Fragment>
              <div ref={transcriptEndRef} />
            </div>

            {!hasUserTurn && !draftDone && <div className="quick-area">
              <p>Try asking</p>
              <div className="quick-grid">
                {QUICK_QUESTIONS.filter((question) => !question.hinglishOnly || replyStyle !== "english").map((question) => (
                  <button key={question.key ?? question.label} type="button" onClick={() => void sendMessage(question.prompt)} disabled={busy}>
                    <span>{question.icon}</span>{question.key ? t(question.key, replyStyle) : question.label}
                  </button>
                ))}
              </div>
            </div>}

            <div className="composer">
              {/* slot:voice-controls */}
              <SilenceNotice />
              <InputLockIndicator />
              <button className={`voice-button ${voiceState}${inputLocked ? " thinking" : ""}${micPaused ? " mic-paused" : ""}`} type="button" onClick={() => void startVoice()} aria-label={micPaused ? "Mic paused while FormMitra speaks" : voiceLabel} disabled={draftDone || voiceState === "connecting" || voiceState === "listening" || voiceState === "speaking"}>
                <span className="voice-rings" /><Icon name={micPaused ? "pause" : "mic"} size={25} />
              </button>
              <div className="voice-copy">
                <strong>{voiceLabel}</strong>
                <span>{voiceState === "idle" ? "Connect once to begin the voice conversation" : voiceState === "error" ? "Connection failed — try again" : micPaused ? "Mic paused — please wait until FormMitra finishes speaking" : "FormMitra is listening and will respond aloud"}</span>
                {audioPlaybackEnabled && (
                  <span className={`audio-playback ${botAudioLevel > .01 || voiceState === "speaking" ? "active" : ""}`} data-audio-level={botAudioLevel.toFixed(3)}>
                    <i /><i /><i /> Audio playback on
                  </span>
                )}
              </div>
              <span className="or">or</span>
              <form onSubmit={submit}>
                <label className="sr-only" htmlFor="message">Type your question</label>
                <input id="message" value={input} onChange={(event) => setInput(event.target.value)} placeholder={draftDone ? "Draft ready. This session has ended." : inputLocked ? LOCK_MESSAGE : "Type your question…"} autoComplete="off" readOnly={inputLocked || draftDone} aria-disabled={inputLocked || draftDone || undefined} aria-describedby={inputLocked ? LOCK_REASON_ID : undefined} />
                <button type="submit" disabled={!input.trim() || busy || inputLocked || draftDone} aria-label="Send message"><Icon name="send" size={18} /></button>
              </form>
              {(voiceState === "listening" || voiceState === "speaking") && (
                <div className="call-controls">
                  <button type="button" className="call-control" aria-pressed={micMuted} onClick={toggleMute}>{micMuted ? "Unmute mic" : "Mute mic"}</button>
                  <button type="button" className="call-control" onClick={() => void endCall()}>End call</button>
                </div>
              )}
            </div>
          </section>

          <aside className={`draft-card ${activeTab !== "form" ? "mobile-hidden" : ""}`} aria-labelledby="draft-heading">
            {/* slot:draft-panel */}
            <DeclarationCard />
            <div className="draft-header">
              <div className="document-icon"><Icon name="file" /></div>
              <div><p className="kicker">Read-only preview</p><h2 id="draft-heading">Form 6 draft</h2></div>
              <span>{progress}%</span>
            </div>
            <div className={`draft-live-status ${candidateCount ? "interpreting" : recentlyUpdated.length ? "saved" : ""}`} aria-live="polite">
              <i />
              <strong>Live form</strong>
              <span>{formActivity}</span>
            </div>
            <div className="progress-track" aria-label={`${progress}% of draft complete`} role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={progress}><i style={{ width: `${progress}%` }} /></div>
            <p className="progress-copy">{completed} of {requiredTotal} required details captured</p>

            <FormPreviewView sessionId={id} revision={revision} fields={fields} awaiting={session?.awaiting} activeField={session?.active_field} mode={session?.mode} />
            {/* Keep the Fields component and its state without exposing it in the UI. */}
            <div className="draft-fields" hidden>
              <FormProgress
                fields={fields}
                liveCandidates={liveCandidates}
                recentlyUpdated={recentlyUpdated}
                activeField={session?.active_field}
              />
            </div>

            <ReviewPanel
              session={session}
              stage={stage}
              id={id}
              busy={busy}
              consent={consent}
              exportReady={exportReady}
              onConsentChange={setConsent}
              onAction={(action) => void runAction(action)}
            />
          </aside>
        </div>

        <section className="source-card" aria-labelledby="source-heading">
          <div className="source-badge">SOURCE</div>
          <div><p className="kicker">Official reference</p><h2 id="source-heading">{source.title}</h2><p>{source.description ?? `Published by ${source.publisher ?? "the official authority"}.`}</p></div>
          <div className="source-publisher"><span>ECI</span><div><small>Published by</small><strong>{source.publisher ?? "Election Commission of India"}</strong></div></div>
          {source.url && <a href={source.url} target="_blank" rel="noreferrer">View source <span aria-hidden="true">↗</span></a>}
        </section>

        {/* {architecture && (
          <section className="agent-studio" aria-labelledby="agent-studio-heading">
            <div className="studio-heading">
              <div>
                <p className="kicker">Developer view</p>
                <h2 id="agent-studio-heading">LangGraph Agent Studio</h2>
                <p>Inspect the one-tool ReAct path, tune this session’s supervisor, and view the exact chunks available to retrieval.</p>
              </div>
              <div className="studio-badges">
                <span>{architecture.framework} {architecture.pattern}</span>
                <span>{architecture.supervisor.provider.replaceAll("_", " ")}</span>
                <span>{architecture.tools.length} {architecture.tools.length === 1 ? "tool" : "tools"}</span>
                <span>{architecture.knowledge_document.chunk_count} chunks</span>
              </div>
            </div>

            <div className="agent-flow" aria-label="LangGraph agent architecture">
              {architecture.nodes.map((node, index) => (
                <div className={`agent-node ${node.kind}`} key={node.id}>
                  <small>{node.kind.replaceAll("_", " ")}</small>
                  <strong>{node.label}</strong>
                  <p>{node.description}</p>
                  {index < architecture.nodes.length - 1 && <span className="flow-arrow" aria-hidden="true">→</span>}
                </div>
              ))}
            </div>
            <p className="tool-contract"><strong>{architecture.tools.length === 1 ? "Only registered tool:" : "Registered tools:"}</strong>{architecture.tools.map((tool) => <code key={tool}>{tool}</code>)}</p>

            <LatencyReadout />

            <div className="studio-grid">
              <div className="prompt-editor">
                <div className="studio-section-heading">
                  <div><small>Session scoped</small><h3>Supervisor system prompt</h3></div>
                  {agentConfig?.is_custom && <span>Custom</span>}
                </div>
                <label htmlFor="supervisor-prompt">Instructions used by the LangGraph supervisor</label>
                <textarea
                  id="supervisor-prompt"
                  value={promptDraft}
                  onChange={(event) => setPromptDraft(event.target.value)}
                  maxLength={6000}
                  rows={12}
                />
                <div className="prompt-meta">
                  <span>{promptDraft.length.toLocaleString()} / 6,000</span>
                  <span>Fixed safety boundaries remain enforced</span>
                </div>
                <div className="prompt-actions">
                  <button type="button" disabled={promptSaving || !promptDraft.trim() || promptDraft === agentConfig?.supervisor_prompt} onClick={() => void saveSupervisorPrompt()}>
                    {promptSaving ? "Saving…" : "Save prompt"}
                  </button>
                  <button type="button" disabled={promptSaving || !agentConfig || promptDraft === agentConfig.default_prompt} onClick={() => {
                    if (!agentConfig) return;
                    setPromptDraft(agentConfig.default_prompt);
                    void saveSupervisorPrompt(agentConfig.default_prompt);
                  }}>Restore default</button>
                </div>
                {promptMessage && <p className="prompt-message" role="status">{promptMessage}</p>}
                <details className="safety-details">
                  <summary>Fixed runtime boundaries</summary>
                  <p>{agentConfig?.fixed_boundaries ?? architecture.supervisor.fixed_safety_suffix}</p>
                </details>
              </div>

              <div className="rag-document">
                <div className="studio-section-heading">
                  <div><small>Retrieval source</small><h3>{architecture.knowledge_document.name}</h3></div>
                  <span>{architecture.knowledge_document.chunk_count} chunks</span>
                </div>
                <p className="chunk-rule">{architecture.knowledge_document.chunking}</p>
                <div className="chunk-list">
                  {architecture.knowledge_document.chunks.map((chunk, index) => (
                    <details key={chunk.chunk_id}>
                      <summary><span>{String(index + 1).padStart(2, "0")}</span>{chunk.chunk_id}</summary>
                      <pre>{chunk.content}</pre>
                    </details>
                  ))}
                </div>
              </div>
            </div>
          </section>
        )} */}
        {/* slot:overlay */}
        <SessionEndedCard />
      </main>

      <footer>
        <div><strong>FormMitra</strong><span>Built to make civic forms feel human.</span></div>
        <p><Icon name="shield" size={15} /> Independent demonstration • Not affiliated with or endorsed by any government body • No application is submitted</p>
      </footer>
    </div>
    </SessionContext.Provider>
  );
}
