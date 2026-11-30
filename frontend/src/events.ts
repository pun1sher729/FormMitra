import { useEffect, useRef } from "react";
import type { SessionResponse } from "./types";

/** Candidate proposed from partial speech, as sent by `value_candidate`. */
export interface LiveCandidateEvent {
  field_id: string;
  label?: string;
  value: unknown;
  valid?: boolean;
  needs_confirmation?: boolean;
}

export type ValidationIssue = {
  level: string;
  field_id: string;
  message: string;
  code?: string;
  source?: string | { url?: string; page?: number | string; checked?: string };
};

/**
 * Every server-to-client event (CONTRACTS section 7). Append-only: new streams
 * add their member here and nowhere else.
 */
export type ServerEvent =
  // Existing events.
  | { type: "voice_state"; state: string; barge_in?: boolean }
  | { type: "transcript_partial"; text: string; committed?: boolean }
  | { type: "transcript_final"; text: string; turn_id?: string }
  | {
      type: "value_candidate";
      updates: LiveCandidateEvent[];
      active_field?: string | null;
      committed?: boolean;
    }
  | {
      type: "turn_result";
      generation_id?: string;
      reply?: string;
      revision?: number;
      changes?: NonNullable<SessionResponse["changes"]>;
      state?: SessionResponse;
      source?: unknown;
      latency?: Record<string, unknown>;
    }
  | {
      type: "assistant_filler";
      text: string;
      generation?: number;
      turn_id?: string;
      tier?: number;
      op?: string;
      phase?: string | null;
      clip_id?: string;
      lang?: string;
      mode?: string;
      delay_ms?: number;
    }
  | { type: "assistant_welcome"; text: string }
  | {
      type: "agent_prefetch";
      source_card_id: string;
      mutating?: boolean;
    }
  | {
      type: "latency";
      generation_id?: string;
      final_to_tts_start_ms?: number;
      speech_start_to_tts_start_ms?: number;
      gate_ignored?: number;
      lock_ms?: number | null;
    }
  | {
      type: "error";
      code?: string;
      message?: string;
      retryable?: boolean;
    }
  | ({ type: "filler_metrics" } & Record<string, unknown>)
  // New events (CONTRACTS section 7).
  | {
      type: "agent_action";
      turn_id: string;
      tool: string;
      status: "started" | "ok" | "rejected";
      code?: string;
      field_ids?: string[];
    }
  | {
      type: "mode_changed";
      mode: string;
      previous_mode: string;
      reason: string;
    }
  | {
      type: "field_confirmation_needed";
      turn_id: string;
      field_id: string;
      value: unknown;
      spellback: string;
      reason: string;
    }
  | {
      type: "clarification_needed";
      turn_id: string;
      field_id: string;
      kind: string;
      heard: Record<string, unknown>;
      options: unknown[];
    }
  | {
      type: "transliteration_proposed";
      turn_id: string;
      field_id: string;
      source_field_id: string;
      script: string;
      lang?: string;
      manual?: boolean;
      status?: string;
      value: string;
    }
  | {
      type: "field_manual_required";
      turn_id: string;
      field_id: string;
      source_field_id: string;
      reason: "transliteration_unavailable";
    }
  | {
      type: "candidate_cleared";
      field_ids: string[];
      reason: "confirmed" | "rejected" | "superseded" | "stale";
    }
  | { type: "validation_issue"; issues: ValidationIssue[] }
  | {
      type: "language_changed";
      turn_id: string;
      response: string;
      style: string;
      tts: string;
      source: string;
      locked: boolean;
    }
  | {
      type: "silence_prompt";
      count: number;
      text: string;
      form_status?: "filled" | "unfilled";
    }
  | {
      type: "session_ending";
      reason: "silence" | "completed" | "user_ended";
      text: string;
    }
  | {
      type: "session_completed";
      revision: number;
      completed_at: string;
      pdf_url: string;
      json_url: string;
    }
  | { type: "input_locked"; locked: boolean; turn_id: string; reason: string }
  | { type: "utterance_ignored"; reason: string; text_preview: string }
  | {
      type: "provider_status";
      provider: "stt" | "tts" | "llm";
      status: "ok" | "degraded" | "down";
      code?: string;
    }
  | { type: "reconnecting"; attempt: number; max_attempts: number; reason: string }
  | {
      type: "session_resumed";
      revision: number;
      mode: string;
      active_field: string | null;
    };

export type ServerEventType = ServerEvent["type"];
export type ServerEventOf<T extends ServerEventType> = Extract<
  ServerEvent,
  { type: T }
>;

type Listener = (event: ServerEvent) => void;

const listeners = new Set<Listener>();

/** Delivers an event to every subscribed component. */
export function emitServerEvent(event: ServerEvent): void {
  for (const listener of [...listeners]) {
    try {
      listener(event);
    } catch (error) {
      console.error("Server event subscriber failed", error);
    }
  }
}

/**
 * Subscribes to one event type for the lifetime of the component. The handler
 * may change between renders without resubscribing.
 */
export function useServerEvent<T extends ServerEventType>(
  type: T,
  handler: (event: ServerEventOf<T>) => void,
): void {
  const handlerRef = useRef(handler);
  handlerRef.current = handler;
  useEffect(() => {
    const listener: Listener = (event) => {
      if (event.type === type) handlerRef.current(event as ServerEventOf<T>);
    };
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  }, [type]);
}

