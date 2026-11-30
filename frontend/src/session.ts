import { createContext, useContext } from "react";
import type { SessionResponse, SessionStage } from "./types";

export type VoiceState =
  | "idle"
  | "connecting"
  | "listening"
  | "speaking"
  | "error";

export interface SessionState {
  session: SessionResponse | undefined;
  stage: SessionStage;
  voiceState: VoiceState;
  sendMessage: (text: string) => Promise<void>;
  /** True while FormMitra is preparing a reply (stream 06). */
  inputLocked: boolean;
  /** Reconnects voice with the current session id (stream 05). */
  startVoice: () => Promise<void>;
  /** True while a request from this page is in flight. */
  busy: boolean;
}

export const SessionContext = createContext<SessionState>({
  session: undefined,
  stage: "explore",
  voiceState: "idle",
  sendMessage: async () => undefined,
  inputLocked: false,
  startVoice: async () => undefined,
  busy: false,
});

/** Reads the shared session state provided by `App`. */
export function useSessionState(): SessionState {
  return useContext(SessionContext);
}
