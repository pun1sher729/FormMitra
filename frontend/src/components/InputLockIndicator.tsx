import { useEffect, useRef, useState } from "react";
import { useServerEvent } from "../events";
import { useSessionState } from "../session";

const HINT_MS = 2500;

export const LOCK_LABEL = "FormMitra is answering — please wait";
/** Id of the element describing why the text input is disabled. */
export const LOCK_REASON_ID = "input-lock-reason";

/** Maps an `utterance_ignored.reason` to a hint; null shows nothing. */
function hintFor(reason: string): string | null {
  if (reason === "locked") return "I'll listen again right after this answer";
  if (reason === "background" || reason === "noise") {
    return "Didn't catch that as an answer";
  }
  return null;
}

/**
 * Announces the input lock and brief "ignored" hints. The ring state itself
 * is a CSS class on the mic button, driven by the same lock state.
 */
export function InputLockIndicator() {
  const { inputLocked, voiceState } = useSessionState();
  const [hint, setHint] = useState<string | null>(null);
  const timerRef = useRef<number | undefined>(undefined);

  useServerEvent("utterance_ignored", (event) => {
    const text = hintFor(event.reason);
    if (!text) return;
    if (timerRef.current !== undefined) window.clearTimeout(timerRef.current);
    setHint(text);
    timerRef.current = window.setTimeout(() => setHint(null), HINT_MS);
  });
  useEffect(() => {
    if (voiceState !== "idle" && voiceState !== "error") return;
    if (timerRef.current !== undefined) window.clearTimeout(timerRef.current);
    timerRef.current = undefined;
    setHint(null);
  }, [voiceState]);
  useEffect(
    () => () => {
      if (timerRef.current !== undefined) window.clearTimeout(timerRef.current);
    },
    [],
  );

  return (
    <div className="input-lock" aria-live="polite">
      <span id={LOCK_REASON_ID} className={inputLocked ? "input-lock-label" : "sr-only"}>
        {inputLocked ? LOCK_LABEL : ""}
      </span>
      {hint && <span className="input-lock-hint">{hint}</span>}
    </div>
  );
}
