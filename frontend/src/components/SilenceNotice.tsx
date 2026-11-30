import { useCallback, useEffect, useState } from "react";
import { useServerEvent } from "../events";
import { useSessionState } from "../session";

const NUDGE_ATTR = "silenceNudge";
const FILLED_ATTR = "silenceFilled";

function setRootFlag(name: string, on: boolean): void {
  if (on) document.documentElement.dataset[name] = "1";
  else delete document.documentElement.dataset[name];
}

/**
 * Gentle caption under the mic for the 6 s silence nudge. CSS reads two flags
 * on the root element to pulse the mic button and, when the form is filled,
 * to highlight the review panel's primary action.
 */
export function SilenceNotice() {
  const { voiceState, busy } = useSessionState();
  const [text, setText] = useState("");

  const clear = useCallback(() => {
    setText("");
    setRootFlag(NUDGE_ATTR, false);
    setRootFlag(FILLED_ATTR, false);
  }, []);

  useServerEvent("silence_prompt", (event) => {
    setText(event.text?.trim() ?? "");
    setRootFlag(NUDGE_ATTR, true);
    setRootFlag(FILLED_ATTR, event.form_status === "filled");
  });
  useServerEvent("transcript_partial", clear);
  useServerEvent("transcript_final", clear);

  useEffect(() => {
    if (voiceState === "idle" || voiceState === "error") clear();
  }, [voiceState, clear]);
  // A typed message sent while connected also answers the nudge.
  useEffect(() => {
    if (busy) clear();
  }, [busy, clear]);
  useEffect(() => clear, [clear]);

  return (
    <div className="silence-notice" aria-live="polite">
      {text && <p>{text}</p>}
    </div>
  );
}
