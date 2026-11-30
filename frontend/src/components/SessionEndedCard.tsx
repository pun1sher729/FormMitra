import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { useServerEvent } from "../events";
import { useSessionState } from "../session";
import { useModalDialog } from "../dialogFocus";
import { useCompletionOpen } from "./CompletionOverlay";

type EndReason = "silence" | "user_ended";

const TITLES: Record<EndReason, string> = {
  silence: "Call ended due to inactivity — your answers are saved",
  user_ended: "Paused — your answers are saved",
};

/**
 * Shown after the voice connection closes because of silence or the End
 * button. Never shown when the user interrupts the disconnect message, since
 * no `session_ending` event arrives then.
 */
export function SessionEndedCard() {
  const { session, voiceState, startVoice } = useSessionState();
  const completionOpen = useCompletionOpen();
  const [reason, setReason] = useState<EndReason | null>(null);

  useServerEvent("session_ending", (event) => {
    if (event.reason === "silence" || event.reason === "user_ended") {
      setReason(event.reason);
    }
  });
  // Only a new connection attempt clears the reason. Clearing on listening or
  // speaking would wipe a `session_ending` that arrives before the close.
  useEffect(() => {
    if (voiceState === "connecting") setReason(null);
  }, [voiceState]);
  useEffect(() => {
    if (completionOpen) setReason(null);
  }, [completionOpen]);

  const open =
    reason !== null &&
    !completionOpen &&
    (voiceState === "idle" || voiceState === "error");
  const close = () => setReason(null);
  const { dialogRef, headingRef } = useModalDialog(open, close);

  if (!open || !reason) return null;
  const count = session?.progress?.complete ?? 0;

  return createPortal(
    <div className="lifecycle-backdrop">
      <div
        ref={dialogRef}
        className="lifecycle-card"
        role="dialog"
        aria-modal="true"
        aria-labelledby="session-ended-title"
      >
        <h2 id="session-ended-title" ref={headingRef} tabIndex={-1}>
          {TITLES[reason]}
        </h2>
        <p className="lifecycle-strong">Your draft has not been submitted.</p>
        <p>
          {count} {count === 1 ? "field" : "fields"} confirmed so far.
        </p>
        <div className="lifecycle-actions">
          <button
            type="button"
            className="primary-action"
            onClick={() => {
              close();
              void startVoice();
            }}
          >
            Continue where I left off
          </button>
          <button
            type="button"
            className="lifecycle-secondary"
            onClick={() => {
              close();
              window.setTimeout(
                () => document.getElementById("message")?.focus(),
                0,
              );
            }}
          >
            Continue by typing
          </button>
        </div>
      </div>
    </div>,
    document.body,
  );
}
