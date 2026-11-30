import { useEffect, useSyncExternalStore } from "react";
import { createPortal } from "react-dom";
import { useServerEvent } from "../events";
import { useSessionState } from "../session";
import { useModalDialog } from "../dialogFocus";
import { Icon } from "./Icon";

const ECI_URL = "https://voters.eci.gov.in/";

interface Downloads {
  pdfUrl: string;
  jsonUrl: string;
}

interface OverlayState {
  open: boolean;
  urls: Downloads | null;
}

let state: OverlayState = { open: false, urls: null };
const subscribers = new Set<() => void>();

function update(patch: Partial<OverlayState>): void {
  state = { ...state, ...patch };
  for (const notify of [...subscribers]) notify();
}

function useOverlayState(): OverlayState {
  return useSyncExternalStore(
    (notify) => {
      subscribers.add(notify);
      return () => {
        subscribers.delete(notify);
      };
    },
    () => state,
  );
}

/** True while the completion overlay is open. */
export function useCompletionOpen(): boolean {
  return useOverlayState().open;
}

function NotSubmitted() {
  return (
    <p className="not-submitted">
      <strong>Not submitted to ECI.</strong> Verify the details and attachments
      on the official portal and submit there:{" "}
      <a href={ECI_URL} target="_blank" rel="noreferrer">
        voters.eci.gov.in
      </a>
    </p>
  );
}

function DownloadLinks({ urls }: { urls: Downloads }) {
  return (
    <div className="export-buttons">
      <a href={urls.pdfUrl} download>
        <Icon name="download" size={16} /> Download PDF
      </a>
      <a href={urls.jsonUrl} download>
        <Icon name="download" size={16} /> JSON
      </a>
    </div>
  );
}

/** Modal opened by `session_completed`; closes with Esc or Close. */
export function CompletionOverlay() {
  const { session } = useSessionState();
  const { open, urls } = useOverlayState();
  const sid = session?.session_id ?? session?.id;
  const completedAt = session?.completed_at ?? null;

  useServerEvent("session_completed", (event) => {
    const base = sid ? `/api/sessions/${sid}` : "";
    update({
      open: true,
      urls: {
        pdfUrl: event.pdf_url || `${base}/draft.pdf`,
        jsonUrl: event.json_url || `${base}/draft.json`,
      },
    });
  });

  // New session, or an edit after completion cleared `completed_at`.
  useEffect(() => {
    update({ open: false, urls: null });
  }, [sid]);
  useEffect(() => {
    if (!completedAt && state.open) update({ open: false });
  }, [completedAt]);

  const close = () => update({ open: false });
  const { dialogRef, headingRef } = useModalDialog(open, close);

  if (!open || !urls) return null;
  return createPortal(
    <div className="lifecycle-backdrop">
      <div
        ref={dialogRef}
        className="lifecycle-card completion-card"
        role="dialog"
        aria-modal="true"
        aria-labelledby="completion-title"
      >
        <svg className="completion-check" viewBox="0 0 52 52" aria-hidden="true">
          <circle className="completion-circle" cx="26" cy="26" r="24" />
          <path className="completion-tick" d="M14 27l8 8 16-17" />
        </svg>
        <h2 id="completion-title" ref={headingRef} tabIndex={-1}>
          Your draft is ready and saved
        </h2>
        <NotSubmitted />
        <DownloadLinks urls={urls} />
        <div className="lifecycle-actions">
          <button type="button" className="lifecycle-secondary" onClick={close}>
            Close
          </button>
        </div>
      </div>
    </div>,
    document.body,
  );
}

/**
 * `slot:review-complete`: persistent "Draft ready" state, derived from the
 * session's `completed_at` so it disappears when an edit clears it.
 */
export function DraftReadyPanel() {
  const { session } = useSessionState();
  const { open } = useOverlayState();
  if (!session?.completed_at) return null;
  return (
    <div className="draft-ready">
      <h3>Draft ready</h3>
      <NotSubmitted />
      <button
        type="button"
        className="lifecycle-secondary"
        aria-haspopup="dialog"
        disabled={open}
        onClick={() => {
          const sid = session.session_id ?? session.id;
          const base = `/api/sessions/${sid}`;
          update({
            open: true,
            urls: state.urls ?? {
              pdfUrl: `${base}/draft.pdf`,
              jsonUrl: `${base}/draft.json`,
            },
          });
        }}
      >
        View your saved draft
      </button>
    </div>
  );
}
