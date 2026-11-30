import { useEffect, useState } from "react";
import { sessionId } from "../api";
import { useServerEvent } from "../events";
import { normalizeStyle, t, useResponseStyle, type UiStyle } from "../i18n";
import { useSessionState } from "../session";

const TOAST_MS = 6000;
const TOAST_KEY = "formmitra.languageToast.";

function chipKey(style: UiStyle) {
  return style === "hinglish"
    ? "chip.hinglish"
    : style === "hindi_devanagari"
      ? "chip.hindi"
      : "chip.english";
}

function chipLang(style: UiStyle): string | undefined {
  return style === "hindi_devanagari"
    ? "hi"
    : style === "hinglish"
      ? "hi-Latn"
      : undefined;
}

/** Marks the toast as shown for this session; false if it already was. */
function claimToast(id: string): boolean {
  try {
    if (window.sessionStorage.getItem(TOAST_KEY + id)) return false;
    window.sessionStorage.setItem(TOAST_KEY + id, "1");
  } catch {
    // Storage unavailable: show it; a repeat is harmless.
  }
  return true;
}

/** `slot:conversation-header`: shows the reply language, with a one-time switch hint. */
export function LanguageChip() {
  const { session } = useSessionState();
  const id = session ? sessionId(session) : undefined;
  const style = useResponseStyle();
  const [liveLocked, setLiveLocked] = useState<{ id: string | undefined; locked: boolean }>();
  const [toast, setToast] = useState<string>();
  const locked = liveLocked && liveLocked.id === id
    ? liveLocked.locked
    : Boolean(session?.language_locked);

  useServerEvent("language_changed", (event) => {
    const next = normalizeStyle(event.style);
    const explicit = event.source === "explicit";
    setLiveLocked({ id, locked: event.locked });
    if (next === style || !id || !claimToast(id)) return;
    const name = next === "hinglish" ? "Hinglish" : next === "hindi_devanagari" ? "Hindi" : "English";
    setToast(
      t(explicit ? "toast.switchedExplicit" : "toast.switched", next, {
        label: name,
      }),
    );
  });

  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(() => setToast(undefined), TOAST_MS);
    return () => window.clearTimeout(timer);
  }, [toast]);

  const lockText = t("chip.lock", style);
  return (
    <div className="language-area">
      <span className="language-chip" aria-live="polite" lang={chipLang(style)}>
        {t(chipKey(style), style)}
        {locked && (
          <span className="language-lock" title={lockText} aria-label={lockText}>
            <span aria-hidden="true">🔒</span>
          </span>
        )}
      </span>
      {toast && <p className="language-toast" role="status">{toast}</p>}
    </div>
  );
}