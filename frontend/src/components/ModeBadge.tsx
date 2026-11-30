import { useEffect, useState } from "react";
import { useServerEvent } from "../events";
import { uiLang, useResponseStyle } from "../i18n";
import { useSessionState } from "../session";

type Style = "english" | "hinglish";

const LABELS: Record<string, Record<Style, string>> = {
  EXPLORE: { english: "Exploring", hinglish: "Samajh rahe hain" },
  TRIAGE: {
    english: "Checking which form",
    hinglish: "Sahi form dhoondh rahe hain",
  },
  FILL: { english: "Filling your draft", hinglish: "Draft bhar rahe hain" },
  PAUSED: { english: "Paused", hinglish: "Ruke hue hain" },
  REVIEW: { english: "Reviewing", hinglish: "Review ho raha hai" },
  DRAFT_READY: { english: "Draft ready", hinglish: "Draft taiyaar hai" },
  DRAFT_APPROVED: { english: "Draft ready", hinglish: "Draft taiyaar hai" },
  ROUTED_ELSEWHERE: {
    english: "Guidance only (Form 8)",
    hinglish: "Sirf margdarshan (Form 8)",
  },
};

const PREFIX: Record<Style, string> = {
  english: "Current step",
  hinglish: "Abhi ka step",
};

/** Maps a `language_changed.style` value onto a supported label set. */
export function labelStyle(style: string | undefined): Style {
  return style === "hinglish" || style === "hindi_devanagari"
    ? "hinglish"
    : "english";
}

/** Shows the friendly current mode, following session and `mode_changed`. */
export function ModeBadge() {
  const { session } = useSessionState();
  const sessionMode = session?.mode;
  const [mode, setMode] = useState<string | undefined>(sessionMode);
  const style: Style = uiLang(useResponseStyle()) === "en" ? "english" : "hinglish";

  useEffect(() => {
    if (sessionMode) setMode(sessionMode);
  }, [sessionMode]);
  useServerEvent("mode_changed", (event) => setMode(event.mode));

  if (!mode) return null;
  const label = LABELS[mode]?.[style] ?? mode;
  return (
    <span
      className={`mode-badge mode-${mode.toLowerCase()}`}
      aria-label={`${PREFIX[style]}: ${label}`}
    >
      {label}
    </span>
  );
}
