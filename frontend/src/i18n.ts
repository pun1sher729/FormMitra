import { useState } from "react";
import { sessionId } from "./api";
import { useServerEvent } from "./events";
import { useSessionState } from "./session";
import type { SessionResponse } from "./types";

export type UiStyle = "english" | "hinglish" | "hindi_devanagari";
export type UiLang = "en" | "hinglish";

/** Normalizes backend style or language names onto a UI style. */
export function normalizeStyle(value: string | null | undefined): UiStyle {
  const v = (value ?? "").toLowerCase();
  if (v === "hinglish") return "hinglish";
  if (v === "hindi_devanagari" || v === "hindi" || v.startsWith("hi-") || v === "hi") {
    return "hindi_devanagari";
  }
  return "english";
}

/** The string table language for a style: anything non-English is Hinglish. */
export function uiLang(style: UiStyle): UiLang {
  return style === "english" ? "en" : "hinglish";
}

const STRINGS = {
  "chip.english": { en: "Replying in English", hinglish: "Replying in English" },
  "chip.hinglish": { en: "Hinglish mein jawab", hinglish: "Hinglish mein jawab" },
  "chip.hindi": { en: "हिंदी में जवाब", hinglish: "हिंदी में जवाब" },
  "chip.lock": { en: "You asked for this language", hinglish: "Aapne yeh bhasha maangi thi" },
  "toast.switched": {
    en: "Switched to {label} because you spoke {label}",
    hinglish: "{label} mein switch kiya kyunki aapne {label} mein baat ki",
  },
  "toast.switchedExplicit": {
    en: "Switched to {label} because you asked for it",
    hinglish: "{label} mein switch kiya kyunki aapne kaha",
  },
  "quick.eligible": { en: "Who can register?", hinglish: "Kaun register kar sakta hai?" },
  "quick.documents": { en: "Which documents?", hinglish: "Kaunse documents chahiye?" },
  "quick.aadhaar": { en: "Is Aadhaar required?", hinglish: "Aadhaar zaroori hai?" },
  "quick.duration": { en: "How long does it take?", hinglish: "Kitna time lagta hai?" },
  "quick.moved": { en: "Moved recently?", hinglish: "Haal hi mein shift kiya?" },
  "form.skipped": { en: "Skipped (optional)", hinglish: "Skip kiya (optional)" },
  "form.optional": { en: "Optional", hinglish: "Optional" },
  "form.item": { en: "Item {item}", hinglish: "Item {item}" },
  "review.blocking": { en: "Must fix before draft", hinglish: "Draft se pehle theek karein" },
  "review.warning": { en: "Please check", hinglish: "Zara check karein" },
  "review.manual": { en: "Do on the official form", hinglish: "Official form par karein" },
  "review.info": { en: "Good to know", hinglish: "Jaanna accha hai" },
  "review.generateDraft": { en: "Generate draft", hinglish: "Draft banayein" },
  "review.issues": { en: "Review findings", hinglish: "Review ke nateeje" },
  "review.goToField": { en: "Go to field", hinglish: "Field par jaayein" },
  "review.attachments": { en: "Attachments to keep ready", hinglish: "Attach karne ke documents" },
  "review.noVerify": { en: "FormMitra does not verify documents", hinglish: "FormMitra documents verify nahi karta" },
  "review.proofAge": { en: "Proof of age", hinglish: "Umar ka proof" },
  "review.proofResidence": { en: "Proof of residence", hinglish: "Pate ka proof" },
  "review.photo": { en: "Photograph", hinglish: "Photograph" },
  "declaration.title": { en: "Declaration (exact official wording)", hinglish: "Declaration (official wording, jaisa hai waisa)" },
  "declaration.warning": {
    en: "Read this carefully. FormMitra cannot sign or submit for you.",
    hinglish: "Ise dhyan se padhein. FormMitra aapki taraf se sign ya submit nahi kar sakta.",
  },
  "declaration.source": { en: "Source: official Form 6, page {page}", hinglish: "Source: official Form 6, page {page}" },
  "declaration.unavailable": { en: "The declaration text is not available right now.", hinglish: "Declaration ka text abhi available nahi hai." },
} as const;

export type StringKey = keyof typeof STRINGS;

/** Looks up a UI string, filling `{name}` placeholders. */
export function t(
  key: StringKey,
  style: UiStyle,
  vars: Record<string, string> = {},
): string {
  let text: string = STRINGS[key][uiLang(style)];
  for (const [name, value] of Object.entries(vars)) {
    text = text.replaceAll(`{${name}}`, value);
  }
  return text;
}

/** Current reply style: session value first, then `language_changed`. */
export function useResponseStyle(override?: SessionResponse): UiStyle {
  const { session: contextSession } = useSessionState();
  // App renders the provider, so it passes its own session explicitly.
  const session = override ?? contextSession;
  const id = session ? sessionId(session) : undefined;
  const [live, setLive] = useState<{ id: string | undefined; style: UiStyle }>();
  useServerEvent("language_changed", (event) =>
    setLive({ id, style: normalizeStyle(event.style) }),
  );
  if (live && live.id === id) return live.style;
  return normalizeStyle(session?.response_style ?? session?.response_language);
}

/** True when the text contains Devanagari characters. */
export function isDevanagari(text: string): boolean {
  return /[\u0900-\u097F]/.test(text);
}

/** `lang` attribute for a caption: "hi" for Devanagari, otherwise unset. */
export function captionLang(text: string): "hi" | undefined {
  return isDevanagari(text) ? "hi" : undefined;
}
