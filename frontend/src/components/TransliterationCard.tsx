import { useEffect, useState } from "react";
import { useServerEvent } from "../events";
import { useSessionState } from "../session";
import type { SessionResponse } from "../types";
import { focusComposer } from "./ConfirmationCard";
import { displayValue, scriptLang } from "./FieldRow";

interface Pending {
  fieldId: string;
  english: string;
  proposed: string;
  lang: string | undefined;
}

const SCRIPT_NAMES: Record<string, string> = {
  devanagari: "hi", bengali: "bn", gujarati: "gu", gurmukhi: "pa",
  oriya: "or", odia: "or", tamil: "ta", telugu: "te", kannada: "kn",
  malayalam: "ml",
};

/** Language tag from the payload's `lang` or `script`, if recognisable. */
function payloadLang(lang?: string, script?: string): string | undefined {
  if (lang) return lang;
  return script ? SCRIPT_NAMES[script.toLowerCase()] : undefined;
}

/** Finds the English source value for a field in candidates or the form. */
function sourceValue(session: SessionResponse | undefined, id: string): string {
  const candidates = session?.candidates as Record<string, { value?: unknown }> | undefined;
  const fromCandidate = candidates?.[id]?.value;
  if (fromCandidate != null) return displayValue(fromCandidate);
  const raw = session?.form?.fields ?? session?.fields;
  if (Array.isArray(raw)) {
    const found = raw.find((field) => field.key === id);
    return found?.value ? String(found.value) : "";
  }
  const entry = raw?.[id];
  if (entry && typeof entry === "object") {
    return displayValue((entry as { value?: unknown }).value);
  }
  return displayValue(entry);
}

/** English name beside the proposed Devanagari spelling (S4.3). */
export function TransliterationCard() {
  const { session, sendMessage, busy, inputLocked } = useSessionState();
  const disabled = busy || inputLocked;
  const [items, setItems] = useState<Pending[]>([]);

  useEffect(() => {
    if (!session?.candidates) return;
    const candidates = session.candidates;
    setItems((current) => current.filter(
      (item) => candidates[item.fieldId]?.status === "requires_confirmation",
    ));
  }, [session]);

  useServerEvent("transliteration_proposed", (event) => {
    // Official-language fields are completed on the paper form: no card.
    if (event.manual === true || event.status === "manually_required") return;
    const item: Pending = {
      fieldId: event.field_id,
      english: sourceValue(session, event.source_field_id),
      proposed: displayValue(event.value),
      lang: payloadLang(event.lang, event.script) ?? scriptLang(displayValue(event.value)),
    };
    setItems((current) => [
      ...current.filter((entry) => entry.fieldId !== item.fieldId),
      item,
    ]);
  });
  useServerEvent("candidate_cleared", (event) => {
    const cleared = new Set(event.field_ids);
    setItems((current) => current.filter((entry) => !cleared.has(entry.fieldId)));
  });

  return (
    <>
      {items.map((item) => (
        <div
          className="s02-card s02-translit"
          role="status"
          key={item.fieldId}
        >
          <p className="s02-kicker">Proposed spelling</p>
          <div className="s02-pair">
            {item.english && <span className="s02-value s02-english">{item.english}</span>}
            <span className="s02-arrow" aria-hidden="true">&rarr;</span>
            <span className="s02-value" lang={item.lang}>{item.proposed}</span>
          </div>
          <p className="s02-warning">
            <span aria-hidden="true">&#9888; </span>
            Automatic spelling can be wrong &mdash; please check carefully
          </p>
          <div className="s02-actions">
            <button type="button" className="s02-primary" disabled={disabled} onClick={() => void sendMessage("yes, correct")}>
              Yes, correct
            </button>
            <button type="button" onClick={focusComposer}>Change</button>
          </div>
        </div>
      ))}
    </>
  );
}
