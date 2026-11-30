import type { ReactNode } from "react";
import type { LiveCandidateEvent } from "../events";
import { useSessionState } from "../session";
import type { FieldStatus, FormField } from "../types";
import { Icon } from "./Icon";

export interface FieldRowProps {
  field: FormField;
  candidate?: LiveCandidateEvent | undefined;
  wasUpdated: boolean;
  isActive: boolean;
}

interface StoredCandidate {
  value: unknown;
  status: string;
  spellback: string | null;
  error: string | null;
}

/** Renders a candidate or field value as short display text. */
export function displayValue(value: unknown): string {
  if (value == null) return "";
  if (typeof value === "object") {
    try {
      return JSON.stringify(value);
    } catch {
      return "";
    }
  }
  return String(value);
}

/** True when the text contains Devanagari characters. */
export function hasDevanagari(text: string): boolean {
  return /[\u0900-\u097F]/.test(text);
}

function ambiguityError(ambiguity: unknown): string | null {
  if (!ambiguity || typeof ambiguity !== "object") return null;
  const error = (ambiguity as { error?: unknown }).error;
  return typeof error === "string" && error ? error : null;
}

const SCRIPT_RANGES: Array<[RegExp, string]> = [
  [/[ऀ-ॿ]/, "hi"],
  [/[ঀ-৿]/, "bn"],
  [/[઀-૿]/, "gu"],
  [/[਀-੿]/, "pa"],
  [/[଀-୿]/, "or"],
  [/[஀-௿]/, "ta"],
  [/[ఀ-౿]/, "te"],
  [/[ಀ-೿]/, "kn"],
  [/[ഀ-ൿ]/, "ml"],
];

/** BCP 47 language for the Indic script in the text, if any. */
export function scriptLang(text: string): string | undefined {
  return SCRIPT_RANGES.find(([pattern]) => pattern.test(text))?.[1];
}

/**
 * Finds the stored candidate for a field. `session.candidates` is a record
 * keyed by field id, but items also carry `field_id` per CONTRACTS, so an
 * array is tolerated too.
 */
function findStoredCandidate(
  candidates: unknown,
  fieldKey: string,
): StoredCandidate | undefined {
  if (!candidates || typeof candidates !== "object") return undefined;
  let item: unknown;
  if (Array.isArray(candidates)) {
    item = candidates.find(
      (entry) =>
        entry && typeof entry === "object" &&
        (entry as { field_id?: unknown }).field_id === fieldKey,
    );
  } else {
    item = (candidates as Record<string, unknown>)[fieldKey];
  }
  if (!item || typeof item !== "object") return undefined;
  const raw = item as Record<string, unknown>;
  return {
    value: raw.value,
    status: typeof raw.status === "string" ? raw.status : "candidate",
    spellback: typeof raw.spellback === "string" ? raw.spellback : null,
    error: ambiguityError(raw.ambiguity),
  };
}

function effectiveStatus(field: FormField): FieldStatus {
  switch (field.status) {
    case undefined:
      return field.value ? "confirmed" : "unfilled";
    case "complete":
      return "confirmed";
    case "missing":
      return "unfilled";
    case "needs_review":
      return "invalid";
    default:
      return field.status;
  }
}

/** Letters separated by spaces, for screen readers. */
export function spokenSpellback(spellback: string): string {
  return Array.from(spellback).filter((ch) => !/[\s\-,]/.test(ch)).join(" ");
}

export function FieldRow({ field, candidate, wasUpdated, isActive }: FieldRowProps) {
  const { session } = useSessionState();
  const stored = findStoredCandidate(session?.candidates, field.key);
  let status = effectiveStatus(field);
  // A pending confirmation outranks an older confirmed value.
  if (stored?.status === "requires_confirmation") {
    status = "requires_confirmation";
  } else if (status === "unfilled" && stored) {
    status = "candidate";
  }
  // Partial speech is always shown as unsaved, never as a green check.
  const live = candidate && status !== "requires_confirmation" ? candidate : undefined;
  if (live) status = "candidate";

  const issue = session?.issues?.find((item) => item.field_id === field.key);
  const shown = stored ? displayValue(stored.value) : "";
  const pending = status === "requires_confirmation";
  const previous = pending && field.value && field.value !== shown ? field.value : "";
  const value = pending ? shown || field.value || "" : field.value || shown;
  const active = isActive && status === "unfilled";
  const heard = live ? displayValue(live.value) : shown;

  let icon: ReactNode;
  let text: ReactNode;
  let note: string | null = null;
  switch (status) {
    case "confirmed":
      icon = <Icon name="check" size={14} />;
      text = <p lang={scriptLang(value)}>{value}</p>;
      break;
    case "candidate":
      icon = "•••";
      text = (
        <p lang={scriptLang(heard)}>Heard: {heard} (not saved)</p>
      );
      note = live ? "Waiting for final speech and validation" : null;
      break;
    case "requires_confirmation":
      icon = "?";
      text = (
        <>
          <p lang={scriptLang(value)}>{value}</p>
          {stored?.spellback && (
            <span className="field-spellback" aria-label={spokenSpellback(stored.spellback)}>
              {stored.spellback}
            </span>
          )}
        </>
      );
      note = previous
        ? `Waiting for your yes (saved value: ${previous})`
        : "Waiting for your yes";
      break;
    case "invalid":
      icon = "!";
      text = <p>{stored?.error || issue?.message || (value ? `${value} (needs review)` : "Needs review")}</p>;
      break;
    case "not_applicable":
      icon = "–";
      text = <p>Skipped (optional)</p>;
      break;
    case "manually_required":
      icon = "i";
      text = <p>Complete on the official form</p>;
      break;
    default:
      icon = "—";
      text = <p>Not added yet</p>;
  }

  const classes = [
    "form-field",
    `status-${status.replaceAll("_", "-")}`,
    status === "confirmed" && value ? "filled" : "",
    status === "candidate" || status === "requires_confirmation" ? "candidate" : "",
    wasUpdated ? "just-saved" : "",
    active ? "active-field" : "",
  ].filter(Boolean).join(" ");

  return (
    <div className={classes}>
      <span className="field-state" aria-hidden="true">{icon}</span>
      <div>
        <small>{field.label}{active ? <em>Agent asking now</em> : null}</small>
        {text}
        {note && <span className="candidate-note">{note}</span>}
        {wasUpdated && <span className="saved-note">Saved to draft</span>}
      </div>
    </div>
  );
}
