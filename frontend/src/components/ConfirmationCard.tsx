import { useEffect, useState } from "react";
import { useServerEvent } from "../events";
import { useSessionState } from "../session";
import { displayValue, scriptLang, spokenSpellback } from "./FieldRow";

interface Pending {
  fieldId: string;
  value: string;
  spellback: string;
}

/** Moves keyboard focus to the message composer ("Change" buttons). */
export function focusComposer(): void {
  document.getElementById("message")?.focus();
}

/** Large value + spellback awaiting the user's "yes" (CONTRACTS section 7). */
export function ConfirmationCard() {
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

  useServerEvent("field_confirmation_needed", (event) => {
    // The transliteration card owns this confirmation.
    if (event.reason === "transliteration") return;
    const item: Pending = {
      fieldId: event.field_id,
      value: displayValue(event.value),
      spellback: typeof event.spellback === "string" ? event.spellback : "",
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
          className="s02-card s02-confirm"
          role="status"
          key={item.fieldId}
        >
          <p className="s02-kicker">Please confirm</p>
          <p className="s02-value" lang={scriptLang(item.value)}>
            {item.value}
          </p>
          {item.spellback && (
            <p className="s02-spell" aria-label={spokenSpellback(item.spellback)}>
              {item.spellback}
            </p>
          )}
          <p className="s02-prompt">Say &lsquo;yes, correct&rsquo; or say the correct value</p>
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
