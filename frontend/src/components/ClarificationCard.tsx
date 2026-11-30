import { useEffect, useState } from "react";
import { useServerEvent } from "../events";
import { useSessionState } from "../session";
import { displayValue, scriptLang } from "./FieldRow";

interface Pending {
  fieldId: string;
  heard: string[];
  options: string[];
}

function heardParts(heard: unknown): string[] {
  if (!heard || typeof heard !== "object") return [];
  return Object.entries(heard as Record<string, unknown>).map(([key, value]) => {
    const text = displayValue(value);
    return `${key.replaceAll("_", " ")}: ${text || "____"}`;
  });
}

const clearListeners = new Set<() => void>();

/** Clears every clarification card, e.g. when the user sends text. */
export function clearClarifications(): void {
  for (const listener of [...clearListeners]) listener();
}

/** What was heard plus optional contrasting chips (CONTRACTS section 7). */
export function ClarificationCard() {
  const { sendMessage, busy, inputLocked } = useSessionState();
  const disabled = busy || inputLocked;
  const [items, setItems] = useState<Pending[]>([]);

  useEffect(() => {
    const clear = () => setItems([]);
    clearListeners.add(clear);
    return () => {
      clearListeners.delete(clear);
    };
  }, []);
  // Asking to confirm a value means the field is no longer ambiguous.
  useServerEvent("field_confirmation_needed", (event) =>
    setItems((current) => current.filter((entry) => entry.fieldId !== event.field_id)),
  );
  useServerEvent("clarification_needed", (event) => {
    const item: Pending = {
      fieldId: event.field_id,
      heard: heardParts(event.heard),
      options: (Array.isArray(event.options) ? event.options : [])
        .map(displayValue)
        .filter(Boolean),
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
  // The user's next spoken answer resolves the question.
  useServerEvent("transcript_final", () => setItems([]));

  // The card stays until the send succeeds (App clears it then), so a
  // choice made while locked is never lost.
  function choose(option: string) {
    void sendMessage(option);
  }

  return (
    <>
      {items.map((item) => (
        <div
          className="s02-card s02-clarify"
          role="status"
          key={item.fieldId}
        >
          <p className="s02-kicker">Need a little more</p>
          {item.heard.length > 0 && (
            <p className="s02-heard">Heard: {item.heard.join(", ")}</p>
          )}
          {item.options.length > 0 && (
            <div className="s02-actions" role="group" aria-label="Choose one">
              {item.options.map((option) => (
                <button
                  type="button"
                  key={option}
                  lang={scriptLang(option)}
                  disabled={disabled}
                  onClick={() => choose(option)}
                >
                  {option}
                </button>
              ))}
            </div>
          )}
          <p className="s02-prompt">You can also just say it.</p>
        </div>
      ))}
    </>
  );
}
