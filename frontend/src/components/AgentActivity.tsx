import { useEffect, useState } from "react";
import { useServerEvent } from "../events";
import { uiLang, useResponseStyle } from "../i18n";

type Style = "english" | "hinglish";
type ChipKind = "guide" | "saved" | "confirm" | "clarify" | "review" | "rejected";

interface Chip {
  key: string;
  kind: ChipKind;
  turnId: string;
  hasFields: boolean;
  code?: string | undefined;
}

const LABELS: Record<ChipKind, Record<Style, string>> = {
  guide: {
    english: "Checking the reviewed Form 6 guide…",
    hinglish: "Form 6 ki reviewed guide dekh rahe hain…",
  },
  saved: { english: "Saved to draft", hinglish: "Draft mein save ho gaya" },
  confirm: {
    english: "Waiting for your confirmation",
    hinglish: "Aapki confirmation ka intezaar hai",
  },
  clarify: { english: "Asking to clarify", hinglish: "Spasht karne ko pooch rahe hain" },
  review: { english: "Preparing review", hinglish: "Review taiyaar kar rahe hain" },
  rejected: {
    english: "Couldn't do that yet",
    hinglish: "Abhi yeh nahi ho paya",
  },
};

const clearListeners = new Set<() => void>();

/** Clears visible chips, e.g. when the user sends a text message. */
export function clearAgentActivity(): void {
  for (const listener of [...clearListeners]) listener();
}

/** Compact live row of tool-activity chips for the latest agent turn. */
export function AgentActivity() {
  const [chips, setChips] = useState<Chip[]>([]);
  const [confirmTurns, setConfirmTurns] = useState<string[]>([]);
  const style: Style = uiLang(useResponseStyle()) === "en" ? "english" : "hinglish";

  useEffect(() => {
    const clear = () => {
      setChips([]);
      setConfirmTurns([]);
    };
    clearListeners.add(clear);
    return () => {
      clearListeners.delete(clear);
    };
  }, []);

  useServerEvent("transcript_final", () => {
    setChips([]);
    setConfirmTurns([]);
  });
  useServerEvent("field_confirmation_needed", (event) =>
    setConfirmTurns((current) => [...current, event.turn_id]),
  );
  useServerEvent("agent_action", (event) => {
    let kind: ChipKind | undefined;
    if (event.status === "rejected") kind = "rejected";
    else if (event.tool === "retrieve_form6_faq") {
      kind = event.status === "started" ? "guide" : undefined;
    } else if (event.status === "ok") {
      if (event.tool === "propose_field_values") {
        // Resolved at render time: confirmation vs saved.
        kind = "saved";
      } else if (event.tool === "ask_clarification") kind = "clarify";
      else if (event.tool === "prepare_review") kind = "review";
    }
    const key = `${event.turn_id}:${event.tool}`;
    setChips((current) => {
      const rest = current.filter((chip) => chip.key !== key);
      if (event.status === "ok" && event.tool === "retrieve_form6_faq") {
        // Keep the guide chip until the next clear (text mode replays
        // started and ok back to back).
        return current;
      }
      if (!kind) return rest;
      return [
        ...rest,
        {
          key,
          kind,
          turnId: event.turn_id,
          hasFields: Boolean(event.field_ids?.length),
          code: event.code,
        },
      ];
    });
  });

  const visible = chips.flatMap((chip): Array<{ key: string; kind: ChipKind }> => {
    if (chip.kind !== "saved") return [{ key: chip.key, kind: chip.kind }];
    // "Saved" needs status ok, code COMMITTED and non-empty field_ids.
    if (confirmTurns.includes(chip.turnId) || chip.code === "FIELD_REQUIRES_CONFIRMATION") {
      return [{ key: chip.key, kind: "confirm" }];
    }
    return chip.code === "COMMITTED" && chip.hasFields
      ? [{ key: chip.key, kind: "saved" }]
      : [];
  });

  return (
    <div className="agent-activity">
      {visible.map((chip) => (
        <span className={`activity-chip chip-${chip.kind}`} key={chip.key}>
          {LABELS[chip.kind][style]}
        </span>
      ))}
    </div>
  );
}
