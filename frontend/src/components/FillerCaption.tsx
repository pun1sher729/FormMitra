import { useEffect, useState } from "react";
import { useServerEvent } from "../events";
import { useSessionState } from "../session";

/** Recent filler texts, so spoken fillers are not echoed into the history. */
const recentFillers = new Set<string>();

/** True when `text` is a filler line the agent just spoke. */
export function isFillerText(text: string): boolean {
  return recentFillers.has(text.trim());
}

/**
 * Muted "thinking" caption for fillers. Shows only the latest filler and is
 * removed when the answer, an error or a barge-in arrives. Never part of the
 * conversation history.
 */
export function FillerCaption() {
  const { voiceState } = useSessionState();
  const [filler, setFiller] = useState<{ text: string; lang?: string } | null>(
    null,
  );

  // The call is over: a filler can no longer be followed by an answer.
  useEffect(() => {
    if (voiceState === "idle" || voiceState === "error") setFiller(null);
  }, [voiceState]);

  useServerEvent("assistant_filler", (event) => {
    const line = event.text?.trim();
    if (!line) return;
    recentFillers.add(line);
    setFiller(event.lang ? { text: line, lang: event.lang } : { text: line });
  });
  useServerEvent("turn_result", () => setFiller(null));
  useServerEvent("error", () => setFiller(null));
  useServerEvent("voice_state", (event) => {
    if (event.barge_in) setFiller(null);
  });

  return (
    <div className="filler-caption">
      {filler && (
        <p lang={filler.lang ? (filler.lang === "hi" ? "hi-Latn" : "en") : undefined}>
          {filler.text}
          <span className="filler-dots" aria-hidden="true">
            <i /><i /><i />
          </span>
        </p>
      )}
    </div>
  );
}
