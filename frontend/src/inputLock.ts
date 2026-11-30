import { useCallback, useEffect, useRef, useState } from "react";
import { useServerEvent } from "./events";

/** Local safety net; the backend owns the real lock timeout. */
export const LOCK_SAFETY_MS = 25_000;

export const LOCK_MESSAGE = "Please wait for the answer…";

export interface InputLock {
  locked: boolean;
  /** Marks input as locked locally, e.g. after a 409 TURN_IN_PROGRESS. */
  lock: (ms?: number) => void;
  /** Clears the lock immediately, e.g. when voice stops or drops. */
  clear: () => void;
}

/** Tracks `input_locked` events with a 25 s local safety timeout. */
export function useInputLock(): InputLock {
  const [locked, setLocked] = useState(false);
  const timerRef = useRef<number | undefined>(undefined);

  const clearTimer = useCallback(() => {
    if (timerRef.current !== undefined) window.clearTimeout(timerRef.current);
    timerRef.current = undefined;
  }, []);

  const apply = useCallback(
    (next: boolean, ms: number = LOCK_SAFETY_MS) => {
      clearTimer();
      setLocked(next);
      if (next) {
        timerRef.current = window.setTimeout(() => {
          console.debug("input lock cleared locally without an unlock event");
          timerRef.current = undefined;
          setLocked(false);
        }, ms);
      }
    },
    [clearTimer],
  );

  useServerEvent("input_locked", (event) => apply(Boolean(event.locked)));
  useEffect(() => clearTimer, [clearTimer]);

  const lock = useCallback((ms?: number) => apply(true, ms), [apply]);
  const clear = useCallback(() => apply(false), [apply]);
  return { locked, lock, clear };
}
