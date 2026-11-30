import { useState } from "react";
import { useServerEvent } from "../events";

const MAX_SAMPLES = 200;

interface LastTurn {
  finalToTtsStartMs?: number | undefined;
  agentMs?: number | undefined;
  fillerEmitted?: boolean | undefined;
  gateIgnored?: number | undefined;
  lockMs?: number | null | undefined;
  generationId?: string | undefined;
}

type Metrics = Record<string, unknown>;

const METRIC_ROWS: [string, string][] = [
  ["filler_count", "Fillers spoken"],
  ["first_filler_audio_ms", "First filler audio (ms)"],
  ["answer_ready_ms", "Answer ready (ms)"],
  ["first_answer_audio_ms", "First answer audio (ms)"],
  ["answer_wait_ms", "Answer wait behind filler (ms)"],
  ["late_filler", "Late filler"],
  ["barge_in_during_filler", "Barge-in during filler"],
  ["stop_reason", "Filler stop reason"],
];

/** Nearest-rank percentile of an ascending list. */
function percentile(sorted: number[], p: number): number {
  const rank = Math.ceil((p / 100) * sorted.length);
  return sorted[Math.min(sorted.length, Math.max(1, rank)) - 1] ?? 0;
}

function show(value: unknown): string {
  if (value === null || value === undefined) return "n/a";
  if (typeof value === "boolean") return value ? "yes" : "no";
  return String(value);
}

/** Developer-only latency numbers, measured this session. */
export function LatencyReadout() {
  const [last, setLast] = useState<LastTurn>({});
  const [samples, setSamples] = useState<number[]>([]);
  const [metrics, setMetrics] = useState<Metrics>();

  useServerEvent("latency", (event) => {
    setLast((current) => {
      // Ignore stale latency events from a different generation.
      if (
        current.generationId &&
        event.generation_id &&
        current.generationId !== event.generation_id
      ) {
        return current;
      }
      return {
        ...current,
        finalToTtsStartMs: event.final_to_tts_start_ms,
        gateIgnored: event.gate_ignored,
        lockMs: event.lock_ms,
      };
    });
    const value = event.final_to_tts_start_ms;
    if (typeof value === "number") {
      setSamples((current) => [...current, value].slice(-MAX_SAMPLES));
    }
  });
  useServerEvent("turn_result", (event) => {
    const latency = event.latency ?? {};
    // New turn: drop the previous turn's latency-event fields (text turns
    // never get a latency event).
    setLast(() => ({
      generationId: event.generation_id,
      agentMs: typeof latency.agent_ms === "number" ? latency.agent_ms : undefined,
      fillerEmitted:
        typeof latency.filler_emitted === "boolean"
          ? latency.filler_emitted
          : undefined,
    }));
  });
  useServerEvent("filler_metrics", (event) => setMetrics(event));

  const sorted = [...samples].sort((a, b) => a - b);

  return (
    <section className="latency-readout" aria-labelledby="latency-readout-heading">
      <h3 id="latency-readout-heading">Latency</h3>
      <p className="latency-note">Measured this session</p>
      <dl>
        <dt>Last turn: final speech to TTS start (ms)</dt>
        <dd>{show(last.finalToTtsStartMs)}</dd>
        <dt>Last turn: agent time (ms)</dt>
        <dd>{show(last.agentMs)}</dd>
        <dt>Last turn: filler emitted</dt>
        <dd>{show(last.fillerEmitted)}</dd>
        <dt>Last turn: gate-ignored utterances</dt>
        <dd>{show(last.gateIgnored)}</dd>
        <dt>Last turn: input lock (ms)</dt>
        <dd>{show(last.lockMs)}</dd>
        <dt>Turns measured</dt>
        <dd>{sorted.length}</dd>
        <dt>p50 final to TTS start (ms)</dt>
        <dd>{sorted.length ? percentile(sorted, 50) : "n/a"}</dd>
        <dt>p95 final to TTS start (ms)</dt>
        <dd>{sorted.length ? percentile(sorted, 95) : "n/a"}</dd>
        {METRIC_ROWS.map(([key, label]) => (
          <div className="latency-row" key={key}>
            <dt>{label}</dt>
            <dd>{show(metrics?.[key])}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}
