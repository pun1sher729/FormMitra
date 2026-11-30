import { useEffect, useId, useMemo, useRef, useState, type CSSProperties } from "react";
import { api } from "../api";
import type { FormField, FormItem, FormPreview } from "../types";

export interface FormPreviewViewProps {
  sessionId?: string | undefined;
  revision: number;
  /** Fields of the live session; a change in any value refreshes the marks. */
  fields: FormField[];
  awaiting?: string | null | undefined;
  activeField?: string | null | undefined;
  mode?: string | undefined;
}

const FONT = "Helvetica, Arial, sans-serif";

function markKey(mark: FormItem): string {
  return JSON.stringify(mark);
}

const ANCHORS = { start: "start", middle: "middle", end: "end" } as const;

/** Draws one answer mark, or one item of the blank form when it has no status. */
function Mark({ mark, fresh }: { mark: FormItem; fresh: boolean }) {
  const className = mark.status ? `form-mark ${mark.status}${fresh ? " fresh" : ""}` : "form-template";
  switch (mark.kind) {
    case "text":
      return (
        <text
          className={className}
          x={mark.x}
          y={mark.y}
          fontSize={mark.size}
          fontFamily={FONT}
          fontWeight={!mark.status && !mark.font?.includes("Bold") ? 400 : 700}
          textAnchor={ANCHORS[mark.anchor]}
          style={mark.color ? { fill: mark.color } : undefined}
        >
          {mark.text}
        </text>
      );
    case "tick":
      return (
        <polyline
          className={className}
          points={mark.points.map((point) => point.join(",")).join(" ")}
          fill="none"
          strokeWidth={1.8}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      );
    case "line":
      return (
        <line
          className={className}
          x1={mark.x0} x2={mark.x1} y1={mark.y} y2={mark.y}
          strokeWidth={mark.line_width ?? 0.9}
          style={mark.color ? { stroke: mark.color } : undefined}
        />
      );
    case "blank":
      return <rect x={mark.x} y={mark.y} width={mark.width} height={mark.height} fill="#fff" />;
    case "rect":
      return (
        <rect
          x={mark.x} y={mark.y} width={mark.width} height={mark.height}
          fill={mark.fill ?? "none"} stroke={mark.stroke ?? "none"} strokeWidth={mark.line_width ?? 0.8}
        />
      );
  }
}

/** The printed form's pages with the session's answers drawn in place. */
export function FormPreviewView({ sessionId, revision, fields, awaiting, activeField, mode }: FormPreviewViewProps) {
  const [preview, setPreview] = useState<FormPreview>();
  const [page, setPage] = useState(0);
  const [expanded, setExpanded] = useState(false);
  const [fresh, setFresh] = useState<Set<string>>(new Set());
  const stampFilterId = `stamp-ink-${useId().replaceAll(":", "")}`;
  const known = useRef<Set<string>>(new Set());
  const closeRef = useRef<HTMLButtonElement>(null);
  // Candidates change without a new revision, so values are part of the key.
  const signature = useMemo(
    () => fields.map((field) => `${field.key}=${field.status ?? ""}:${field.value ?? ""}`).join("|"),
    [fields],
  );

  useEffect(() => {
    if (!sessionId) return;
    let active = true;
    const timer = window.setTimeout(() => {
      api.formPreview(sessionId).then((next) => {
        if (!active) return;
        const keys = next.marks.map(markKey);
        const added = keys.filter((key) => !known.current.has(key));
        if (known.current.size && added.length) {
          setFresh(new Set(added));
          // Turn to the page that just changed.
          const changed = next.marks.find((mark) => added.includes(markKey(mark)));
          if (changed) setPage(changed.page);
        }
        known.current = new Set(keys);
        const focused = next.highlights[0];
        if (focused) setPage(focused.page);
        setPreview(next);
      }).catch(() => undefined);
    }, 120);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [sessionId, revision, signature, awaiting, activeField, mode]);

  useEffect(() => {
    if (!fresh.size) return;
    const timer = window.setTimeout(() => setFresh(new Set()), 1800);
    return () => window.clearTimeout(timer);
  }, [fresh]);

  useEffect(() => {
    if (!expanded) return;
    closeRef.current?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setExpanded(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [expanded]);

  if (!sessionId) {
    return <p className="official-form-empty">Start a conversation to see your answers on the form.</p>;
  }
  if (!preview) {
    return <p className="official-form-empty">Loading the form…</p>;
  }

  const { width, height } = preview.page_size;
  const candidates = preview.marks.some((mark) => mark.status === "candidate");
  const image = preview.pages[page];
  const pageView = (
    <div
      className="official-page"
      data-state={mode === "DRAFT_READY" ? "draft-ready" : undefined}
      style={{ aspectRatio: `${width} / ${height}` }}
    >
      {image && <img src={image} alt={`${preview.title}, page ${page + 1}`} draggable={false} />}
      <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" role={image ? undefined : "img"} aria-label={image ? undefined : preview.title} aria-hidden={image ? true : undefined}>
        {preview.background
          .filter((item) => item.page === page)
          .map((item, index) => <Mark key={`template-${index}`} mark={item} fresh={false} />)}
        {preview.highlights.filter((region) => region.page === page).map((region) => (
          <rect
            key={region.field_id}
            className="form-field-highlight"
            data-field-id={region.field_id}
            x={region.x} y={region.y} width={region.width} height={region.height} rx={4}
          >
            <title>{fields.find((field) => field.key === region.field_id)?.label ?? region.field_id} — waiting for confirmation</title>
          </rect>
        ))}
        {preview.marks
          .filter((mark) => mark.page === page)
          // White-outs first, so they never cover a mark.
          .sort((a, b) => Number(a.kind !== "blank") - Number(b.kind !== "blank"))
          .map((mark) => {
            const key = markKey(mark);
            return <Mark key={key} mark={mark} fresh={fresh.has(key)} />;
          })}
      </svg>
      <div className="form-stamp-stage" aria-hidden="true">
        <div className="form-stamp">
          <div className="form-stamp-face" style={{ "--stamp-ink": `url(#${stampFilterId})` } as CSSProperties}>
            <small>FormMitra · Form 6</small>
            <strong>Submitted</strong>
            <small>{new Date().toLocaleDateString("en-IN", { day: "2-digit", month: "short", year: "numeric" })}</small>
          </div>
        </div>
        <div className="form-stamp-shadow" />
        <div className="form-stamp-tool">
          <svg viewBox="0 0 230 122" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <linearGradient id={`${stampFilterId}-wood`} x1="0" y1="0" x2="1" y2="1">
                <stop offset="0" stopColor="#b87c4d" />
                <stop offset="1" stopColor="#94602f" />
              </linearGradient>
              <radialGradient id={`${stampFilterId}-knob`} cx=".35" cy=".3" r=".85">
                <stop offset="0" stopColor="#a86d42" />
                <stop offset="1" stopColor="#5f361d" />
              </radialGradient>
            </defs>
            <rect x="18" y="106" width="194" height="14" rx="5" fill="#26237a" />
            <rect x="2" y="16" width="226" height="98" rx="14" fill="#6b3f22" />
            <rect x="2" y="2" width="226" height="100" rx="14" fill={`url(#${stampFilterId}-wood)`} />
            <path d="M14 30 Q80 24 140 30 T216 28 M14 52 Q90 58 150 50 T216 54 M14 78 Q70 72 130 80 T216 76" fill="none" stroke="#6b3f22" strokeOpacity=".25" strokeWidth="1.5" />
            <ellipse cx="126" cy="64" rx="42" ry="16" fill="#000" opacity=".28" />
            <ellipse cx="115" cy="56" rx="30" ry="14" fill="#5f361d" />
            <path d="M88 52 Q98 34 94 20 L136 20 Q132 34 142 52 Z" fill="#7c4a2a" />
            <ellipse cx="115" cy="16" rx="42" ry="24" fill={`url(#${stampFilterId}-knob)`} />
            <ellipse cx="106" cy="9" rx="26" ry="11" fill="#c08556" opacity=".55" />
          </svg>
        </div>
      </div>
      {/* <span className="official-page-stamp">Draft · not submitted</span> */}
    </div>
  );
  const controls = (
    <div className="official-form-controls">
      {preview.pages.length > 1 ? (
        <div className="official-form-pages" role="group" aria-label="Official form page">
          {preview.pages.map((_, index) => (
            <button key={index} type="button" aria-pressed={page === index} onClick={() => setPage(index)}>
              Page {index + 1}
            </button>
          ))}
        </div>
      ) : <span />}
      <button type="button" className="official-form-zoom" onClick={() => setExpanded(!expanded)} ref={expanded ? closeRef : undefined}>
        {expanded ? "Close" : "Enlarge"}
      </button>
    </div>
  );

  return (
    <div className="official-form">
      {/* <p className="official-form-legend">
        <span className="legend confirmed">Confirmed</span>
        {preview.highlights.length > 0 && <span className="legend active">Current question — stays highlighted until confirmed</span>}
        {candidates && <span className="legend candidate">Heard — waiting for your yes</span>}
      </p> */}
      {controls}
      <svg className="form-stamp-filter" aria-hidden="true">
        <defs>
          <filter id={stampFilterId} x="-10%" y="-10%" width="120%" height="120%" colorInterpolationFilters="sRGB">
            <feTurbulence type="fractalNoise" baseFrequency=".04" numOctaves="2" seed="4" result="warp" />
            <feDisplacementMap in="SourceGraphic" in2="warp" scale="3.5" xChannelSelector="R" yChannelSelector="G" result="rough" />
            <feTurbulence type="fractalNoise" baseFrequency=".7" numOctaves="2" seed="11" result="grain" />
            <feColorMatrix in="grain" type="matrix" values="0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 -1.4 1.6" result="holes" />
            <feComposite in="rough" in2="holes" operator="in" />
          </filter>
        </defs>
      </svg>
      {pageView}
      {expanded && (
        <div className="official-form-dialog" role="dialog" aria-modal="true" aria-label={`${preview.title} preview`}>
          <div className="official-form-dialog-body">
            {controls}
            {pageView}
          </div>
        </div>
      )}
      {/* <details className="official-form-left">
        <summary>Left for you to complete</summary>
        <ul>{preview.left_for_applicant.map((item) => <li key={item}>{item}</li>)}</ul>
      </details> */}
    </div>
  );
}
