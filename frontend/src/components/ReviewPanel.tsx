import { useEffect, useMemo, useState } from "react";
import { useServerEvent, type ValidationIssue } from "../events";
import { t, useResponseStyle, type StringKey } from "../i18n";
import type { FormField, SessionResponse, SessionStage } from "../types";
import { FOCUS_FIELD_EVENT, visibleFieldKeys } from "./FormProgress";
import { Icon } from "./Icon";

export interface ReviewPanelProps {
  session?: SessionResponse | undefined;
  fields?: FormField[] | undefined;
  stage: SessionStage;
  id?: string | undefined;
  busy: boolean;
  consent: boolean;
  exportReady: boolean;
  onConsentChange: (checked: boolean) => void;
  onAction: (action: "consent" | "review" | "approve") => void;
}

const LEVELS: Array<{ level: string; label: StringKey; icon: string }> = [
  { level: "blocking", label: "review.blocking", icon: "⛔" },
  { level: "warning", label: "review.warning", icon: "⚠" },
  { level: "manual", label: "review.manual", icon: "✍" },
  { level: "info", label: "review.info", icon: "ℹ" },
];

function IssueList({ issues, linkable }: { issues: ValidationIssue[]; linkable: Set<string> }) {
  const style = useResponseStyle();
  if (!issues.length) return null;
  return (
    <div className="review-issues" aria-label={t("review.issues", style)}>
      {LEVELS.map(({ level, label, icon }) => {
        const items = issues.filter((issue) => issue.level === level);
        if (!items.length) return null;
        return (
          <section className={`issue-group issue-${level}`} key={level}>
            <h4><span aria-hidden="true">{icon}</span> {t(label, style)}</h4>
            <ul>
              {items.map((issue, index) => (
                <li key={`${issue.field_id}-${index}`}>
                  <span>{issue.message}</span>
                  {linkable.has(issue.field_id) && (
                    <button
                      type="button"
                      className="issue-link"
                      onClick={() => window.dispatchEvent(new CustomEvent(FOCUS_FIELD_EVENT, { detail: issue.field_id }))}
                    >
                      {t("review.goToField", style)}
                    </button>
                  )}
                </li>
              ))}
            </ul>
          </section>
        );
      })}
    </div>
  );
}

export function ReviewPanel({ session, fields, stage, id, busy, consent, exportReady, onConsentChange, onAction }: ReviewPanelProps) {
  const style = useResponseStyle();
  const [live, setLive] = useState<ValidationIssue[]>();
  useServerEvent("validation_issue", (event) => setLive(event.issues));
  // Live issues belong to the turn that produced them: the next turn result
  // (which precedes its own validation_issue) or a new session drops them.
  useServerEvent("turn_result", () => setLive(undefined));
  const sessionKey = session ? session.session_id ?? session.id : undefined;
  useEffect(() => setLive(undefined), [sessionKey]);
  // A new request starts a new turn; its own events arrive after this.
  useEffect(() => {
    if (busy) setLive(undefined);
  }, [busy]);
  const issues = live ?? session?.issues ?? [];
  const linkable = useMemo(() => visibleFieldKeys(fields ?? []), [fields]);

  return (
    <div className="draft-actions">
      {!session?.consent_started && stage === "explore" && (
        <label className="consent-check">
          <input type="checkbox" checked={consent} onChange={(event) => onConsentChange(event.target.checked)} />
          <span>I understand this is a private draft, not a submission.</span>
        </label>
      )}
      {stage === "explore" && <button className="primary-action" type="button" disabled={!consent || busy || !id} onClick={() => onAction("consent")}>Start my private draft <span>→</span></button>}
      {(stage === "collecting" || stage === "consent") && <button className="primary-action" data-generate-draft type="button" disabled={busy || !id} onClick={() => onAction("review")}>Review captured details <span>→</span></button>}
      {stage === "paused" && <p className="paused-hint" role="status">Paused — your answers are saved. Say or type something to continue.</p>}
      <IssueList issues={issues} linkable={linkable} />
      {stage === "review" && <button className="primary-action" data-generate-draft type="button" disabled={busy || !id} onClick={() => onAction("approve")}>{t("review.generateDraft", style)} <Icon name="check" size={16} /></button>}
      {exportReady && id && (
        <div className="export-buttons">
          <a href={`/api/sessions/${id}/draft.pdf`}><Icon name="download" size={16} /> Download PDF</a>
        </div>
      )}
      <p><Icon name="shield" size={14} /> You can review every detail before export.</p>
    </div>
  );
}
