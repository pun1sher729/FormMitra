import { useEffect, useMemo, useRef, useState } from "react";
import type { LiveCandidateEvent } from "../events";
import { t, useResponseStyle } from "../i18n";
import type { FormField } from "../types";
import { FieldRow } from "./FieldRow";

export interface FormProgressProps {
  fields: FormField[];
  liveCandidates: Record<string, LiveCandidateEvent>;
  recentlyUpdated: string[];
  /** Key of the field the agent is currently asking about. */
  activeField?: string | null | undefined;
}

export const FOCUS_FIELD_EVENT = "formmitra:focus-field";

const OPT_OUT_VALUES = ["no", "prefer_not"];
const OPT_IN_SUFFIXES = [".declared", ".present"];

function isFilled(field: FormField): boolean {
  if (field.status === undefined) {
    return field.value != null && field.value.trim() !== "";
  }
  return field.status === "confirmed" || field.status === "complete";
}

/** Evaluates the tiny `required_if` grammar against the current fields. */
function requiredIfSatisfied(
  expression: string | null | undefined,
  byKey: Map<string, FormField>,
): boolean {
  if (!expression) return true;
  const [left = "", right] = expression.split("==").map((part) => part.trim());
  const target = byKey.get(left);
  if (!target) return true;
  if (right === undefined) return isFilled(target);
  return isFilled(target) && String(target.value ?? "").toLowerCase() === right.toLowerCase();
}

function groupOf(field: FormField): string {
  return field.group || field.section || "Form";
}

interface GroupView {
  name: string;
  visible: FormField[];
  done: number;
  skipped: boolean;
}

function buildGroups(fields: FormField[]): GroupView[] {
  const byKey = new Map(fields.map((field) => [field.key, field]));
  const order: string[] = [];
  const members = new Map<string, FormField[]>();
  for (const field of fields) {
    const name = groupOf(field);
    if (!members.has(name)) {
      members.set(name, []);
      order.push(name);
    }
    members.get(name)?.push(field);
  }
  return order.map((name) => {
    const all = members.get(name) ?? [];
    const gate = all.find((field) => OPT_IN_SUFFIXES.some((suffix) => field.key.endsWith(suffix)));
    const skipped = Boolean(
      gate && OPT_OUT_VALUES.includes(String(gate.value ?? "").toLowerCase()),
    );
    const visible = skipped
      ? []
      : all.filter(
          (field) =>
            field.status !== "not_applicable" &&
            requiredIfSatisfied(field.required_if, byKey),
        );
    const counted = visible.filter((field) => field.status !== "manually_required");
    return {
      name,
      visible,
      done: counted.filter(isFilled).length,
      skipped,
    };
  }).filter((group) => group.visible.length > 0 || group.skipped);
}

/** Keys of fields currently shown in the accordion. */
export function visibleFieldKeys(fields: FormField[]): Set<string> {
  return new Set(buildGroups(fields).flatMap((group) => group.visible.map((field) => field.key)));
}

export function FormProgress({ fields, liveCandidates, recentlyUpdated, activeField }: FormProgressProps) {
  const style = useResponseStyle();
  const groups = useMemo(() => buildGroups(fields), [fields]);
  const activeGroup = useMemo(() => {
    const active = fields.find((field) => field.key === activeField);
    return active ? groupOf(active) : undefined;
  }, [fields, activeField]);
  const [toggled, setToggled] = useState<Record<string, boolean>>({});
  const rootRef = useRef<HTMLDivElement>(null);

  // A new active group resets manual toggles so it opens by default.
  useEffect(() => {
    if (!activeGroup) return;
    setToggled((current) => {
      const next = { ...current };
      delete next[activeGroup];
      return next;
    });
    const timer = window.setTimeout(() => {
      rootRef.current
        ?.querySelector<HTMLElement>(`[data-group="${CSS.escape(activeGroup)}"]`)
        ?.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }, 0);
    return () => window.clearTimeout(timer);
  }, [activeGroup]);

  useEffect(() => {
    const onFocusField = (event: Event) => {
      const key = (event as CustomEvent<string>).detail;
      const field = fields.find((item) => item.key === key);
      if (!field) return;
      setToggled((current) => ({ ...current, [groupOf(field)]: true }));
      window.setTimeout(() => {
        const row = rootRef.current?.querySelector<HTMLElement>(`[data-field-key="${CSS.escape(key)}"]`);
        row?.scrollIntoView({ block: "center", behavior: "smooth" });
        row?.classList.add("field-flash");
        window.setTimeout(() => row?.classList.remove("field-flash"), 1600);
      }, 50);
    };
    window.addEventListener(FOCUS_FIELD_EVENT, onFocusField);
    return () => window.removeEventListener(FOCUS_FIELD_EVENT, onFocusField);
  }, [fields]);

  return (
    <div className="field-list" ref={rootRef}>
      {groups.map((group) => {
        const open = toggled[group.name] ?? group.name === activeGroup;
        const panelId = `group-panel-${group.name.replace(/\W+/g, "-")}`;
        return (
          <section className="form-group" data-group={group.name} key={group.name}>
            <h3>
              <button
                type="button"
                className="group-toggle"
                aria-expanded={open}
                aria-controls={panelId}
                onClick={() => setToggled((current) => ({ ...current, [group.name]: !open }))}
              >
                <span>{group.name}</span>
                <span className="group-count">
                  {group.skipped ? t("form.skipped", style) : `${group.done}/${group.visible.length}`}
                </span>
                <span aria-hidden="true">{open ? "▾" : "▸"}</span>
              </button>
            </h3>
            <div id={panelId} hidden={!open}>
              {group.skipped && <p className="group-skipped">{t("form.skipped", style)}</p>}
              {group.visible.map((field) => (
                <div className="field-wrap" id={`field-${field.key}`} data-field-key={field.key} key={field.key}>
                  {(field.item || field.required === false) && (
                    <div className="field-badges">
                      {field.item && <span className="badge-item">{/^\d/.test(field.item) ? t("form.item", style, { item: field.item }) : field.item}</span>}
                      {field.required === false && <span className="badge-optional">{t("form.optional", style)}</span>}
                    </div>
                  )}
                  <FieldRow
                    field={field}
                    candidate={liveCandidates[field.key]}
                    wasUpdated={recentlyUpdated.includes(field.key)}
                    isActive={activeField === field.key}
                  />
                </div>
              ))}
            </div>
          </section>
        );
      })}
    </div>
  );
}
