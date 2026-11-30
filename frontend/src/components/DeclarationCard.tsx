import { useEffect, useState } from "react";
import { t, useResponseStyle } from "../i18n";
import { useSessionState } from "../session";

interface Declaration {
  text: string;
  page?: number | string;
  url?: string;
}

let cached: Declaration | undefined;

function parseDeclaration(body: unknown): Declaration | undefined {
  if (!body || typeof body !== "object") return undefined;
  const raw = body as Record<string, unknown>;
  const sources = Array.isArray(raw.sources) ? raw.sources as Array<Record<string, unknown>> : [];
  const sourceUrl = typeof sources[0]?.url === "string" ? sources[0].url : undefined;
  const value = raw.declaration_text;
  let text: string | undefined;
  let page: number | string | undefined;
  let url: string | undefined;
  if (typeof value === "string") {
    text = value;
  } else if (value && typeof value === "object") {
    const item = value as Record<string, unknown>;
    if (typeof item.text === "string") text = item.text;
    const itemPage = item.source_page ?? item.page;
    if (typeof itemPage === "number" || typeof itemPage === "string") page = itemPage;
    const itemUrl = item.source_url ?? item.url;
    if (typeof itemUrl === "string") url = itemUrl;
  }
  if (!text) return undefined;
  const pageField = raw.declaration_page ?? raw.declaration_source_page;
  if (page === undefined && (typeof pageField === "number" || typeof pageField === "string")) {
    page = pageField;
  }
  const result: Declaration = { text };
  if (page !== undefined) result.page = page;
  const link = url ?? sourceUrl;
  if (link) result.url = link;
  return result;
}

export function DeclarationCard() {
  const { session } = useSessionState();
  const style = useResponseStyle();
  const [declaration, setDeclaration] = useState<Declaration | undefined>(cached);
  const [failed, setFailed] = useState(false);
  const active = Boolean(session?.active_field?.startsWith("declaration."));

  useEffect(() => {
    if (!active || cached) return;
    let live = true;
    fetch("/api/forms/eci_form6_v1", { headers: { Accept: "application/json" } })
      .then((response) => (response.ok ? response.json() : Promise.reject(new Error("failed"))))
      .then((body: unknown) => {
        const parsed = parseDeclaration(body);
        if (!live) return;
        if (parsed) {
          cached = parsed;
          setDeclaration(parsed);
        } else setFailed(true);
      })
      .catch(() => {
        if (live) setFailed(true);
      });
    return () => {
      live = false;
    };
  }, [active]);

  if (!active) return null;
  const href = declaration?.url
    ? declaration.page !== undefined ? `${declaration.url}#page=${declaration.page}` : declaration.url
    : undefined;

  return (
    <section className="declaration-card" aria-labelledby="declaration-heading">
      <h3 id="declaration-heading">{t("declaration.title", style)}</h3>
      <p className="declaration-warning" role="note">{t("declaration.warning", style)}</p>
      {declaration ? (
        <>
          <div className="declaration-text" lang="en" tabIndex={0}>{declaration.text}</div>
          {declaration.page !== undefined && (
            <p className="declaration-source">
              {href ? (
                <a href={href} target="_blank" rel="noreferrer">
                  {t("declaration.source", style, { page: String(declaration.page) })} <span aria-hidden="true">↗</span>
                </a>
              ) : (
                t("declaration.source", style, { page: String(declaration.page) })
              )}
            </p>
          )}
        </>
      ) : (
        <p>{failed ? t("declaration.unavailable", style) : "…"}</p>
      )}
    </section>
  );
}
