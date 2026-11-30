import type {
  AgentArchitecture,
  AgentConfig,
  ApiErrorBody,
  HealthResponse,
  MessageRequest,
  MutationMetadata,
  FormPreview,
  SessionResponse,
} from "./types";

export class ApiError extends Error {
  readonly status: number;
  readonly code?: string;

  constructor(message: string, status: number, code?: string) {
    super(message);
    if (code) this.code = code;
    this.name = "ApiError";
    this.status = status;
  }
}

function errorCode(body: ApiErrorBody): string | undefined {
  const raw = body as Record<string, unknown>;
  const detail = raw.detail;
  if (typeof raw.code === "string") return raw.code;
  if (detail && typeof detail === "object") {
    const code = (detail as Record<string, unknown>).code;
    if (typeof code === "string") return code;
  }
  if (typeof detail === "string" && detail.includes("TURN_IN_PROGRESS")) {
    return "TURN_IN_PROGRESS";
  }
  return undefined;
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    ...init,
    headers: {
      Accept: "application/json",
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...init?.headers,
    },
  });

  if (!response.ok) {
    let body: ApiErrorBody = {};
    try {
      body = (await response.json()) as ApiErrorBody;
    } catch {
      // The status text remains the safest fallback for non-JSON errors.
    }
    throw new ApiError(
      body.detail ?? body.message ?? body.error ?? response.statusText ?? "Request failed",
      response.status,
      errorCode(body),
    );
  }

  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export const api = {
  health: () => request<HealthResponse>("/api/health"),
  agentArchitecture: () =>
    request<AgentArchitecture>("/api/agent/architecture"),
  createSession: () =>
    request<SessionResponse>("/api/sessions", {
      method: "POST",
      body: JSON.stringify({}),
    }),
  getSession: (id: string) => request<SessionResponse>(`/api/sessions/${id}`),
  formPreview: (id: string) =>
    request<FormPreview>(`/api/sessions/${id}/form-preview`),
  getAgentConfig: (id: string) =>
    request<AgentConfig>(`/api/sessions/${id}/agent-config`),
  updateSupervisorPrompt: (
    id: string,
    supervisorPrompt: string,
    metadata: MutationMetadata,
  ) =>
    request<AgentConfig>(`/api/sessions/${id}/supervisor-prompt`, {
      method: "POST",
      body: JSON.stringify({
        ...metadata,
        supervisor_prompt: supervisorPrompt,
      }),
    }),
  sendMessage: (id: string, payload: MessageRequest) =>
    request<SessionResponse>(`/api/sessions/${id}/messages`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  startConsent: (id: string, payload: MutationMetadata) =>
    request<SessionResponse>(`/api/sessions/${id}/consent-start`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  review: (id: string, payload: MutationMetadata) =>
    request<SessionResponse>(`/api/sessions/${id}/review`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  approveExport: (id: string, payload: MutationMetadata) =>
    request<SessionResponse>(`/api/sessions/${id}/approve-export`, {
      method: "POST",
      body: JSON.stringify({ ...payload, approved: true }),
    }),
  endSession: (id: string) =>
    request<unknown>(`/api/sessions/${id}/end`, {
      method: "POST",
      body: JSON.stringify({ reason: "user_ended" }),
    }),
  deleteSession: (id: string) =>
    request<void>(`/api/sessions/${id}`, { method: "DELETE" }),
};

export function sessionId(data: SessionResponse): string | undefined {
  return data.session_id ?? data.id;
}

export function mutationMetadata(revision: number): MutationMetadata {
  const turn = crypto.randomUUID();
  return {
    turn_id: turn,
    idempotency_key: crypto.randomUUID(),
    expected_revision: revision,
  };
}
