import type { ServerEvent } from "./events";

export type SessionStage =
  | "explore"
  | "collecting"
  | "consent"
  | "review"
  | "paused"
  | "approved"
  | "expired";

export type FieldStatus =
  | "unfilled"
  | "candidate"
  | "requires_confirmation"
  | "confirmed"
  | "invalid"
  | "not_applicable"
  | "manually_required";

export interface FormField {
  key: string;
  label: string;
  value: string | null;
  status?: "complete" | "missing" | "needs_review" | FieldStatus;
  section?: string;
  group?: string;
  required_if?: string | null;
  item?: string;
  required?: boolean;
}

export interface SourceReference {
  title: string;
  publisher?: string;
  url?: string;
  description?: string;
  updated_at?: string;
}

export interface ConversationMessage {
  id?: string;
  role: "user" | "assistant" | "system";
  content: string;
  created_at?: string;
  /** Spoken pieces of one voice reply share a group and one bubble. */
  replyGroup?: number;
}

export interface SessionResponse {
  id?: string;
  session_id?: string;
  revision?: number;
  stage?: SessionStage;
  mode?: string;
  status?: SessionStage | string;
  messages?: ConversationMessage[];
  transcript?: ConversationMessage[];
  fields?: FormField[] | Record<string, unknown>;
  form?: {
    fields?: FormField[] | Record<string, unknown>;
    completion_percent?: number;
  };
  completion_percent?: number;
  progress?: { complete: number; required: number };
  assistant_message?: string;
  message?: string;
  source?: SourceReference;
  sources?: SourceReference[];
  export_approved?: boolean;
  consent_started?: boolean;
  active_field?: string | null;
  changes?: Array<{
    field_id: string;
    value: unknown;
    status?: string;
  }>;
  candidates?: Record<
    string,
    {
      value: unknown;
      status: string;
      spellback?: string | null;
      ambiguity?: unknown;
      source_turn_id?: string;
    }
  >;
  response_language?: string;
  response_style?: string;
  language_locked?: boolean;
  awaiting?: string | null;
  issues?: Array<{
    level: string;
    field_id: string;
    message: string;
    code?: string;
    source?: string | { url?: string; page?: number | string; checked?: string };
  }>;
  completed_at?: string | null;
  ended_reason?: string | null;
  ui_events?: ServerEvent[];
}

export interface MutationMetadata {
  turn_id: string;
  idempotency_key: string;
  expected_revision: number;
}

export interface MessageRequest extends MutationMetadata {
  message: string;
}

export interface ApiErrorBody {
  detail?: string;
  message?: string;
  error?: string;
}

export interface HealthResponse {
  status?: string;
  provider?: string;
  provider_status?: string;
  voice_available?: boolean;
  welcome_text?: string;
  detail?: string;
  voice_pipeline?: string;
  context_fillers?: boolean;
}

export interface AgentNode {
  id: string;
  label: string;
  kind: string;
  description: string;
}

export interface AgentEdge {
  from: string;
  to: string;
  label: string;
}

export interface AgentArchitecture {
  framework: string;
  pattern: string;
  supervisor: {
    name: string;
    provider: string;
    default_prompt: string;
    fixed_safety_suffix: string;
    editable_scope: string;
  };
  nodes: AgentNode[];
  edges: AgentEdge[];
  tools: string[];
  knowledge_document: {
    name: string;
    path: string;
    chunking: string;
    chunk_count: number;
    chunks: Array<{ chunk_id: string; content: string }>;
  };
}

export interface AgentConfig {
  session_id: string;
  supervisor_prompt: string;
  default_prompt: string;
  is_custom: boolean;
  updated_at?: string | null;
  fixed_boundaries: string;
}

/**
 * One item on a form page, in PDF points from the top left. Marks (answers)
 * carry a field and status; template items (the blank form) do not.
 */
export type FormItem = {
  page: number;
  field_id?: string;
  status?: "confirmed" | "candidate";
} & (
  | { kind: "text"; x: number; y: number; size: number; text: string; anchor: "start" | "middle" | "end"; font?: string; color?: string }
  | { kind: "tick"; points: [number, number][] }
  | { kind: "line"; x0: number; x1: number; y: number; color?: string; line_width?: number }
  | { kind: "blank"; x: number; y: number; width: number; height: number }
  | { kind: "rect"; x: number; y: number; width: number; height: number; stroke?: string; fill?: string; line_width?: number }
);

export interface FormPreview {
  session_id: string;
  revision: number;
  title: string;
  page_size: { width: number; height: number };
  /** One entry per page: a background image, or null when drawn from items. */
  pages: (string | null)[];
  background: FormItem[];
  marks: FormItem[];
  highlights: Array<{
    field_id: string;
    page: number;
    x: number;
    y: number;
    width: number;
    height: number;
  }>;
  left_for_applicant: string[];
}
