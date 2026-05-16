// Shared TypeScript types for the Tax RAG frontend

// Citations come back as plain strings (section identifiers) from the
// synthesis layer, e.g. "115BAC", "80CCD(2)", "16(ia)"
export type Citation = string;

export interface CitationObject {
  chunk_id?: string;
  section_title?: string;
  doc_type?: string;
  doc_id?: string;
  text?: string;
  page_start?: number | null;
  page_end?: number | null;
}

export interface ApplicableSection {
  section: string;
  text: string;
}

export interface ClarificationResult {
  type: "clarification";
  question: string;
}

export interface AnswerResult {
  type: "answer";
  applicable_sections: ApplicableSection[];
  reasoning: string;
  citations: Citation[];
  regime: string;          // "new" | "old" | "unknown"
  confidence: "high" | "partial";
}

export type PipelineResult = ClarificationResult | AnswerResult;

export interface Turn {
  turn: number;
  input: string;
  output: PipelineResult;
}

// What the frontend tracks per message in the chat thread
export interface ChatMessage {
  id: number;
  role: "user" | "assistant";
  text: string;             // user input or clarification question
  result?: PipelineResult;  // full pipeline result (only for assistant messages)
}

// ── Streaming / traceability ────────────────────────────────────────────────

export type StepId =
  | "understanding"
  | "clarity_check"
  | "decomposing"
  | "retrieving"
  | "traversing"
  | "reranking"
  | "synthesising";

export type StepStatus = "pending" | "running" | "done";

export interface PipelineStep {
  step: StepId;
  label: string;
  status: StepStatus;
  detail?: string;
}
