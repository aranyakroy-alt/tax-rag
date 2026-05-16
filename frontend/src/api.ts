// api.ts — Axios wrapper for the FastAPI backend
import axios from "axios";
import { PipelineResult, PipelineStep, Turn } from "./types";

const BASE = "http://localhost:8000";

export async function createSession(): Promise<string> {
  const res = await axios.post<{ session_id: string }>(`${BASE}/session`);
  return res.data.session_id;
}

export async function sendMessage(
  sessionId: string,
  text: string
): Promise<PipelineResult> {
  const res = await axios.post<PipelineResult>(
    `${BASE}/session/${sessionId}/message`,
    { text }
  );
  return res.data;
}

export async function getHistory(sessionId: string): Promise<Turn[]> {
  const res = await axios.get<Turn[]>(`${BASE}/session/${sessionId}/history`);
  return res.data;
}

// ── Streaming ────────────────────────────────────────────────────────────────

export async function streamMessage(
  sessionId: string,
  text: string,
  onStep: (step: PipelineStep) => void,
  onResult: (result: PipelineResult) => void,
  onError: (msg: string) => void
): Promise<string> {
  // If session is stale (server restarted), auto-create a new one and retry once
  let sid = sessionId;
  let res = await fetch(`${BASE}/session/${sid}/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });

  if (res.status === 404) {
    // Session not found — server was restarted; get a fresh session
    try {
      sid = await createSession();
      localStorage.setItem("tax_rag_session_id", sid);
      res = await fetch(`${BASE}/session/${sid}/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
    } catch {
      onError("Session expired and could not reconnect. Please refresh.");
      return sid;
    }
  }

  if (!res.ok || !res.body) {
    onError("Stream request failed — is the API server running on port 8000?");
    return sid;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    // SSE lines are delimited by \n\n
    const lines = buffer.split("\n\n");
    buffer = lines.pop() ?? "";   // keep incomplete tail

    for (const block of lines) {
      const line = block.trim();
      if (!line.startsWith("data:")) continue;
      const raw = line.slice(5).trim();
      if (raw === "[DONE]") return sid;

      try {
        const event = JSON.parse(raw);
        if (event.type === "step") {
          onStep({ step: event.step, label: event.label, status: "done", detail: event.detail });
        } else if (event.type === "running") {
          onStep({ step: event.step, label: event.label, status: "running" });
        } else if (event.type === "result") {
          onResult(event.result as PipelineResult);
        } else if (event.type === "error") {
          onError(event.message ?? "Pipeline error");
        }
      } catch {
        // malformed line — skip
      }
    }
  }
  return sid;
}
