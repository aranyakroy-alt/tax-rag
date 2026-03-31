// api.ts — Axios wrapper for the FastAPI backend
import axios from "axios";
import { PipelineResult, Turn } from "./types";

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
