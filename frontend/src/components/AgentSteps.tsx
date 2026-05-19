// AgentSteps.tsx — live pipeline trace panel shown while a response is streaming
import React, { useState } from "react";
import { PipelineStep } from "../types";

interface Props {
  steps: PipelineStep[];
}

const ICON: Record<PipelineStep["status"], string> = {
  pending:  "○",
  running:  "⏳",
  done:     "✅",
};

// Colour-code known prefixes in detail lines
function colourLine(line: string): React.ReactNode {
  if (line.startsWith("[DEC]"))   return <span><span className="trace-tag trace-tag--dec">[DEC]</span>{line.slice(5)}</span>;
  if (line.startsWith("[HYP]"))   return <span><span className="trace-tag trace-tag--hyp">[HYP]</span>{line.slice(5)}</span>;
  if (line.startsWith("Q") && /^Q\d{2}/.test(line)) return <span className="trace-query-hdr">{line}</span>;
  if (line.startsWith("     MiniLM:")) return <span><span className="trace-encoder trace-encoder--minilm">MiniLM</span>{line.slice(12)}</span>;
  if (line.startsWith("     BGE:"))   return <span><span className="trace-encoder trace-encoder--bge">BGE   </span>{line.slice(9)}</span>;
  if (line.startsWith("     BM25:"))  return <span><span className="trace-encoder trace-encoder--bm25">BM25  </span>{line.slice(10)}</span>;
  if (line.startsWith("     query:")) return <span className="trace-dim">     {line.slice(5)}</span>;
  if (line.startsWith("───"))         return <span className="trace-sep">{line}</span>;
  if (line.startsWith("Hypothesis (")) return <span className="trace-hyp-text">{line}</span>;
  if (line.startsWith("Expected sections:")) return <span className="trace-expected">{line}</span>;
  if (line.startsWith("Rerank query:")) return <span className="trace-rerank-q">{line}</span>;
  if (line.startsWith("Coverage:")) return <span className="trace-coverage">{line}</span>;
  if (/^\[[ \d]\d\]/.test(line)) {
    // Ranked chunk row — colour score
    const isAnchor = line.includes("anchor");
    return <span className={isAnchor ? "trace-rank-anchor" : "trace-rank-row"}>{line}</span>;
  }
  if (/^[✓~✗] §/.test(line)) {
    const cls = line.startsWith("✓") ? "trace-verified" : line.startsWith("~") ? "trace-weak" : "trace-unvalidated";
    return <span className={cls}>{line}</span>;
  }
  return <span>{line}</span>;
}

const StepDetail: React.FC<{ detail: string }> = ({ detail }) => {
  const [open, setOpen] = useState(false);
  const lines = detail.split("\n");
  const preview = lines[0];
  const hasMore = lines.length > 1;

  return (
    <div className="agent-step-detail">
      <span className="trace-preview">{preview}</span>
      {hasMore && (
        <button className="trace-expand-btn" onClick={() => setOpen((o) => !o)}>
          {open ? " ▲ collapse" : ` ▼ +${lines.length - 1} lines`}
        </button>
      )}
      {open && (
        <pre className="trace-detail-pre">
          {lines.slice(1).map((line, i) => (
            <div key={i} className="trace-detail-line">{colourLine(line)}</div>
          ))}
        </pre>
      )}
    </div>
  );
};

const AgentSteps: React.FC<Props> = ({ steps }) => {
  if (steps.length === 0) return null;

  return (
    <div className="agent-steps">
      <div className="agent-steps-title">Agent trace</div>
      {steps.map((s) => (
        <div key={s.step} className={`agent-step agent-step--${s.status}`}>
          <span>
            <span className="agent-step-icon">{ICON[s.status]}</span>
            <span className="agent-step-label">{s.label}</span>
          </span>
          {s.detail && s.status === "done" && (
            <StepDetail detail={s.detail} />
          )}
        </div>
      ))}
    </div>
  );
};

export default AgentSteps;
