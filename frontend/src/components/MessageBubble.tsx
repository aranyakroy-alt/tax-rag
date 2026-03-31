import React from "react";
import ReactMarkdown from "react-markdown";
import { ChatMessage, AnswerResult } from "../types";
import ClarificationPrompt from "./ClarificationPrompt";
import RegimeIndicator from "./RegimeIndicator";
import SectionCard from "./SectionCard";
import CitationPanel from "./CitationPanel";

interface Props {
  message: ChatMessage;
}

export default function MessageBubble({ message }: Props) {
  const isUser = message.role === "user";

  const wrapper: React.CSSProperties = {
    display: "flex",
    justifyContent: isUser ? "flex-end" : "flex-start",
    marginBottom: "16px",
  };

  // ---------- User bubble ----------
  if (isUser) {
    const bubble: React.CSSProperties = {
      background: "#1d4ed8",
      color: "#fff",
      borderRadius: "18px 18px 4px 18px",
      padding: "10px 16px",
      maxWidth: "480px",
      fontSize: "14px",
      lineHeight: 1.5,
      wordBreak: "break-word",
    };
    return (
      <div style={wrapper}>
        <div style={bubble}>{message.text}</div>
      </div>
    );
  }

  // ---------- Assistant bubble ----------
  const result = message.result;

  // Loading / no result yet
  if (!result) {
    const loading: React.CSSProperties = {
      background: "#f3f4f6",
      borderRadius: "18px 18px 18px 4px",
      padding: "10px 16px",
      fontSize: "14px",
      color: "#6b7280",
    };
    return (
      <div style={wrapper}>
        <div style={loading}>Thinking…</div>
      </div>
    );
  }

  // Clarification
  if (result.type === "clarification") {
    return (
      <div style={wrapper}>
        <ClarificationPrompt question={result.question} />
      </div>
    );
  }

  // Answer
  const answer = result as AnswerResult;
  const bubble: React.CSSProperties = {
    background: "#fff",
    border: "1px solid #e5e7eb",
    borderRadius: "18px 18px 18px 4px",
    padding: "14px 16px",
    maxWidth: "620px",
    boxShadow: "0 1px 3px rgba(0,0,0,0.06)",
  };

  const reasoning: React.CSSProperties = {
    fontSize: "13px",
    color: "#374151",
    lineHeight: 1.6,
    marginBottom:
      answer.applicable_sections && answer.applicable_sections.length > 0
        ? "12px"
        : "0",
  };

  const sectionHeader: React.CSSProperties = {
    fontSize: "11px",
    fontWeight: 700,
    textTransform: "uppercase",
    letterSpacing: "0.06em",
    color: "#6b7280",
    marginBottom: "8px",
  };

  const sectionArea: React.CSSProperties = {
    display: "flex",
    flexWrap: "wrap",
    gap: "4px",
    marginBottom: "4px",
  };

  const confidenceBadge: React.CSSProperties = {
    display: "inline-block",
    fontSize: "10px",
    fontWeight: 600,
    padding: "1px 7px",
    borderRadius: "10px",
    marginLeft: "6px",
    background: answer.confidence === "high" ? "#dcfce7" : "#fef9c3",
    color: answer.confidence === "high" ? "#166534" : "#713f12",
  };

  return (
    <div style={wrapper}>
      <div style={bubble}>
        {/* Regime badge + confidence */}
        <div style={{ marginBottom: "10px" }}>
          <RegimeIndicator regime={answer.regime} />
          <span style={confidenceBadge}>{answer.confidence}</span>
        </div>

        {/* Applicable sections — first-class, always visible */}
        {answer.applicable_sections && answer.applicable_sections.length > 0 && (
          <div style={{ marginBottom: "12px" }}>
            <div style={sectionHeader}>
              Applicable Sections ({answer.applicable_sections.length})
            </div>
            <div style={sectionArea}>
              {answer.applicable_sections.map((s, i) => (
                <SectionCard key={i} section={s} />
              ))}
            </div>
          </div>
        )}

        {/* Reasoning text — rendered as Markdown */}
        <div style={reasoning} className="md-prose">
          <ReactMarkdown>{answer.reasoning}</ReactMarkdown>
        </div>

        {/* Citations — expandable but always listed */}
        <CitationPanel citations={answer.citations} />
      </div>
    </div>
  );
}
