import React from "react";
import ReactMarkdown from "react-markdown";

interface Props {
  question: string;
}

/**
 * ClarificationPrompt — visually distinct from answer messages.
 *
 * Design intent: amber left-border + soft yellow background + question-mark
 * icon so the user instantly recognises they are being asked something, not
 * receiving information.  The icon and border colour are the primary cues.
 */
export default function ClarificationPrompt({ question }: Props) {
  const container: React.CSSProperties = {
    display: "flex",
    alignItems: "flex-start",
    gap: "10px",
    background: "#fffbeb",
    border: "1px solid #fbbf24",
    borderLeft: "4px solid #f59e0b",
    borderRadius: "8px",
    padding: "12px 14px",
    maxWidth: "540px",
  };

  const icon: React.CSSProperties = {
    width: "28px",
    height: "28px",
    borderRadius: "50%",
    background: "#f59e0b",
    color: "#fff",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    fontWeight: 900,
    fontSize: "16px",
    flexShrink: 0,
    lineHeight: 1,
  };

  const body: React.CSSProperties = {
    flex: 1,
  };

  const label: React.CSSProperties = {
    fontSize: "10px",
    fontWeight: 700,
    textTransform: "uppercase",
    letterSpacing: "0.07em",
    color: "#92400e",
    marginBottom: "4px",
  };

  const text: React.CSSProperties = {
    fontSize: "14px",
    color: "#78350f",
    lineHeight: 1.5,
    margin: 0,
  };

  return (
    <div style={container}>
      <div style={icon}>?</div>
      <div style={body}>
        <div style={label}>Clarification needed</div>
        <div style={text} className="md-prose"><ReactMarkdown>{question}</ReactMarkdown></div>
      </div>
    </div>
  );
}
