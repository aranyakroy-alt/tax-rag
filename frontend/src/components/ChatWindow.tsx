import React, { useEffect, useRef } from "react";
import { ChatMessage } from "../types";
import MessageBubble from "./MessageBubble";

interface Props {
  messages: ChatMessage[];
  loading: boolean;
}

export default function ChatWindow({ messages, loading }: Props) {
  const bottomRef = useRef<HTMLDivElement>(null);

  // Auto-scroll to bottom on new messages AND when trace slot appears
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const windowStyle: React.CSSProperties = {
    flex: 1,
    overflowY: "auto",
    padding: "24px 16px 16px",
    display: "flex",
    flexDirection: "column",
  };

  const emptyStyle: React.CSSProperties = {
    flex: 1,
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    color: "#9ca3af",
    fontSize: "14px",
    textAlign: "center",
    lineHeight: 1.8,
  };

  const spinnerStyle: React.CSSProperties = {
    display: "flex",
    justifyContent: "flex-start",
    marginBottom: "16px",
  };

  const dot: React.CSSProperties = {
    width: "8px",
    height: "8px",
    borderRadius: "50%",
    background: "#9ca3af",
    animation: "pulse 1.2s ease-in-out infinite",
    margin: "0 3px",
  };

  if (messages.length === 0 && !loading) {
    return (
      <div style={windowStyle}>
        <div style={emptyStyle}>
          <span>
            Describe your tax situation and I'll identify the applicable
            provisions of the Income Tax Act.
            <br />
            <span style={{ fontSize: "12px", color: "#d1d5db" }}>
              e.g. "I am salaried at ₹15L. My employer contributes to NPS. Old regime."
            </span>
          </span>
        </div>
      </div>
    );
  }

  return (
    <div style={windowStyle}>
      {messages.map((msg) => (
        <MessageBubble key={msg.id} message={msg} />
      ))}

      {loading && (
        <div style={spinnerStyle}>
          <div style={{ display: "flex", alignItems: "center", padding: "10px 16px", background: "#f3f4f6", borderRadius: "18px 18px 18px 4px" }}>
            <div style={{ ...dot, animationDelay: "0s" }} />
            <div style={{ ...dot, animationDelay: "0.2s" }} />
            <div style={{ ...dot, animationDelay: "0.4s" }} />
          </div>
        </div>
      )}

      <div ref={bottomRef} />
    </div>
  );
}
