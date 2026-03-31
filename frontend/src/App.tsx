import React, { useState, useEffect, useCallback } from "react";
import "./App.css";
import { createSession, sendMessage } from "./api";
import { ChatMessage } from "./types";
import ChatWindow from "./components/ChatWindow";

const SESSION_KEY = "tax_rag_session_id";

function App() {
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Restore or create session on mount
  useEffect(() => {
    const stored = localStorage.getItem(SESSION_KEY);
    if (stored) {
      setSessionId(stored);
    } else {
      createSession().then((sid) => {
        localStorage.setItem(SESSION_KEY, sid);
        setSessionId(sid);
      });
    }
  }, []);

  const handleNewSession = useCallback(() => {
    localStorage.removeItem(SESSION_KEY);
    setMessages([]);
    setError(null);
    createSession().then((sid) => {
      localStorage.setItem(SESSION_KEY, sid);
      setSessionId(sid);
    });
  }, []);

  const handleSend = useCallback(async () => {
    const text = input.trim();
    if (!text || !sessionId || loading) return;

    const userMsg: ChatMessage = {
      id: Date.now(),
      role: "user",
      text,
    };
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setLoading(true);
    setError(null);

    try {
      const result = await sendMessage(sessionId, text);
      const assistantMsg: ChatMessage = {
        id: Date.now() + 1,
        role: "assistant",
        text:
          result.type === "clarification"
            ? result.question
            : result.reasoning,
        result,
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch (e: any) {
      setError(
        e?.response?.data?.detail ||
          "Network error — is the API server running on port 8000?"
      );
    } finally {
      setLoading(false);
    }
  }, [input, sessionId, loading]);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div className="app-shell">
      {/* Header */}
      <header className="app-header">
        <div className="app-header-left">
          <span className="app-logo">⚖️</span>
          <div>
            <div className="app-title">Indian Income Tax Assistant</div>
            <div className="app-subtitle">Grounded answers from the Income Tax Act · citations always visible</div>
          </div>
        </div>
        <button className="new-session-btn" onClick={handleNewSession} title="Start a new conversation">
          New Session
        </button>
      </header>

      {/* Chat thread */}
      <ChatWindow messages={messages} loading={loading} />

      {/* Error bar */}
      {error && (
        <div className="error-bar">⚠ {error}</div>
      )}

      {/* Input area */}
      <div className="input-area">
        <textarea
          className="input-box"
          rows={3}
          placeholder="Describe your tax situation… (Shift+Enter for new line, Enter to send)"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={loading || !sessionId}
        />
        <button
          className="send-btn"
          onClick={handleSend}
          disabled={loading || !input.trim() || !sessionId}
        >
          {loading ? "…" : "Send"}
        </button>
      </div>

      <div className="session-footer">
        Session: {sessionId ? sessionId.slice(0, 8) + "…" : "initialising…"}
      </div>
    </div>
  );
}

export default App;
