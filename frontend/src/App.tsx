import React, { useState, useEffect, useCallback, useRef } from "react";
import "./App.css";
import { createSession, streamMessage } from "./api";
import { ChatMessage, PipelineStep } from "./types";
import ChatWindow from "./components/ChatWindow";
import AgentSteps from "./components/AgentSteps";

const SESSION_KEY = "tax_rag_session_id";

function App() {
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [steps, setSteps] = useState<PipelineStep[]>([]);
  const stepsRef = useRef<PipelineStep[]>([]);   // always holds latest steps for closures
  const [lastTrace, setLastTrace] = useState<PipelineStep[]>([]);
  const [traceOpen, setTraceOpen] = useState(false);

  // Restore or create session on mount — validate stored session is still alive
  useEffect(() => {
    const stored = localStorage.getItem(SESSION_KEY);
    if (stored) {
      // Ping the history endpoint; a 404 means the server was restarted
      fetch(`http://localhost:8000/session/${stored}/history`)
        .then((res) => {
          if (res.ok) {
            setSessionId(stored);
          } else {
            throw new Error("stale");
          }
        })
        .catch(() => {
          localStorage.removeItem(SESSION_KEY);
          createSession().then((sid) => {
            localStorage.setItem(SESSION_KEY, sid);
            setSessionId(sid);
          });
        });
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
    setSteps([]);
    stepsRef.current = [];
    setLastTrace([]);
    setTraceOpen(false);

    // Local accumulator — shared by onStep and onResult via closure (no stale ref issues)
    const acc: PipelineStep[] = [];

    try {
      const returnedSid = await streamMessage(
        sessionId,
        text,
        // onStep — accumulate into local array AND update display
        (step) => {
          const idx = acc.findIndex((s) => s.step === step.step);
          if (idx >= 0) acc[idx] = step;
          else acc.push(step);
          setSteps([...acc]);
        },
        // onResult — save accumulated trace, then clear live display
        (result) => {
          setLastTrace([...acc]);   // acc is in this closure — always correct
          setTraceOpen(false);
          setSteps([]);
          setLoading(false);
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
        },
        // onError
        (msg) => {
          setError(msg);
          setSteps([]);
          setLoading(false);
        }
      );
      // If the stream auto-created a new session (server restart), update state
      if (returnedSid && returnedSid !== sessionId) {
        setSessionId(returnedSid);
      }
    } catch (e: any) {
      setError(
        e?.message ||
          "Network error — is the API server running on port 8000?"
      );
      setSteps([]);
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

      {/* Live trace — visible while streaming, sits above input */}
      {steps.length > 0 && <AgentSteps steps={steps} />}

      {/* Completed trace toggle — always visible above input after answer */}
      {steps.length === 0 && lastTrace.length > 0 && (
        <div className="trace-summary">
          <button className="trace-toggle" onClick={() => setTraceOpen((o) => !o)}>
            {traceOpen ? "▼ Hide agent trace" : "▶ Show agent trace"}&nbsp;
            <span className="trace-badge">{lastTrace.length} steps</span>
          </button>
          {traceOpen && <AgentSteps steps={lastTrace} />}
        </div>
      )}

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
