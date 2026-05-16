// AgentSteps.tsx — live pipeline trace panel shown while a response is streaming
import React from "react";
import { PipelineStep } from "../types";

interface Props {
  steps: PipelineStep[];
}

const ICON: Record<PipelineStep["status"], string> = {
  pending:  "○",
  running:  "⏳",
  done:     "✅",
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
            <div className="agent-step-detail">{s.detail}</div>
          )}
        </div>
      ))}
    </div>
  );
};

export default AgentSteps;
