import React from "react";
import { Citation } from "../types";

interface Props {
  citations: Citation[];
}

/**
 * CitationPanel — renders each citation (a plain section-identifier string
 * like "115BAC", "80CCD(2)", "16(ia)") as a first-class badge row.
 * No extra click required — every section reference is always visible.
 */
export default function CitationPanel({ citations }: Props) {
  if (!citations || citations.length === 0) return null;

  const panelStyle: React.CSSProperties = {
    marginTop: "12px",
    borderTop: "1px solid #e5e7eb",
    paddingTop: "10px",
  };

  const headerStyle: React.CSSProperties = {
    fontSize: "11px",
    fontWeight: 700,
    textTransform: "uppercase",
    letterSpacing: "0.06em",
    color: "#6b7280",
    marginBottom: "8px",
  };

  const listStyle: React.CSSProperties = {
    display: "flex",
    flexWrap: "wrap",
    gap: "6px",
  };

  const badge: React.CSSProperties = {
    background: "#eff6ff",
    border: "1px solid #bfdbfe",
    color: "#1d4ed8",
    borderRadius: "6px",
    padding: "3px 10px",
    fontSize: "12px",
    fontWeight: 600,
    fontFamily: "monospace",
    whiteSpace: "nowrap",
  };

  return (
    <div style={panelStyle}>
      <div style={headerStyle}>Citations ({citations.length})</div>
      <div style={listStyle}>
        {citations.map((c, i) => (
          <span key={i} style={badge} title={"Section " + c}>
            {"\u00a7"}{c}
          </span>
        ))}
      </div>
    </div>
  );
}
