import React from "react";
import { ApplicableSection } from "../types";

interface Props {
  section: ApplicableSection;
}

export default function SectionCard({ section }: Props) {
  const style: React.CSSProperties = {
    display: "inline-flex",
    alignItems: "flex-start",
    gap: "8px",
    background: "#f0fdf4",
    border: "1px solid #86efac",
    borderRadius: "8px",
    padding: "8px 12px",
    marginRight: "8px",
    marginBottom: "8px",
    maxWidth: "260px",
    verticalAlign: "top",
  };

  const badge: React.CSSProperties = {
    background: "#16a34a",
    color: "#fff",
    borderRadius: "6px",
    padding: "2px 7px",
    fontSize: "12px",
    fontWeight: 700,
    whiteSpace: "nowrap",
    flexShrink: 0,
  };

  const textStyle: React.CSSProperties = {
    fontSize: "12px",
    color: "#374151",
    lineHeight: 1.4,
    wordBreak: "break-word",
  };

  return (
    <div style={style}>
      <span style={badge}>§{section.section}</span>
      {section.text && (
        <span style={textStyle} title={section.text}>
          {section.text.length > 80
            ? section.text.slice(0, 80) + "…"
            : section.text}
        </span>
      )}
    </div>
  );
}
