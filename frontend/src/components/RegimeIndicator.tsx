import React from "react";

interface Props {
  regime: string; // "new" | "old" | "unknown"
}

export default function RegimeIndicator({ regime }: Props) {
  if (!regime || regime === "unknown") return null;

  const isNew = regime.toLowerCase() === "new";
  const label = isNew ? "NEW REGIME" : "OLD REGIME";

  const style: React.CSSProperties = {
    display: "inline-block",
    padding: "3px 10px",
    borderRadius: "12px",
    fontSize: "11px",
    fontWeight: 700,
    letterSpacing: "0.06em",
    textTransform: "uppercase",
    backgroundColor: isNew ? "#0ea5e9" : "#7c3aed",
    color: "#fff",
    marginBottom: "10px",
  };

  return <span style={style}>{label}</span>;
}
