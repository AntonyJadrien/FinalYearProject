import React from 'react';
import { Lightbulb, Info } from 'lucide-react';

export default function ExplainPanel({ title, summary, takeaway, visible }) {
  if (!visible) return null;

  return (
    <div className="explain-panel animate-fade">
      <div className="explain-panel-header">
        <Lightbulb size={18} color="#ffffff" />
        <h4>{title || "Explainability & Technical Context"}</h4>
      </div>
      <p>{summary}</p>
      {takeaway && (
        <div className="takeaway">
          <Info size={14} color="#a3a3ad" />
          <span><strong>Key Insight:</strong> {takeaway}</span>
        </div>
      )}
    </div>
  );
}
