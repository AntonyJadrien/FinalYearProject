import React from 'react';
import { Lightbulb, Terminal, CheckCircle2 } from 'lucide-react';

export default function TopBar({ activeTab, activeDataset, setActiveDataset, explainMode, setExplainMode, status }) {
  const titles = {
    overview: 'Command Cockpit & System Health',
    federated: 'Decentralized Non-IID Dirichlet Federation',
    zkp: 'Zero-Knowledge Proof Cryptographic Verification',
    inference: activeDataset === 'unsw-nb15' ? 'IDS Model Inference Demo (UNSW-NB15 Records)' : 'IDS Model Inference Demo (NSL-KDD Records)',
    live: 'Real-Time Packet Capture Engine',
    architecture: 'BiGRU + Attention + Transformer Architecture',
    evaluation: 'Quantitative Benchmarks & Evaluation Metrics',
    guide: 'Presentation Script & Evaluation Cheatsheet',
  };

  const isUnsw = activeDataset === 'unsw-nb15';

  return (
    <header className="top-bar">
      <div className="top-bar-left">
        <span className="page-title-badge">{activeTab}</span>
        <span style={{
          padding: '2px 8px',
          borderRadius: '4px',
          fontSize: '0.72rem',
          fontWeight: 700,
          background: isUnsw ? 'rgba(56, 189, 248, 0.15)' : 'rgba(168, 85, 247, 0.15)',
          color: isUnsw ? '#38bdf8' : '#c084fc',
          border: `1px solid ${isUnsw ? 'rgba(56, 189, 248, 0.3)' : 'rgba(168, 85, 247, 0.3)'}`,
        }}>
          {isUnsw ? 'UNSW-NB15 (10 Classes • 194 Features)' : 'NSL-KDD (5 Classes • 122 Features)'}
        </span>
        <h2 className="page-main-heading">{titles[activeTab] || 'Federated NIDS'}</h2>
      </div>

      <div className="top-bar-right">
        {status?.modelLoaded && (
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '0.8rem', color: '#a3a3ad' }}>
            <CheckCircle2 size={14} color="#ffffff" />
            <span>Weights Verified ({isUnsw ? 'global_model_unsw_nb15.pt' : 'global_model.pt'})</span>
          </div>
        )}

        <button
          className={`explain-toggle-btn ${explainMode ? 'active' : ''}`}
          onClick={() => setExplainMode(!explainMode)}
          title="Toggle explainable walkthrough explanations"
        >
          <Lightbulb size={14} />
          <span>{explainMode ? 'Explainability ON' : 'Explain This'}</span>
        </button>
      </div>
    </header>
  );
}
