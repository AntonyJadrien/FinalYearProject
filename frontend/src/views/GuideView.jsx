import React from 'react';
import ExplainPanel from '../components/ExplainPanel';
import { BookOpen, Sparkles, CheckCircle2, HelpCircle, Database, ShieldCheck } from 'lucide-react';

export default function GuideView({ activeDataset = 'nsl-kdd', explainMode, onNavigate }) {
  const isUnsw = activeDataset === 'unsw-nb15';

  const steps = [
    {
      num: 1,
      title: 'Command Cockpit & Dual Benchmark Selection (Overview)',
      say: 'Welcome. Our project solves two critical challenges in cybersecurity: maintaining privacy using Federated Learning across 5 clients, and cryptographically proving model integrity using Zero-Knowledge Proofs. We support two independent benchmark tracks: NSL-KDD (122 features, 5 classes) and UNSW-NB15 (194 features, 10 classes).',
      action: 'Show that the global model, ezkl circuit artifacts, and preprocessing pipeline are all green and online. Demonstrate the Dataset Switcher in the sidebar.',
      tab: 'overview',
    },
    {
      num: 2,
      title: 'Decentralized Federation & Dirichlet Non-IID Partitioning',
      say: 'In real networks, organizations have heterogeneous traffic. We model this using Dirichlet allocation (alpha=0.5) across 5 nodes. Each client trains locally for 3 epochs without leaking raw connection logs.',
      action: 'Click into different Client nodes (Node 1 to Node 5) to show the skewed class distribution bars across either 5 (NSL) or 10 (UNSW) attack categories.',
      tab: 'federated',
    },
    {
      num: 3,
      title: 'The Showstopper: Zero-Knowledge Proof Verification',
      say: 'How does the central server trust client updates without seeing their data? We compile the model into an ezkl/Halo2 arithmetic circuit with KZG commitments.',
      action: 'Click "VERIFY CURRENT PROOF" to run real cryptographic verification (Valid ✓). Then click "TEST WITH TAMPERED PROOF" to prove that corrupt/poisoned weights are instantly rejected (Invalid ✗).',
      tab: 'zkp',
    },
    {
      num: 4,
      title: 'Real-Time IDS Model Inference Playground',
      say: 'Here we evaluate the BiGRU + Attention + Transformer global model on genuine test traffic across 10-step temporal sliding windows.',
      action: 'Click "🎲 Pick Random Test Sample" or filter by specific attack categories to show dynamic inference, confidence meters, and the full feature breakdown.',
      tab: 'inference',
    },
    {
      num: 5,
      title: 'Quantitative Evaluation & Confusion Matrices',
      say: 'We evaluate the aggregated global model on the full untouched test partition without data leakage: 22,535 test sequences for NSL-KDD and 82,323 for UNSW-NB15.',
      action: 'Examine overall accuracy, macro F1, weighted recall, per-class breakdown, and toggle between Raw and Normalized confusion matrix views.',
      tab: 'evaluation',
    },
    {
      num: 6,
      title: 'Live Network Sniffer & Engineering Integrity',
      say: 'We integrate a real-time Scapy sniffer on the local machine. We maintain an honest engineering separation: raw packets provide network telemetry, while connection-level inference operates on preprocessed flow features.',
      action: 'Click "START CAPTURE", browse in another window, and observe the live packet table update with real IPs, ports, and protocols.',
      tab: 'live',
    },
  ];

  const qna = [
    {
      q: 'Why not just centralize the training data?',
      a: 'Network logs expose internal server IPs, unencrypted payloads, and corporate topologies. Privacy regulations (GDPR/HIPAA) strictly forbid centralizing raw telemetry. Federated Learning ensures raw logs never leave the client premises.',
    },
    {
      q: 'Why did you implement two separate datasets (NSL-KDD and UNSW-NB15)?',
      a: 'NSL-KDD (122 features, 5 legacy classes) is the classic NIDS benchmark. UNSW-NB15 (194 features, 10 modern classes) models contemporary protocols, low-rate multi-stage attacks, and extreme class imbalance. Running both under the identical BiGRU-Transformer architecture and ezkl ZKP framework proves that our privacy-preserving methodology is generalizable and robust.',
    },
    {
      q: 'Why is Dirichlet Non-IID distribution crucial?',
      a: 'If every client has identical (IID) traffic, federated aggregation is trivial. Real company branches have vastly different traffic (e.g. web servers see DoS attacks, while database servers see SQL probes). Dirichlet alpha=0.5 rigorously stress-tests the model against realistic data heterogeneity.',
    },
    {
      q: 'What is the exact purpose of Zero-Knowledge Proofs here?',
      a: 'Standard federated learning is vulnerable to model poisoning, where rogue clients submit corrupted gradients to degrade the global model or insert backdoors. ZKP mathematically proves that the client executed the agreed circuit on valid data without revealing private weights.',
    },
    {
      q: 'Why are raw packets separated from tabular flow inference?',
      a: 'Raw packets contain only Ethernet/IP headers and payloads. Tabular NIDS features include aggregated flow metrics like historical connection counts and error rates over temporal windows. Passing raw packets directly into a tabular model produces fake results; our separation reflects sound engineering integrity.',
    },
  ];

  return (
    <div className="animate-fade">
      <ExplainPanel
        visible={explainMode}
        title="Presentation Master Guide"
        summary="Use this structured guide during your live presentation or project demonstration. It provides the exact narrative flow, interactive steps, and answers to common evaluator questions."
        takeaway="Focus on the dual pillars: Privacy (Federated Learning) and Trustless Verification (Zero-Knowledge Proofs)."
      />

      {/* 6-Step Demo Script */}
      <div className="panel-card" style={{ marginBottom: '28px' }}>
        <div className="panel-card-header">
          <div className="panel-card-title">
            <Sparkles size={18} />
            <span>Click-by-Click Live Demonstration Script</span>
          </div>
          <span className="badge badge-valid">6 Steps</span>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
          {steps.map((s) => (
            <div
              key={s.num}
              style={{
                padding: '16px 20px',
                background: 'var(--bg-surface)',
                borderRadius: 'var(--radius-md)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
                <span style={{ fontWeight: 700, fontSize: '0.95rem', color: '#fff' }}>
                  Step {s.num}: {s.title}
                </span>
                <button
                  className="btn-secondary"
                  style={{ padding: '6px 12px', fontSize: '0.75rem' }}
                  onClick={() => onNavigate(s.tab)}
                >
                  Open View →
                </button>
              </div>

              <div style={{ fontSize: '0.82rem', color: '#e4e4e9', marginBottom: '6px' }}>
                <strong>What to Say:</strong> <em>"{s.say}"</em>
              </div>

              <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                <strong>What to Show:</strong> {s.action}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Defense Q&A Cheatsheet */}
      <div className="panel-card">
        <div className="panel-card-header">
          <div className="panel-card-title">
            <HelpCircle size={18} />
            <span>Evaluator Defense Q&A Cheatsheet</span>
          </div>
          <span className="badge badge-neutral">Essential Answers</span>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
          {qna.map((item, idx) => (
            <div
              key={idx}
              style={{
                padding: '14px 18px',
                background: 'var(--bg-surface)',
                borderRadius: 'var(--radius-sm)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <div style={{ fontWeight: 600, color: '#ffffff', fontSize: '0.88rem', marginBottom: '6px' }}>
                Q: {item.q}
              </div>
              <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)', lineHeight: '1.5' }}>
                {item.a}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
