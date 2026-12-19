import React from 'react';
import ExplainPanel from '../components/ExplainPanel';
import {
  ShieldCheck,
  Users,
  Radio,
  Cpu,
  Layers,
  FileCheck2,
  Activity,
  ArrowUpRight,
  Database
} from 'lucide-react';

export default function OverviewView({ status, activeDataset = 'nsl-kdd', explainMode, onNavigate }) {
  const isUnsw = activeDataset === 'unsw-nb15';

  return (
    <div className="animate-fade">
      <ExplainPanel
        visible={explainMode}
        title={
          isUnsw
            ? "UNSW-NB15 Benchmark: Privacy-Preserving Collaborative Defense"
            : "What is this system and why does it exist? (NSL-KDD Benchmark)"
        }
        summary={
          isUnsw
            ? "Collaborative intrusion defense across modern enterprise networks without central raw telemetry aggregation. Across 175,341 UNSW-NB15 training flows, 5 decentralized edge nodes participate in Dirichlet Non-IID training (alpha = 0.5) over 10 distinct attack categories with 194 features. Each client update is cryptographically attested using ezkl Halo2 Zero-Knowledge Proofs before FedAvg aggregation into artifacts/global_model_unsw_nb15.pt."
            : "Collaborative network defense has historically required centralized logging, violating enterprise privacy laws (GDPR, HIPAA) and exposing internal topologies. This platform demonstrates privacy-preserving Federated Learning across 5 simulated nodes with Non-IID Dirichlet traffic partitions. To prevent malicious client poisoning attacks, every local weight gradient is mathematically attested using ezkl and Halo2 Zero-Knowledge Proofs before server-side FedAvg aggregation."
        }
        takeaway="Data never leaves client premises; only cryptographically verified weight updates contribute to the global detection model."
      />

      {/* Metrics Row */}
      <div className="metrics-row">
        <div className="metric-box">
          <div className="metric-box-label">
            <span>Global Model</span>
            <Cpu size={14} color="#a3a3ad" />
          </div>
          <div className="metric-box-val">
            {status?.modelLoaded ? (isUnsw ? '147,754' : '146,053') : 'OFFLINE'}
          </div>
          <div className="metric-box-sub">Trained neural parameters</div>
        </div>

        <div className="metric-box">
          <div className="metric-box-label">
            <span>Federated Nodes</span>
            <Users size={14} color="#a3a3ad" />
          </div>
          <div className="metric-box-val">5 Clients</div>
          <div className="metric-box-sub">Dirichlet α=0.5 Non-IID</div>
        </div>

        <div className="metric-box">
          <div className="metric-box-label">
            <span>ZKP Circuit</span>
            <ShieldCheck size={14} color="#a3a3ad" />
          </div>
          <div className="metric-box-val">Halo2 / KZG</div>
          <div className="metric-box-sub">ezkl Plonkish (2^17 rows)</div>
        </div>

        <div className="metric-box">
          <div className="metric-box-label">
            <span>Test Bench</span>
            <Layers size={14} color="#a3a3ad" />
          </div>
          <div className="metric-box-val">{isUnsw ? '82,323' : '22,544'}</div>
          <div className="metric-box-sub">
            {isUnsw ? 'UNSW-NB15 test flows' : 'NSL-KDD test connections'}
          </div>
        </div>
      </div>

      {/* System Status and Architecture Overview */}
      <div className="grid-2col">
        {/* Component Health */}
        <div className="panel-card">
          <div className="panel-card-header">
            <div className="panel-card-title">
              <Activity size={18} />
              <span>Core Subsystem Status ({isUnsw ? 'UNSW-NB15' : 'NSL-KDD'})</span>
            </div>
            <span className="badge badge-valid">Online</span>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '10px 14px', background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)' }}>
              <div>
                <div style={{ fontWeight: 600, fontSize: '0.88rem' }}>Global PyTorch Model</div>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>
                  artifacts/{isUnsw ? 'global_model_unsw_nb15.pt' : 'global_model.pt'}
                </div>
              </div>
              <span className={`badge ${status?.modelLoaded ? 'badge-valid' : 'badge-danger'}`}>
                {status?.modelLoaded ? 'LOADED ✓' : 'MISSING'}
              </span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '10px 14px', background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)' }}>
              <div>
                <div style={{ fontWeight: 600, fontSize: '0.88rem' }}>ZKP Verification Artifacts</div>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>
                  {isUnsw ? 'artifacts/zkp_unsw_nb15/' : 'artifacts/zkp_real_fixed/'} (settings, vk, srs, proof)
                </div>
              </div>
              <span className={`badge ${status?.zkpArtifactsPresent ? 'badge-valid' : 'badge-danger'}`}>
                {status?.zkpArtifactsPresent ? 'READY ✓' : 'MISSING'}
              </span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '10px 14px', background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)' }}>
              <div>
                <div style={{ fontWeight: 600, fontSize: '0.88rem' }}>Data Preprocessing Pipeline</div>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>
                  {isUnsw ? 'OneHot + StandardScaler (194 features, 10 classes)' : 'OneHot + StandardScaler (122 features, 5 classes)'}
                </div>
              </div>
              <span className={`badge ${status?.preprocessorReady ? 'badge-valid' : 'badge-danger'}`}>
                {status?.preprocessorReady ? 'READY ✓' : 'INITIALIZING'}
              </span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '10px 14px', background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)' }}>
              <div>
                <div style={{ fontWeight: 600, fontSize: '0.88rem' }}>Live Network Sniffer</div>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>Scapy engine & Npcap driver</div>
              </div>
              <span className={`badge ${status?.liveCaptureAvailable ? 'badge-valid' : 'badge-warn'}`}>
                {status?.liveCaptureAvailable ? 'AVAILABLE ✓' : 'DISABLED'}
              </span>
            </div>
          </div>
        </div>

        {/* Quick Launch & Walkthrough */}
        <div className="panel-card">
          <div className="panel-card-header">
            <div className="panel-card-title">
              <FileCheck2 size={18} />
              <span>Interactive Quick Actions</span>
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
            <div
              style={{ padding: '14px', background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)', cursor: 'pointer', border: '1px solid var(--border-subtle)', transition: 'all 0.2s' }}
              onClick={() => onNavigate('zkp')}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '4px' }}>
                <span style={{ fontWeight: 600, fontSize: '0.9rem', color: '#fff' }}>Run Cryptographic ZKP Verification</span>
                <ArrowUpRight size={16} color="#a3a3ad" />
              </div>
              <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                Test ezkl/Halo2 proof checking and trigger the live Tamper Detection security test ({isUnsw ? 'UNSW-NB15' : 'NSL-KDD'}).
              </p>
            </div>

            <div
              style={{ padding: '14px', background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)', cursor: 'pointer', border: '1px solid var(--border-subtle)', transition: 'all 0.2s' }}
              onClick={() => onNavigate('inference')}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '4px' }}>
                <span style={{ fontWeight: 600, fontSize: '0.9rem', color: '#fff' }}>Test Real-Time Model Inference</span>
                <ArrowUpRight size={16} color="#a3a3ad" />
              </div>
              <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                Pick test traffic windows and see the BiGRU-Transformer predict Normal vs {isUnsw ? '10 Attack Categories' : '5 Attack Classes'}.
              </p>
            </div>

            <div
              style={{ padding: '14px', background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)', cursor: 'pointer', border: '1px solid var(--border-subtle)', transition: 'all 0.2s' }}
              onClick={() => onNavigate('live')}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '4px' }}>
                <span style={{ fontWeight: 600, fontSize: '0.9rem', color: '#fff' }}>Launch Live Packet Sniffer</span>
                <ArrowUpRight size={16} color="#a3a3ad" />
              </div>
              <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                Inspect real packets, flow rates, and protocol counts on your local network adapter.
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Architecture Highlights */}
      <div className="panel-card">
        <div className="panel-card-header">
          <div className="panel-card-title">
            <Cpu size={18} />
            <span>Honest Architectural Separation</span>
          </div>
        </div>
        <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', lineHeight: '1.6', marginBottom: '14px' }}>
          This application adheres to sound cybersecurity engineering principles:
        </p>
        <div className="grid-2col" style={{ marginBottom: 0 }}>
          <div style={{ padding: '16px', background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
            <h5 style={{ color: '#fff', fontSize: '0.88rem', marginBottom: '6px' }}>Network Flow Monitoring Layer</h5>
            <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', lineHeight: '1.5' }}>
              Captures actual live packets from physical Wi-Fi/Ethernet adapters using Scapy. Extracts IP, ports, frame size, protocol breakdown, and flow state in real-time.
            </p>
          </div>
          <div style={{ padding: '16px', background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
            <h5 style={{ color: '#fff', fontSize: '0.88rem', marginBottom: '6px' }}>Intrusion Classifier Layer</h5>
            <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', lineHeight: '1.5' }}>
              Operates strictly on the aggregated flow, service, and host features constructed during dataset extraction ({isUnsw ? '194 features, 10 classes' : '122 features, 5 classes'}). We avoid fabricating predictions from isolated raw packet headers.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
