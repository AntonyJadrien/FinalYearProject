import React, { useState, useEffect } from 'react';
import ExplainPanel from '../components/ExplainPanel';
import { Cpu, Layers, GitCommit, Sliders, Box, ShieldCheck, Database } from 'lucide-react';

export default function ArchitectureView({ activeDataset = 'nsl-kdd', explainMode }) {
  const isUnsw = activeDataset === 'unsw-nb15';
  const [arch, setArch] = useState(null);

  useEffect(() => {
    const url = isUnsw ? '/api/unsw/architecture' : '/api/model/architecture';
    fetch(url)
      .then((res) => res.json())
      .then((json) => setArch(json))
      .catch((err) => console.error('Failed to load architecture', err));
  }, [activeDataset, isUnsw]);

  return (
    <div className="animate-fade">
      <ExplainPanel
        visible={explainMode}
        title={
          isUnsw
            ? "Unified Hybrid BiGRU + Attention + Transformer Architecture (UNSW-NB15 Track)"
            : "Why Hybrid BiGRU + Attention + Transformer? (NSL-KDD Track)"
        }
        summary={
          isUnsw
            ? "The UNSW-NB15 benchmark utilizes the identical neural topology as our primary model, preserving scientific rigor across benchmarks. Network flows are embedded from 194 continuous dimensions into a 64-dimensional latent space. A BiGRU extracts bidirectional sequential dependencies across 10 timesteps, Temporal Multi-Head Attention focuses on anomaly bursts, and a lightweight Transformer Encoder models flow-wide correlations before final 10-class logit classification."
            : "Intrusion attacks exhibit both short-term temporal dependencies and long-term contextual patterns. A standard CNN treats packets as isolated pixels. A vanilla RNN suffers from vanishing gradients. Our hybrid architecture combines: (1) BiGRU to track backward and forward sequential transitions, (2) Temporal Attention to dynamically weight anomalous bursts, and (3) a lightweight Transformer block to capture high-order packet correlation."
        }
        takeaway={
          isUnsw
            ? "147,754 parameters provide expressive power to separate 10 modern attack categories while maintaining zero arithmetic overflow under ezkl Halo2 circuit constraints."
            : "146,053 parameters balance fast training on edge clients with sufficient expressive power to detect zero-day polymorphic network probes."
        }
      />

      {/* Metrics Row */}
      <div className="metrics-row">
        <div className="metric-box">
          <div className="metric-box-label">
            <span>Total Parameters</span>
            <Cpu size={14} color="#a3a3ad" />
          </div>
          <div className="metric-box-val">
            {arch?.totalParameters?.toLocaleString() || (isUnsw ? '147,754' : '146,053')}
          </div>
          <div className="metric-box-sub">Full model weights ({isUnsw ? 'UNSW' : 'NSL'})</div>
        </div>

        <div className="metric-box">
          <div className="metric-box-label">
            <span>Input Dimensions</span>
            <Box size={14} color="#a3a3ad" />
          </div>
          <div className="metric-box-val">10 × {isUnsw ? '194' : '122'}</div>
          <div className="metric-box-sub">10 timesteps, {isUnsw ? '194' : '122'} features</div>
        </div>

        <div className="metric-box">
          <div className="metric-box-label">
            <span>Attention Heads</span>
            <Sliders size={14} color="#a3a3ad" />
          </div>
          <div className="metric-box-val">4 Heads</div>
          <div className="metric-box-sub">Temporal multi-head query</div>
        </div>

        <div className="metric-box">
          <div className="metric-box-label">
            <span>Target Categories</span>
            <Layers size={14} color="#a3a3ad" />
          </div>
          <div className="metric-box-val">{isUnsw ? '10' : '5'} Classes</div>
          <div className="metric-box-sub">
            {isUnsw ? '10 Modern attack categories' : 'Normal, DoS, Probe, R2L, U2R'}
          </div>
        </div>
      </div>

      {/* Deep Layer-by-Layer Flow */}
      <div className="panel-card" style={{ marginBottom: '28px' }}>
        <div className="panel-card-header">
          <div className="panel-card-title">
            <Layers size={18} />
            <span>Neural Architecture Pipeline ({isUnsw ? 'UNSW-NB15 Track' : 'NSL-KDD Track'})</span>
          </div>
          <span className="badge badge-valid">PyTorch Implementation</span>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
          {arch?.layers?.map((layer, idx) => (
            <div
              key={idx}
              style={{
                padding: '16px 20px',
                background: 'var(--bg-surface)',
                border: '1px solid var(--border-subtle)',
                borderRadius: 'var(--radius-md)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                flexWrap: 'wrap',
                gap: '14px',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
                <div
                  style={{
                    width: '32px',
                    height: '32px',
                    borderRadius: '50%',
                    background: 'rgba(255, 255, 255, 0.08)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    fontFamily: 'var(--font-mono)',
                    fontWeight: 700,
                    fontSize: '0.85rem',
                    color: '#fff',
                  }}
                >
                  {idx + 1}
                </div>
                <div>
                  <div style={{ fontWeight: 700, fontSize: '0.95rem', color: '#fff' }}>
                    {layer.name}
                  </div>
                  <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                    {layer.role}
                  </div>
                </div>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
                <span className="badge badge-neutral">{layer.type}</span>
                <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.82rem', color: '#e4e4e9' }}>
                  {layer.inputDim} → {layer.outputDim}
                </span>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Circuit Compatibility */}
      <div className="panel-card">
        <div className="panel-card-header">
          <div className="panel-card-title">
            <ShieldCheck size={18} />
            <span>Hardware & Arithmetic Circuit Compilation ({isUnsw ? 'unsw_intrusion.onnx' : 'intrusion_fixed.onnx'})</span>
          </div>
        </div>
        <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)', lineHeight: '1.6' }}>
          This architecture is specifically optimized for <strong>ezkl Halo2 circuit generation</strong>. Standard attention mechanisms use non-polynomial softplus or unbounded divisions that blow up arithmetic circuit constraint sizes. Our model utilizes polynomial-friendly LayerNorm approximations and calibrated quantization scales to fit snugly inside a <code>2^17</code> row Halo2 KZG circuit for both benchmark tracks.
        </p>
      </div>
    </div>
  );
}
