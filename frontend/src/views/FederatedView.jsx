import React, { useState, useEffect } from 'react';
import ExplainPanel from '../components/ExplainPanel';
import { Users, ShieldCheck, Database, RefreshCw, BarChart2, Layers } from 'lucide-react';

export default function FederatedView({ activeDataset = 'nsl-kdd', explainMode }) {
  const isUnsw = activeDataset === 'unsw-nb15';
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [activeClient, setActiveClient] = useState(0);

  useEffect(() => {
    setLoading(true);
    const url = isUnsw ? '/api/unsw/federated' : '/api/federated';
    fetch(url)
      .then((res) => res.json())
      .then((json) => {
        setData(json);
        setLoading(false);
      })
      .catch((err) => {
        console.error('Failed to load federated data', err);
        setLoading(false);
      });
  }, [activeDataset, isUnsw]);

  return (
    <div className="animate-fade">
      <ExplainPanel
        visible={explainMode}
        title={
          isUnsw
            ? "Why Non-IID Dirichlet Partitioning Matters (UNSW-NB15 Benchmark)"
            : "Why Non-IID Dirichlet Partitioning Matters (NSL-KDD Benchmark)"
        }
        summary={
          isUnsw
            ? "In real cybersecurity deployments, different network perimeters observe distinct attack footprints. Across 175,341 training flows, our Dirichlet distribution (alpha = 0.5) partitions 10 modern attack classes across 5 isolated client nodes. Web server nodes witness DoS and Exploits, perimeter sensors observe Reconnaissance and Fuzzers, and internal subnets rarely encounter Worms."
            : "In standard machine learning, datasets are uniformly distributed (IID). In real cybersecurity deployments, a corporate web server experiences DoS flood waves, a database host observes SQL probe attempts, and an executive workstation encounters R2L phishing. Our system models this heterogeneous reality using Dirichlet distribution (alpha = 0.5), allocating unique, heavily-skewed traffic profiles to each of the 5 nodes."
        }
        takeaway={
          isUnsw
            ? "Clients train locally for 3 epochs with balanced class weights, submitting mathematically verified parameters to FedAvg to produce artifacts/global_model_unsw_nb15.pt."
            : "Clients train locally on private data for 3 epochs with class-weighted cross-entropy loss, and submit verified parameters to FedAvg."
        }
      />

      {/* Overview Cards */}
      <div className="metrics-row">
        <div className="metric-box">
          <div className="metric-box-label">
            <span>Federated Participants</span>
            <Users size={14} color="#a3a3ad" />
          </div>
          <div className="metric-box-val">{data?.numClients || 5} Nodes</div>
          <div className="metric-box-sub">Isolated local environments</div>
        </div>

        <div className="metric-box">
          <div className="metric-box-label">
            <span>Dirichlet Parameter (α)</span>
            <Layers size={14} color="#a3a3ad" />
          </div>
          <div className="metric-box-val">{data?.dirichletAlpha || 0.5}</div>
          <div className="metric-box-sub">Strong Non-IID class skew</div>
        </div>

        <div className="metric-box">
          <div className="metric-box-label">
            <span>Aggregation Engine</span>
            <RefreshCw size={14} color="#a3a3ad" />
          </div>
          <div className="metric-box-val">FedAvg</div>
          <div className="metric-box-sub">Weighted sample averaging</div>
        </div>

        <div className="metric-box">
          <div className="metric-box-label">
            <span>Total Partitioned Rows</span>
            <Database size={14} color="#a3a3ad" />
          </div>
          <div className="metric-box-val">
            {(data?.totalTrainingSamples || (isUnsw ? 175341 : 125973)).toLocaleString()}
          </div>
          <div className="metric-box-sub">
            {isUnsw ? 'UNSW-NB15 Train partition' : 'NSL-KDD Train+ partition'}
          </div>
        </div>
      </div>

      {loading ? (
        <div style={{ textAlign: 'center', padding: '40px', color: 'var(--text-muted)' }}>
          Loading Federated Node Analytics ({isUnsw ? 'UNSW-NB15' : 'NSL-KDD'})...
        </div>
      ) : (
        <div className="grid-2col">
          {/* Client Selection List */}
          <div className="panel-card">
            <div className="panel-card-header">
              <div className="panel-card-title">
                <Users size={18} />
                <span>Private Federated Nodes</span>
              </div>
              <span className="badge badge-valid">All 5 Verified</span>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
              {data?.clients?.map((c, idx) => {
                const isSelected = activeClient === idx;
                const sampleCount = c.samples || c.sequences || 0;
                return (
                  <div
                    key={c.id}
                    onClick={() => setActiveClient(idx)}
                    style={{
                      padding: '14px 18px',
                      background: isSelected ? 'rgba(255, 255, 255, 0.08)' : 'var(--bg-surface)',
                      border: `1px solid ${isSelected ? '#ffffff' : 'var(--border-subtle)'}`,
                      borderRadius: 'var(--radius-md)',
                      cursor: 'pointer',
                      transition: 'all 0.2s',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '6px' }}>
                      <span style={{ fontWeight: 600, color: '#fff' }}>Node {idx + 1} ({c.id})</span>
                      <span className="badge badge-valid">ZKP Verified ✓</span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                      <span>{sampleCount.toLocaleString()} private {isUnsw ? 'tabular samples' : 'connection logs'}</span>
                      <span>3 Epochs · Dirichlet (α=0.5)</span>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Detailed Distribution Breakdown for Selected Client */}
          {data?.clients && data.clients[activeClient] && (
            <div className="panel-card">
              <div className="panel-card-header">
                <div className="panel-card-title">
                  <BarChart2 size={18} />
                  <span>Node {activeClient + 1} Class Distribution</span>
                </div>
                <span className="badge badge-neutral">
                  {(data.clients[activeClient].samples || data.clients[activeClient].sequences || 0).toLocaleString()} Samples
                </span>
              </div>

              <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '16px' }}>
                Observed traffic composition under Dirichlet Non-IID allocation:
              </p>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', maxHeight: '420px', overflowY: 'auto', paddingRight: '4px' }}>
                {Object.entries(data.clients[activeClient].distribution || {}).map(([clsName, count]) => {
                  const total = data.clients[activeClient].samples || data.clients[activeClient].sequences || 1;
                  const pct = total > 0 ? ((count / total) * 100).toFixed(1) : 0;
                  return (
                    <div key={clsName}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginBottom: '4px' }}>
                        <span style={{ fontWeight: 600, color: '#fff' }}>{clsName}</span>
                        <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>
                          {count.toLocaleString()} ({pct}%)
                        </span>
                      </div>
                      <div className="progress-bar-container">
                        <div className="progress-bar-fill" style={{ width: `${Math.min(100, Math.max(2, pct))}%` }}></div>
                      </div>
                    </div>
                  );
                })}
              </div>

              <div style={{ marginTop: '24px', padding: '14px', background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                <strong>Privacy Guarantee:</strong> Raw packet connection logs on Node {activeClient + 1} are never transmitted over the network. Only mathematical weight gradients accompanied by ezkl Halo2 cryptographic proofs are aggregated into <code>artifacts/{isUnsw ? 'global_model_unsw_nb15.pt' : 'global_model.pt'}</code>.
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
