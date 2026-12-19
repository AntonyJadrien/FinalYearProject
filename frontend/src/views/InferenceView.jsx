import React, { useState, useEffect } from 'react';
import ExplainPanel from '../components/ExplainPanel';
import {
  PlayCircle,
  Dices,
  CheckCircle2,
  AlertTriangle,
  Layers,
  Activity,
  Sliders,
  Sparkles,
  ShieldAlert,
  RotateCcw,
  BarChart2
} from 'lucide-react';

const NSL_CLASSES = ['Normal', 'DoS', 'Probe', 'R2L', 'U2R'];
const UNSW_CLASSES = ['Normal', 'Fuzzers', 'Analysis', 'Backdoor', 'DoS', 'Exploits', 'Generic', 'Reconnaissance', 'Shellcode', 'Worms'];

export default function InferenceView({ activeDataset = 'nsl-kdd', explainMode }) {
  const isUnsw = activeDataset === 'unsw-nb15';
  const currentClasses = isUnsw ? UNSW_CLASSES : NSL_CLASSES;

  const [sampleIndex, setSampleIndex] = useState(128);
  const [inferenceData, setInferenceData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [selectedClassFilter, setSelectedClassFilter] = useState(null);
  const [classScores, setClassScores] = useState({});

  const fetchInference = async (idx = null, isRandom = false, targetClass = null) => {
    setLoading(true);
    setSelectedClassFilter(targetClass);
    try {
      let url = isUnsw ? '/api/unsw/inference/sample' : '/api/inference/sample';
      if (targetClass) {
        url += `?target_class=${encodeURIComponent(targetClass)}`;
      } else if (isRandom) {
        url += '?random=true';
      } else {
        url += `?index=${idx ?? sampleIndex}`;
      }

      const res = await fetch(url);
      const json = await res.json();
      setInferenceData(json);
      if (json.index !== undefined) {
        setSampleIndex(json.index);
      }

      // Update session test scores
      if (json.actualClass) {
        setClassScores((prev) => {
          const prevClass = prev[json.actualClass] || { correct: 0, total: 0 };
          return {
            ...prev,
            [json.actualClass]: {
              correct: prevClass.correct + (json.isCorrect ? 1 : 0),
              total: prevClass.total + 1,
            },
          };
        });
      }
    } catch (err) {
      console.error('Inference error', err);
    } finally {
      setLoading(false);
    }
  };

  const resetScores = () => {
    setClassScores({});
  };

  useEffect(() => {
    setSelectedClassFilter(null);
    setClassScores({});
    fetchInference(128, false, null);
  }, [activeDataset]);

  return (
    <div className="animate-fade">
      <ExplainPanel
        visible={explainMode}
        title={`Why We Evaluate Sequences of 10 Timesteps (${isUnsw ? 'UNSW-NB15' : 'NSL-KDD'})`}
        summary={isUnsw
          ? "Network flow records in UNSW-NB15 contain 45 raw features mapped into 194 continuous scaled and one-hot dimensions. Grouped into ordered 10-timestep sequences, the BiGRU extracts sequential traffic flow dynamics across 10 modern attack categories without synthetic fabrication."
          : "Isolated network packets do not tell the full story. A single TCP SYN packet looks identical to normal web surfing, but 1,000 SYN packets in 100 milliseconds indicates a SYN flood attack. Our model digests a sliding window of 10 consecutive connection states (122 preprocessed features each)."
        }
        takeaway={`Real model inference runs against genuine ${isUnsw ? 'UNSW_NB15_testing-set.csv' : 'KDDTest+.txt'} traffic, providing authentic predictions without fabrication.`}
      />

      {/* Model & Strategy Meta Card */}
      <div className="panel-card" style={{ marginBottom: '20px', background: 'var(--bg-surface)' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
          <div>
            <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', color: 'var(--text-dim)', letterSpacing: '0.05em' }}>
              Active Deployed Model
            </div>
            <div style={{ fontSize: '1.05rem', fontWeight: 700, color: '#fff', fontFamily: 'var(--font-mono)' }}>
              {isUnsw ? 'artifacts/global_model_unsw_nb15.pt' : 'artifacts/global_model.pt'}
            </div>
          </div>
          <div>
            <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', color: 'var(--text-dim)', letterSpacing: '0.05em' }}>
              Input Feature Dimension
            </div>
            <div style={{ fontSize: '0.85rem', color: '#e5e5eb', fontWeight: 600 }}>
              {isUnsw ? '194 Encoded Numerical Features' : '122 Encoded Numerical Features'} (T=10)
            </div>
          </div>
          <div>
            <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', color: 'var(--text-dim)', letterSpacing: '0.05em' }}>
              Supported Classes ({currentClasses.length})
            </div>
            <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
              {currentClasses.join(' • ')}
            </div>
          </div>
        </div>
      </div>

      {/* Class Selector Bar */}
      <div className="panel-card" style={{ marginBottom: '24px' }}>
        <div className="panel-card-header" style={{ marginBottom: '14px' }}>
          <div className="panel-card-title">
            <ShieldAlert size={18} />
            <span>Select Class to Test (Real {isUnsw ? 'UNSW-NB15' : 'NSL-KDD'} Sequences)</span>
          </div>
          <button
            className="btn-secondary"
            onClick={resetScores}
            style={{ fontSize: '0.75rem', padding: '4px 10px' }}
            title="Reset testing score counters"
          >
            <RotateCcw size={13} style={{ marginRight: '4px' }} />
            Reset Session Tally
          </button>
        </div>

        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '14px', flexWrap: 'wrap', gap: '8px' }}>
          <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)', margin: 0 }}>
            Select an attack category below to test authentic samples from that specific class on the untouched test partition:
          </p>
          <span className="badge badge-neutral" style={{ fontSize: '0.7rem' }}>
            Note: Counters below track samples tested in this session (distinct from official test-set performance)
          </span>
        </div>

        <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap', marginBottom: '20px' }}>
          {currentClasses.map((cls) => {
            const isSelected = selectedClassFilter === cls;
            const score = classScores[cls] || { correct: 0, total: 0 };
            const pct = score.total > 0 ? ((score.correct / score.total) * 100).toFixed(0) : '-';

            return (
              <button
                key={cls}
                onClick={() => fetchInference(null, false, cls)}
                disabled={loading}
                style={{
                  flex: '1 1 130px',
                  padding: '12px 14px',
                  background: isSelected ? '#ffffff' : 'var(--bg-surface)',
                  color: isSelected ? '#000000' : '#ffffff',
                  border: isSelected ? '1px solid #ffffff' : '1px solid var(--border-medium)',
                  borderRadius: 'var(--radius-sm)',
                  cursor: 'pointer',
                  textAlign: 'left',
                  transition: 'all 0.15s ease',
                  boxShadow: isSelected ? '0 0 12px rgba(255,255,255,0.2)' : 'none',
                }}
              >
                <div style={{ fontSize: '0.88rem', fontWeight: 700 }}>
                  Test {cls}
                </div>
                <div style={{ fontSize: '0.72rem', color: isSelected ? '#333' : 'var(--text-dim)', marginTop: '4px' }}>
                  Session tested: {score.correct}/{score.total} correct {score.total > 0 && `(${pct}%)`}
                </div>
              </button>
            );
          })}

          <button
            onClick={() => fetchInference(null, true, null)}
            disabled={loading}
            className="btn-secondary"
            style={{
              flex: '1 1 140px',
              padding: '12px 14px',
              textAlign: 'center',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              gap: '6px',
            }}
          >
            <Dices size={16} />
            Pick Random Sample
          </button>
        </div>

        {/* Index Slider */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '20px', paddingTop: '12px', borderTop: '1px solid var(--border-subtle)' }}>
          <div style={{ flex: 1 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '8px' }}>
              <span>Sequence Index: <strong style={{ color: '#fff', fontFamily: 'var(--font-mono)' }}>#{sampleIndex}</strong></span>
              <span>Test Window Range: 0 to {inferenceData?.maxIndex?.toLocaleString() || (isUnsw ? '82,322' : '22,534')}</span>
            </div>
            <input
              type="range"
              min="0"
              max={inferenceData?.maxIndex || (isUnsw ? 82322 : 22534)}
              value={sampleIndex}
              onChange={(e) => setSampleIndex(Number(e.target.value))}
              onMouseUp={() => fetchInference(sampleIndex, false, null)}
              onTouchEnd={() => fetchInference(sampleIndex, false, null)}
              style={{
                width: '100%',
                accentColor: '#ffffff',
                cursor: 'pointer',
              }}
            />
          </div>

          <button
            className="btn-secondary"
            onClick={() => fetchInference(sampleIndex, false, null)}
            disabled={loading}
          >
            Run #{sampleIndex}
          </button>
        </div>
      </div>

      {loading && !inferenceData ? (
        <div style={{ textAlign: 'center', padding: '60px', color: 'var(--text-muted)' }}>
          Running forward pass through Global BiGRU-Attention-Transformer...
        </div>
      ) : inferenceData ? (
        <div className="grid-2col">
          {/* Classification Verdict */}
          <div className="panel-card">
            <div className="panel-card-header">
              <div className="panel-card-title">
                <Activity size={18} />
                <span>Detection Verdict</span>
              </div>
              <span className={`badge ${inferenceData.isCorrect ? 'badge-valid' : 'badge-danger'}`}>
                {inferenceData.status || (inferenceData.isCorrect ? 'CORRECT PREDICTION ✓' : 'PREDICTION MISMATCH')}
              </span>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px', marginBottom: '24px' }}>
              <div style={{ padding: '16px', background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-medium)' }}>
                <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', color: 'var(--text-dim)', letterSpacing: '0.05em' }}>
                  Model Prediction
                </div>
                <div style={{ fontSize: '1.6rem', fontWeight: 800, color: '#ffffff', fontFamily: 'var(--font-mono)', marginTop: '4px' }}>
                  {inferenceData.predictedClass}
                </div>
              </div>

              <div style={{ padding: '16px', background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
                <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', color: 'var(--text-dim)', letterSpacing: '0.05em' }}>
                  Ground Truth Label
                </div>
                <div style={{ fontSize: '1.6rem', fontWeight: 800, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginTop: '4px' }}>
                  {inferenceData.actualClass}
                </div>
              </div>
            </div>

            {/* Confidence Gauge */}
            <div style={{ marginBottom: '24px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem', marginBottom: '8px' }}>
                <span style={{ color: 'var(--text-muted)', fontWeight: 500 }}>Prediction Confidence</span>
                <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 700, color: '#fff' }}>
                  {(inferenceData.confidence * 100).toFixed(1)}%
                </span>
              </div>
              <div className="progress-bar-container" style={{ height: '10px' }}>
                <div className="progress-bar-fill" style={{ width: `${inferenceData.confidence * 100}%` }}></div>
              </div>
            </div>

            {/* Probability Distribution */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', maxHeight: '380px', overflowY: 'auto', paddingRight: '4px' }}>
              <div style={{ fontSize: '0.78rem', textTransform: 'uppercase', color: 'var(--text-dim)', letterSpacing: '0.05em' }}>
                Class Probability Distribution
              </div>
              {Object.entries(inferenceData.probabilities || {}).map(([cls, prob]) => {
                const pct = (prob * 100).toFixed(1);
                const isWinner = cls === inferenceData.predictedClass;
                return (
                  <div key={cls}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginBottom: '4px' }}>
                      <span style={{ fontWeight: isWinner ? 700 : 500, color: isWinner ? '#fff' : 'var(--text-muted)' }}>
                        {cls} {isWinner && '★'}
                      </span>
                      <span style={{ fontFamily: 'var(--font-mono)', color: isWinner ? '#fff' : 'var(--text-dim)' }}>
                        {pct}%
                      </span>
                    </div>
                    <div className="progress-bar-container">
                      <div
                        className="progress-bar-fill"
                        style={{
                          width: `${pct}%`,
                          background: isWinner ? '#ffffff' : 'var(--border-medium)',
                        }}
                      ></div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Input Packet Connection Metadata */}
          <div className="panel-card">
            <div className="panel-card-header">
              <div className="panel-card-title">
                <Layers size={18} />
                <span>Connection Features (Window: {inferenceData.windowLength} Timesteps)</span>
              </div>
              <span className="badge badge-neutral">{isUnsw ? '194' : '122'} Encoded Features</span>
            </div>

            <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '14px' }}>
              Sample #{sampleIndex} connection telemetry extracted from the network flow:
            </p>

            <div className="feature-chip-grid">
              {isUnsw ? (
                <>
                  <div className="feature-chip">
                    <div className="feature-chip-key">Protocol</div>
                    <div className="feature-chip-val">{inferenceData.rawFeatures?.proto?.toUpperCase() || '-'}</div>
                  </div>
                  <div className="feature-chip">
                    <div className="feature-chip-key">Service</div>
                    <div className="feature-chip-val">{inferenceData.rawFeatures?.service || '-'}</div>
                  </div>
                  <div className="feature-chip">
                    <div className="feature-chip-key">State</div>
                    <div className="feature-chip-val">{inferenceData.rawFeatures?.state || '-'}</div>
                  </div>
                  <div className="feature-chip">
                    <div className="feature-chip-key">Duration</div>
                    <div className="feature-chip-val">{inferenceData.rawFeatures?.dur}s</div>
                  </div>
                  <div className="feature-chip">
                    <div className="feature-chip-key">Src Bytes</div>
                    <div className="feature-chip-val">{inferenceData.rawFeatures?.sbytes?.toLocaleString()} B</div>
                  </div>
                  <div className="feature-chip">
                    <div className="feature-chip-key">Dst Bytes</div>
                    <div className="feature-chip-val">{inferenceData.rawFeatures?.dbytes?.toLocaleString()} B</div>
                  </div>
                  <div className="feature-chip">
                    <div className="feature-chip-key">Flow Rate</div>
                    <div className="feature-chip-val">{inferenceData.rawFeatures?.rate} pkts/s</div>
                  </div>
                  <div className="feature-chip">
                    <div className="feature-chip-key">Src TTL</div>
                    <div className="feature-chip-val">{inferenceData.rawFeatures?.sttl}</div>
                  </div>
                  <div className="feature-chip">
                    <div className="feature-chip-key">Dst TTL</div>
                    <div className="feature-chip-val">{inferenceData.rawFeatures?.dttl}</div>
                  </div>
                  <div className="feature-chip">
                    <div className="feature-chip-key">Src Loss</div>
                    <div className="feature-chip-val">{inferenceData.rawFeatures?.sloss}</div>
                  </div>
                </>
              ) : (
                <>
                  <div className="feature-chip">
                    <div className="feature-chip-key">Protocol</div>
                    <div className="feature-chip-val">{inferenceData.rawFeatures?.protocol?.toUpperCase()}</div>
                  </div>
                  <div className="feature-chip">
                    <div className="feature-chip-key">Service</div>
                    <div className="feature-chip-val">{inferenceData.rawFeatures?.service}</div>
                  </div>
                  <div className="feature-chip">
                    <div className="feature-chip-key">TCP Flag</div>
                    <div className="feature-chip-val">{inferenceData.rawFeatures?.flag}</div>
                  </div>
                  <div className="feature-chip">
                    <div className="feature-chip-key">Duration</div>
                    <div className="feature-chip-val">{inferenceData.rawFeatures?.duration}s</div>
                  </div>
                  <div className="feature-chip">
                    <div className="feature-chip-key">Source Bytes</div>
                    <div className="feature-chip-val">{inferenceData.rawFeatures?.srcBytes?.toLocaleString()} B</div>
                  </div>
                  <div className="feature-chip">
                    <div className="feature-chip-key">Dest Bytes</div>
                    <div className="feature-chip-val">{inferenceData.rawFeatures?.dstBytes?.toLocaleString()} B</div>
                  </div>
                  <div className="feature-chip">
                    <div className="feature-chip-key">Syn Error Rate</div>
                    <div className="feature-chip-val">{(inferenceData.rawFeatures?.serrorRate * 100).toFixed(0)}%</div>
                  </div>
                  <div className="feature-chip">
                    <div className="feature-chip-key">Same Srv Rate</div>
                    <div className="feature-chip-val">{(inferenceData.rawFeatures?.sameSrvRate * 100).toFixed(0)}%</div>
                  </div>
                  <div className="feature-chip">
                    <div className="feature-chip-key">Diff Srv Rate</div>
                    <div className="feature-chip-val">{(inferenceData.rawFeatures?.diffSrvRate * 100).toFixed(0)}%</div>
                  </div>
                  <div className="feature-chip">
                    <div className="feature-chip-key">Dest Host Count</div>
                    <div className="feature-chip-val">{inferenceData.rawFeatures?.dstHostCount}</div>
                  </div>
                </>
              )}
            </div>

            {/* Class Performance Benchmark Card */}
            <div style={{ marginTop: '20px', padding: '16px', background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '10px' }}>
                <BarChart2 size={16} />
                <span style={{ fontSize: '0.82rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                  Official Test-Set Benchmark on {isUnsw ? 'UNSW-NB15 (81,040 Sequences)' : 'KDDTest+ (22,535 Sequences)'}
                </span>
              </div>
              <table style={{ width: '100%', fontSize: '0.78rem', borderCollapse: 'collapse', textAlign: 'left' }}>
                <thead>
                  <tr style={{ color: 'var(--text-dim)', borderBottom: '1px solid var(--border-subtle)' }}>
                    <th style={{ padding: '6px 4px' }}>Class</th>
                    <th style={{ padding: '6px 4px' }}>Precision</th>
                    <th style={{ padding: '6px 4px' }}>Recall</th>
                    <th style={{ padding: '6px 4px' }}>F1-Score</th>
                  </tr>
                </thead>
                <tbody>
                  {isUnsw ? (
                    <>
                      <tr style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                        <td style={{ padding: '6px 4px', fontWeight: 600 }}>Normal</td>
                        <td style={{ padding: '6px 4px' }}>98.9%</td>
                        <td style={{ padding: '6px 4px' }}>61.8%</td>
                        <td style={{ padding: '6px 4px', color: '#4ade80' }}>76.1%</td>
                      </tr>
                      <tr style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                        <td style={{ padding: '6px 4px', fontWeight: 600 }}>Generic</td>
                        <td style={{ padding: '6px 4px', color: '#4ade80' }}>97.3%</td>
                        <td style={{ padding: '6px 4px', color: '#4ade80' }}>63.9%</td>
                        <td style={{ padding: '6px 4px', fontWeight: 700, color: '#4ade80' }}>77.1%</td>
                      </tr>
                      <tr style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                        <td style={{ padding: '6px 4px', fontWeight: 600 }}>Exploits</td>
                        <td style={{ padding: '6px 4px', color: '#4ade80' }}>80.3%</td>
                        <td style={{ padding: '6px 4px' }}>52.8%</td>
                        <td style={{ padding: '6px 4px', fontWeight: 700, color: '#4ade80' }}>63.7%</td>
                      </tr>
                      <tr style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                        <td style={{ padding: '6px 4px', fontWeight: 600 }}>Fuzzers</td>
                        <td style={{ padding: '6px 4px' }}>27.5%</td>
                        <td style={{ padding: '6px 4px', color: '#4ade80' }}>72.6%</td>
                        <td style={{ padding: '6px 4px', fontWeight: 700, color: '#4ade80' }}>39.9%</td>
                      </tr>
                      <tr style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                        <td style={{ padding: '6px 4px', fontWeight: 600 }}>Reconnaissance</td>
                        <td style={{ padding: '6px 4px' }}>33.5%</td>
                        <td style={{ padding: '6px 4px' }}>56.5%</td>
                        <td style={{ padding: '6px 4px', color: '#4ade80' }}>42.0%</td>
                      </tr>
                      <tr style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                        <td style={{ padding: '6px 4px', fontWeight: 600 }}>DoS</td>
                        <td style={{ padding: '6px 4px' }}>21.6%</td>
                        <td style={{ padding: '6px 4px', color: '#4ade80' }}>89.3%</td>
                        <td style={{ padding: '6px 4px' }}>34.8%</td>
                      </tr>
                      <tr style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                        <td style={{ padding: '6px 4px', fontWeight: 600, color: '#4ade80' }}>Backdoor</td>
                        <td style={{ padding: '6px 4px' }}>-</td>
                        <td style={{ padding: '6px 4px', color: '#4ade80' }}>64.3% (Oversampled)</td>
                        <td style={{ padding: '6px 4px' }}>1.1%</td>
                      </tr>
                      <tr>
                        <td style={{ padding: '6px 4px', fontWeight: 600, color: 'var(--text-muted)' }}>Analysis / Shellcode</td>
                        <td style={{ padding: '6px 4px', color: 'var(--text-muted)' }}>-</td>
                        <td style={{ padding: '6px 4px', color: 'var(--text-muted)' }}>-</td>
                        <td style={{ padding: '6px 4px', color: 'var(--text-muted)' }}>0.0% (Rare Session Burst)</td>
                      </tr>
                    </>
                  ) : (
                    <>
                      <tr style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                        <td style={{ padding: '6px 4px', fontWeight: 600 }}>Normal</td>
                        <td style={{ padding: '6px 4px' }}>68.2%</td>
                        <td style={{ padding: '6px 4px' }}>91.5%</td>
                        <td style={{ padding: '6px 4px' }}>78.2%</td>
                      </tr>
                      <tr style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                        <td style={{ padding: '6px 4px', fontWeight: 600 }}>DoS</td>
                        <td style={{ padding: '6px 4px' }}>90.8%</td>
                        <td style={{ padding: '6px 4px' }}>82.0%</td>
                        <td style={{ padding: '6px 4px' }}>86.1%</td>
                      </tr>
                      <tr style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                        <td style={{ padding: '6px 4px', fontWeight: 600 }}>Probe</td>
                        <td style={{ padding: '6px 4px' }}>82.0%</td>
                        <td style={{ padding: '6px 4px' }}>79.8%</td>
                        <td style={{ padding: '6px 4px' }}>80.9%</td>
                      </tr>
                      <tr style={{ borderBottom: '1px solid var(--border-subtle)', background: 'rgba(255,255,255,0.04)' }}>
                        <td style={{ padding: '6px 4px', fontWeight: 700, color: '#fff' }}>R2L (Minority)</td>
                        <td style={{ padding: '6px 4px', color: '#fff' }}>88.6%</td>
                        <td style={{ padding: '6px 4px', color: '#fff' }}>10.5%</td>
                        <td style={{ padding: '6px 4px', fontWeight: 700, color: '#fff' }}>18.8%</td>
                      </tr>
                      <tr style={{ background: 'rgba(255,255,255,0.04)' }}>
                        <td style={{ padding: '6px 4px', fontWeight: 700, color: '#fff' }}>U2R (Extreme)</td>
                        <td style={{ padding: '6px 4px', color: '#fff' }}>32.2%</td>
                        <td style={{ padding: '6px 4px', color: '#fff' }}>41.8%</td>
                        <td style={{ padding: '6px 4px', fontWeight: 700, color: '#fff' }}>36.4%</td>
                      </tr>
                    </>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
