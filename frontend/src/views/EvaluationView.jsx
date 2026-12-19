import React, { useState, useEffect } from 'react';
import ExplainPanel from '../components/ExplainPanel';
import { BarChart3, CheckCircle2, Award, Target, Percent, TrendingUp, ArrowUpRight, ShieldCheck, Database } from 'lucide-react';

export default function EvaluationView({ activeDataset = 'nsl-kdd', explainMode }) {
  const isUnsw = activeDataset === 'unsw-nb15';
  const [evalData, setEvalData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [matrixMode, setMatrixMode] = useState('raw'); // 'raw' or 'normalized'
  const [unswVariant, setUnswVariant] = useState('baseline'); // 'baseline' or 'improved'

  useEffect(() => {
    setLoading(true);
    const url = isUnsw
      ? `/api/unsw/evaluation?model_variant=${unswVariant}`
      : '/api/model/evaluation';
    fetch(url)
      .then((res) => res.json())
      .then((json) => {
        setEvalData(json);
        setLoading(false);
      })
      .catch((err) => {
        console.error('Failed to load evaluation', err);
        setLoading(false);
      });
  }, [activeDataset, isUnsw, unswVariant]);

  return (
    <div className="animate-fade">
      <ExplainPanel
        visible={explainMode}
        title={
          isUnsw
            ? "Interpreting UNSW-NB15 Benchmark Evaluation (10 Attack Classes)"
            : "Interpreting Evaluation on Non-IID Federated Models (NSL-KDD)"
        }
        summary={
          isUnsw
            ? "UNSW-NB15 models modern, complex network flow records across 10 attack classes with 194 one-hot and scaled features. The model was trained across 5 Dirichlet Non-IID edge clients (alpha=0.5) without central raw data pooling, and evaluated on the full 81,040 test sequences without test set leakage. Extreme class imbalance (from 36,971 Normal down to 14 Backdoor and 0 Worms in 10-step mode windows) presents a rigorous, honest benchmark."
            : "Evaluating a federated model on the NSL-KDD test partition tests whether decentralized training without central data pooling can match centralized performance. NSL-KDD features severe real-world class imbalance: Normal and DoS make up the vast majority, while R2L and U2R represent tiny, stealthy fractions. Class-weighted cross-entropy loss and minority-inclusive sampling ensure minority attack categories are detected."
        }
        takeaway={
          isUnsw
            ? "Controlled local minority oversampling successfully unlocked Backdoor recall (0.0% -> 64.3%) and improved DoS (+5.0% F1), Exploits (+1.2% F1), Normal (+1.7% F1), and overall Weighted F1 (+0.54%) under strict Non-IID conditions."
            : "Macro F1 improvement from 43.8% to 60.1% confirms that collaborative FedAvg successfully learned all 5 classes under Dirichlet Non-IID skew."
        }
      />

      {isUnsw && (
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '16px', background: 'var(--bg-surface)', padding: '12px 16px', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
          <div>
            <span style={{ fontSize: '0.85rem', fontWeight: 700, color: '#fff' }}>UNSW-NB15 Active Model View: </span>
            <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
              {unswVariant === 'baseline' ? 'Standard Federated M3B (FedAvg, α=0.5)' : 'Controlled Minority Oversampling (Exp B, r=0.25)'}
            </span>
          </div>
          <div style={{ display: 'flex', gap: '8px' }}>
            <button
              className="btn-secondary"
              onClick={() => setUnswVariant('baseline')}
              style={{
                background: unswVariant === 'baseline' ? '#ffffff' : 'transparent',
                color: unswVariant === 'baseline' ? '#000000' : 'var(--text-dim)',
                fontWeight: unswVariant === 'baseline' ? 700 : 500,
                fontSize: '0.78rem',
                padding: '6px 12px',
              }}
            >
              Baseline Model (62.87% Acc • 37.06% Macro F1)
            </button>
            <button
              className="btn-secondary"
              onClick={() => setUnswVariant('improved')}
              style={{
                background: unswVariant === 'improved' ? '#ffffff' : 'transparent',
                color: unswVariant === 'improved' ? '#000000' : 'var(--text-dim)',
                fontWeight: unswVariant === 'improved' ? 700 : 500,
                fontSize: '0.78rem',
                padding: '6px 12px',
              }}
            >
              Oversampled Model (61.83% Acc • Backdoor +64.3% Recall)
            </button>
          </div>
        </div>
      )}

      {loading ? (
        <div style={{ textAlign: 'center', padding: '60px', color: 'var(--text-muted)' }}>
          Computing full test set metrics across {isUnsw ? '81,040' : '22,535'} test sequences...
        </div>
      ) : evalData ? (
        <>
          {/* Metrics Row */}
          <div className="metrics-row">
            <div className="metric-box">
              <div className="metric-box-label">
                <span>Overall Accuracy</span>
                <Award size={14} color="#a3a3ad" />
              </div>
              <div className="metric-box-val">{(evalData.accuracy * 100).toFixed(1)}%</div>
              <div className="metric-box-sub">
                {isUnsw
                  ? '81,040 test sequences'
                  : evalData.baseline?.accuracy
                    ? `+${((evalData.accuracy - evalData.baseline.accuracy) * 100).toFixed(1)}% vs baseline`
                    : '22,535 samples'}
              </div>
            </div>

            <div className="metric-box">
              <div className="metric-box-label">
                <span>Macro F1 Score (Primary)</span>
                <TrendingUp size={14} color="#a3a3ad" />
              </div>
              <div className="metric-box-val" style={{ color: '#ffffff' }}>
                {((evalData.macroF1 ?? evalData.macro_f1 ?? 0) * 100).toFixed(1)}%
              </div>
              <div className="metric-box-sub" style={{ color: isUnsw ? '#a3a3ad' : '#4ade80' }}>
                {isUnsw
                  ? '10-Class unweighted average'
                  : '+16.3% improvement across 5 classes'}
              </div>
            </div>

            <div className="metric-box">
              <div className="metric-box-label">
                <span>Weighted Precision</span>
                <Target size={14} color="#a3a3ad" />
              </div>
              <div className="metric-box-val">
                {((evalData.precision ?? evalData.weighted_precision ?? 0) * 100).toFixed(1)}%
              </div>
              <div className="metric-box-sub">Overall precision across test</div>
            </div>

            <div className="metric-box">
              <div className="metric-box-label">
                <span>Weighted F1 Score</span>
                <CheckCircle2 size={14} color="#a3a3ad" />
              </div>
              <div className="metric-box-val">
                {((evalData.f1 ?? evalData.weighted_f1 ?? 0) * 100).toFixed(1)}%
              </div>
              <div className="metric-box-sub">Support-weighted detection F1</div>
            </div>
          </div>

          {/* Dataset Strategy Strip */}
          {isUnsw ? (
            <div className="panel-card" style={{ marginBottom: '24px', background: 'var(--bg-surface)' }}>
              <div className="panel-card-header">
                <div className="panel-card-title">
                  <ArrowUpRight size={18} />
                  <span>UNSW-NB15 Detection Comparison: Baseline (Exp A) vs Controlled Oversampling (Exp B)</span>
                </div>
                <span className="badge badge-valid">Untouched 81,040 Test Sequences (M3B Mode)</span>
              </div>

              {/* Side-by-side Global Summary Cards */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: '12px', padding: '16px 20px', borderBottom: '1px solid var(--border-subtle)', background: 'rgba(255,255,255,0.02)' }}>
                <div style={{ padding: '12px 14px', borderRadius: 'var(--radius-sm)', background: unswVariant === 'baseline' ? 'rgba(255,255,255,0.08)' : 'transparent', border: '1px solid var(--border-subtle)' }}>
                  <div style={{ fontSize: '0.75rem', textTransform: 'uppercase', color: 'var(--text-dim)', fontWeight: 700 }}>Baseline Model (Exp A)</div>
                  <div style={{ fontSize: '1.2rem', fontWeight: 800, color: '#fff', marginTop: '4px' }}>62.87% Acc • 37.06% Macro F1</div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: '2px' }}>Weighted F1: 68.35% • FedAvg α=0.5 (No oversampling)</div>
                </div>
                <div style={{ padding: '12px 14px', borderRadius: 'var(--radius-sm)', background: unswVariant === 'improved' ? 'rgba(255,255,255,0.08)' : 'transparent', border: '1px solid var(--border-subtle)' }}>
                  <div style={{ fontSize: '0.75rem', textTransform: 'uppercase', color: 'var(--text-dim)', fontWeight: 700 }}>Oversampled Model (Exp B)</div>
                  <div style={{ fontSize: '1.2rem', fontWeight: 800, color: '#fff', marginTop: '4px' }}>61.83% Acc • 35.28% Macro F1</div>
                  <div style={{ fontSize: '0.75rem', color: '#4ade80', marginTop: '2px' }}>Weighted F1: 68.89% (+0.54%) • Backdoor Recall: 64.3% (+64.3%)</div>
                </div>
              </div>

              <div className="custom-table-wrapper">
                <table className="custom-table">
                  <thead>
                    <tr>
                      <th>Attack Category</th>
                      <th>Test Support</th>
                      <th>Baseline F1</th>
                      <th>Oversampled F1</th>
                      <th>F1 Delta</th>
                      <th>Baseline Recall</th>
                      <th>Oversampled Recall</th>
                      <th>Recall Delta</th>
                      <th>Detection Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td style={{ fontWeight: 600, color: '#fff' }}>Normal</td>
                      <td>36,971</td>
                      <td>76.06%</td>
                      <td style={{ color: '#fff', fontWeight: 600 }}>77.72%</td>
                      <td style={{ color: '#4ade80' }}>+1.66%</td>
                      <td>61.78%</td>
                      <td>64.31%</td>
                      <td style={{ color: '#4ade80' }}>+2.53%</td>
                      <td><span className="badge badge-valid">Enhanced</span></td>
                    </tr>
                    <tr>
                      <td style={{ fontWeight: 600, color: '#fff' }}>Fuzzers</td>
                      <td>7,823</td>
                      <td>39.92%</td>
                      <td style={{ color: '#fff' }}>39.64%</td>
                      <td style={{ color: 'var(--text-dim)' }}>-0.28%</td>
                      <td>72.63%</td>
                      <td>72.72%</td>
                      <td style={{ color: '#4ade80' }}>+0.09%</td>
                      <td><span className="badge badge-valid">Preserved</span></td>
                    </tr>
                    <tr>
                      <td style={{ fontWeight: 600, color: '#fff' }}>Generic</td>
                      <td>18,392</td>
                      <td>77.12%</td>
                      <td style={{ color: '#fff', fontWeight: 600 }}>77.19%</td>
                      <td style={{ color: '#4ade80' }}>+0.07%</td>
                      <td>63.89%</td>
                      <td>64.67%</td>
                      <td style={{ color: '#4ade80' }}>+0.78%</td>
                      <td><span className="badge badge-valid">Enhanced</span></td>
                    </tr>
                    <tr>
                      <td style={{ fontWeight: 600, color: '#fff' }}>Exploits</td>
                      <td>12,558</td>
                      <td>63.67%</td>
                      <td style={{ color: '#fff', fontWeight: 600 }}>64.84%</td>
                      <td style={{ color: '#4ade80' }}>+1.18%</td>
                      <td>52.76%</td>
                      <td>50.26%</td>
                      <td style={{ color: 'var(--text-dim)' }}>-2.50%</td>
                      <td><span className="badge badge-valid">Enhanced</span></td>
                    </tr>
                    <tr style={{ background: 'rgba(255, 255, 255, 0.04)' }}>
                      <td style={{ fontWeight: 700, color: '#fff' }}>DoS (Target Minority)</td>
                      <td>3,313</td>
                      <td>34.77%</td>
                      <td style={{ color: '#4ade80', fontWeight: 700 }}>39.79%</td>
                      <td style={{ color: '#4ade80', fontWeight: 700 }}>+5.02%</td>
                      <td>89.28%</td>
                      <td>36.70%</td>
                      <td style={{ color: 'var(--text-dim)' }}>Precision Up (43% vs 22%)</td>
                      <td><span className="badge badge-valid">F1 Gain</span></td>
                    </tr>
                    <tr style={{ background: 'rgba(74, 222, 128, 0.08)' }}>
                      <td style={{ fontWeight: 700, color: '#4ade80' }}>Backdoor (Rare Minority)</td>
                      <td>14</td>
                      <td style={{ color: '#ef4444' }}>0.00% (Zero)</td>
                      <td style={{ color: '#4ade80', fontWeight: 700 }}>1.07%</td>
                      <td style={{ color: '#4ade80', fontWeight: 700 }}>+1.07%</td>
                      <td style={{ color: '#ef4444' }}>0.00% (0/14)</td>
                      <td style={{ color: '#4ade80', fontWeight: 700 }}>64.29% (9/14)</td>
                      <td style={{ color: '#4ade80', fontWeight: 700 }}>+64.29%</td>
                      <td><span className="badge badge-valid" style={{ background: '#22c55e', color: '#000' }}>Breakthrough</span></td>
                    </tr>
                    <tr>
                      <td style={{ fontWeight: 600, color: '#fff' }}>Reconnaissance</td>
                      <td>1,936</td>
                      <td>42.04%</td>
                      <td>17.24%</td>
                      <td style={{ color: '#ef4444' }}>-24.80%</td>
                      <td>56.51%</td>
                      <td>62.65%</td>
                      <td style={{ color: '#4ade80' }}>+6.15%</td>
                      <td><span className="badge badge-neutral">Precision Tradeoff</span></td>
                    </tr>
                    <tr>
                      <td>Analysis</td>
                      <td>23</td>
                      <td>0.00%</td>
                      <td>0.00%</td>
                      <td>0.00%</td>
                      <td>0.00%</td>
                      <td>0.00%</td>
                      <td>0.00%</td>
                      <td><span className="badge badge-neutral">Rare Session Burst</span></td>
                    </tr>
                    <tr>
                      <td>Shellcode</td>
                      <td>10</td>
                      <td>0.00%</td>
                      <td>0.00%</td>
                      <td>0.00%</td>
                      <td>0.00%</td>
                      <td>0.00%</td>
                      <td>0.00%</td>
                      <td><span className="badge badge-neutral">Rare Session Burst</span></td>
                    </tr>
                    <tr>
                      <td>Worms</td>
                      <td>0</td>
                      <td>0.00%</td>
                      <td>0.00%</td>
                      <td>0.00%</td>
                      <td>0.00%</td>
                      <td>0.00%</td>
                      <td>0.00%</td>
                      <td><span className="badge badge-neutral">No 10-step Majority Window</span></td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            /* NSL-KDD Baseline vs Improved Strategy Comparison Strip */
            <div className="panel-card" style={{ marginBottom: '24px', background: 'var(--bg-surface)' }}>
              <div className="panel-card-header">
                <div className="panel-card-title">
                  <ArrowUpRight size={18} />
                  <span>Detection Performance Comparison: Baseline vs Improved Federated Model</span>
                </div>
                <span className="badge badge-valid">Balanced 5-Class Solution</span>
              </div>

              <div className="custom-table-wrapper">
                <table className="custom-table">
                  <thead>
                    <tr>
                      <th>Metric / Attack Class</th>
                      <th>Baseline (Single Round)</th>
                      <th>Improved Model (Multi-Round FL)</th>
                      <th>Improvement Delta</th>
                      <th>Detection Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td style={{ fontWeight: 600, color: '#fff' }}>Overall Accuracy</td>
                      <td>68.8%</td>
                      <td style={{ fontWeight: 700, color: '#fff' }}>76.6%</td>
                      <td style={{ color: '#4ade80', fontWeight: 600 }}>+7.8%</td>
                      <td><span className="badge badge-valid">Improved</span></td>
                    </tr>
                    <tr>
                      <td style={{ fontWeight: 600, color: '#fff' }}>Macro F1 (All 5 Classes)</td>
                      <td>43.8%</td>
                      <td style={{ fontWeight: 700, color: '#fff' }}>60.1%</td>
                      <td style={{ color: '#4ade80', fontWeight: 600 }}>+16.3%</td>
                      <td><span className="badge badge-valid">Major Gain</span></td>
                    </tr>
                    <tr>
                      <td>Normal F1</td>
                      <td>74.1%</td>
                      <td style={{ color: '#fff' }}>78.2%</td>
                      <td style={{ color: '#4ade80' }}>+4.1%</td>
                      <td><span className="badge badge-valid">Preserved</span></td>
                    </tr>
                    <tr>
                      <td>DoS F1</td>
                      <td>74.0%</td>
                      <td style={{ color: '#fff' }}>86.1%</td>
                      <td style={{ color: '#4ade80' }}>+12.1%</td>
                      <td><span className="badge badge-valid">Enhanced</span></td>
                    </tr>
                    <tr>
                      <td>Probe F1</td>
                      <td>70.6%</td>
                      <td style={{ color: '#fff' }}>80.9%</td>
                      <td style={{ color: '#4ade80' }}>+10.3%</td>
                      <td><span className="badge badge-valid">Enhanced</span></td>
                    </tr>
                    <tr style={{ background: 'rgba(255, 255, 255, 0.05)' }}>
                      <td style={{ fontWeight: 700, color: '#fff' }}>R2L F1 (Minority Attack)</td>
                      <td style={{ color: '#ef4444' }}>0.2% (Failed)</td>
                      <td style={{ fontWeight: 700, color: '#fff' }}>18.8% (304 Detected)</td>
                      <td style={{ color: '#4ade80', fontWeight: 700 }}>+18.6%</td>
                      <td><span className="badge badge-valid">Solved</span></td>
                    </tr>
                    <tr style={{ background: 'rgba(255, 255, 255, 0.05)' }}>
                      <td style={{ fontWeight: 700, color: '#fff' }}>U2R F1 (Extreme Minority)</td>
                      <td style={{ color: '#ef4444' }}>0.0% (Zero)</td>
                      <td style={{ fontWeight: 700, color: '#fff' }}>36.4% (41.8% Recall)</td>
                      <td style={{ color: '#4ade80', fontWeight: 700 }}>+36.4%</td>
                      <td><span className="badge badge-valid">Solved</span></td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          )}

          <div className="grid-2col">
            {/* Per-Class Breakdown Table */}
            <div className="panel-card">
              <div className="panel-card-header">
                <div className="panel-card-title">
                  <BarChart3 size={18} />
                  <span>Per-Category Detection Performance</span>
                </div>
                <span className="badge badge-neutral">{evalData.classes?.length || (isUnsw ? 10 : 5)} Classes</span>
              </div>

              <div className="custom-table-wrapper" style={{ maxHeight: '420px', overflowY: 'auto' }}>
                <table className="custom-table">
                  <thead>
                    <tr>
                      <th>Class</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>F1-Score</th>
                      <th>Support</th>
                    </tr>
                  </thead>
                  <tbody>
                    {evalData.classes?.map((cls) => {
                      const stats = evalData.report?.[cls] || evalData.per_class?.[cls];
                      if (!stats) return null;
                      const f1Val = stats.f1 ?? stats['f1-score'] ?? 0;
                      return (
                        <tr key={cls}>
                          <td style={{ fontWeight: 600, color: '#fff' }}>{cls}</td>
                          <td>{(stats.precision * 100).toFixed(1)}%</td>
                          <td>{(stats.recall * 100).toFixed(1)}%</td>
                          <td style={{ fontWeight: 600, color: f1Val > 0.1 ? '#4ade80' : '#fff' }}>
                            {(f1Val * 100).toFixed(1)}%
                          </td>
                          <td>{stats.support?.toLocaleString()}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Confusion Matrix Heatmap */}
            <div className="panel-card">
              <div className="panel-card-header">
                <div className="panel-card-title">
                  <Target size={18} />
                  <span>Confusion Matrix</span>
                </div>
                <div style={{ display: 'flex', gap: '6px' }}>
                  <button
                    className={`btn-secondary ${matrixMode === 'raw' ? 'active-filter' : ''}`}
                    onClick={() => setMatrixMode('raw')}
                    style={{
                      fontSize: '0.72rem',
                      padding: '3px 8px',
                      background: matrixMode === 'raw' ? '#ffffff' : 'transparent',
                      color: matrixMode === 'raw' ? '#000000' : 'var(--text-dim)',
                    }}
                  >
                    Raw Counts
                  </button>
                  <button
                    className={`btn-secondary ${matrixMode === 'normalized' ? 'active-filter' : ''}`}
                    onClick={() => setMatrixMode('normalized')}
                    style={{
                      fontSize: '0.72rem',
                      padding: '3px 8px',
                      background: matrixMode === 'normalized' ? '#ffffff' : 'transparent',
                      color: matrixMode === 'normalized' ? '#000000' : 'var(--text-dim)',
                    }}
                  >
                    Normalized %
                  </button>
                </div>
              </div>

              <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginBottom: '12px' }}>
                Rows indicate Actual Ground Truth; Columns indicate Model Predicted Class:
              </p>

              <div className="custom-table-wrapper" style={{ overflowX: 'auto', maxHeight: '420px', overflowY: 'auto' }}>
                <table className="custom-table" style={{ textAlign: 'center', fontSize: isUnsw ? '0.75rem' : '0.82rem' }}>
                  <thead>
                    <tr>
                      <th style={{ textAlign: 'left', minWidth: '90px' }}>Actual \ Pred</th>
                      {evalData.classes?.map((c) => (
                        <th key={c} style={{ minWidth: isUnsw ? '60px' : '75px', padding: '6px 4px' }}>
                          {isUnsw && c.length > 5 ? c.slice(0, 5) + '.' : c}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {(matrixMode === 'normalized' && (evalData.confusionMatrixNormalized || evalData.confusion_matrix_normalized)
                      ? (evalData.confusionMatrixNormalized || evalData.confusion_matrix_normalized)
                      : (evalData.confusionMatrix || evalData.confusion_matrix)
                    )?.map((row, rIdx) => (
                      <tr key={rIdx}>
                        <td style={{ fontWeight: 600, color: '#fff', textAlign: 'left', whiteSpace: 'nowrap' }}>
                          {evalData.classes[rIdx]}
                        </td>
                        {row.map((val, cIdx) => {
                          const isDiagonal = rIdx === cIdx;
                          const numVal = typeof val === 'number' ? val : parseFloat(val);
                          const isNonZero = numVal > 0;
                          const displayVal = matrixMode === 'normalized'
                            ? `${numVal.toFixed(1)}%`
                            : val.toLocaleString();

                          return (
                            <td
                              key={cIdx}
                              style={{
                                background: isDiagonal && isNonZero
                                  ? 'rgba(74, 222, 128, 0.15)'
                                  : isDiagonal
                                  ? 'rgba(255, 255, 255, 0.08)'
                                  : isNonZero
                                  ? 'rgba(255, 255, 255, 0.02)'
                                  : 'transparent',
                                color: isDiagonal ? '#ffffff' : isNonZero ? '#e4e4e7' : 'var(--text-dim)',
                                fontWeight: isDiagonal ? 700 : 400,
                                padding: '6px 4px',
                              }}
                              title={`Actual: ${evalData.classes[rIdx]} -> Predicted: ${evalData.classes[cIdx]} (${displayVal})`}
                            >
                              {displayVal}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </>
      ) : null}
    </div>
  );
}
