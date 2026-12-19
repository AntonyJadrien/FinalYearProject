import React from 'react';
import {
  LayoutDashboard,
  Users,
  ShieldCheck,
  PlayCircle,
  Radio,
  Cpu,
  BarChart3,
  BookOpen
} from 'lucide-react';

export default function Navigation({ activeTab, setActiveTab, activeDataset, setActiveDataset, status }) {
  const navItems = [
    { id: 'overview', label: 'System Overview', icon: LayoutDashboard },
    { id: 'federated', label: 'Federated Learning', icon: Users },
    { id: 'zkp', label: 'ZKP Cryptographic Verification', icon: ShieldCheck },
    { id: 'inference', label: 'IDS Model Inference Demo', icon: PlayCircle },
    { id: 'live', label: 'Live Traffic Monitor', icon: Radio },
    { id: 'architecture', label: 'Neural Architecture', icon: Cpu },
    { id: 'evaluation', label: 'Benchmarks & Evaluation', icon: BarChart3 },
    { id: 'guide', label: 'Demo Guide & Defense Cheatsheet', icon: BookOpen },
  ];

  return (
    <aside className="sidebar">
      <div className="sidebar-header">
        <div className="brand-badge">
          <div className="brand-icon">◆</div>
          <div className="brand-info">
            <h1>FEDERATED NIDS</h1>
            <p>ZKP-Verified IDS Engine</p>
          </div>
        </div>
      </div>

      {/* Dataset Selection Switcher */}
      <div style={{ padding: '0 16px 12px 16px' }}>
        <div style={{ fontSize: '0.68rem', color: '#71717e', textTransform: 'uppercase', letterSpacing: '0.06em', marginBottom: '6px', fontWeight: 600 }}>
          Benchmark Dataset
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '4px', background: 'rgba(255,255,255,0.04)', padding: '3px', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.08)' }}>
          <button
            type="button"
            onClick={() => setActiveDataset('nsl-kdd')}
            style={{
              padding: '6px 4px',
              fontSize: '0.72rem',
              fontWeight: activeDataset === 'nsl-kdd' ? 700 : 500,
              borderRadius: '6px',
              border: activeDataset === 'nsl-kdd' ? '1px solid rgba(255,255,255,0.2)' : '1px solid transparent',
              cursor: 'pointer',
              background: activeDataset === 'nsl-kdd' ? 'rgba(255,255,255,0.12)' : 'transparent',
              color: activeDataset === 'nsl-kdd' ? '#ffffff' : '#888894',
              transition: 'all 0.15s ease',
              textAlign: 'center',
            }}
          >
            NSL-KDD
          </button>
          <button
            type="button"
            onClick={() => setActiveDataset('unsw-nb15')}
            style={{
              padding: '6px 4px',
              fontSize: '0.72rem',
              fontWeight: activeDataset === 'unsw-nb15' ? 700 : 500,
              borderRadius: '6px',
              border: activeDataset === 'unsw-nb15' ? '1px solid rgba(255,255,255,0.2)' : '1px solid transparent',
              cursor: 'pointer',
              background: activeDataset === 'unsw-nb15' ? 'rgba(255,255,255,0.12)' : 'transparent',
              color: activeDataset === 'unsw-nb15' ? '#ffffff' : '#888894',
              transition: 'all 0.15s ease',
              textAlign: 'center',
            }}
          >
            UNSW-NB15
          </button>
        </div>
      </div>

      <nav className="sidebar-nav">
        <div className="nav-section-title">Navigation Hub</div>
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              className={`nav-item ${isActive ? 'active' : ''}`}
              onClick={() => setActiveTab(item.id)}
            >
              <Icon size={16} />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="sidebar-footer">
        <div className="system-status-indicator">
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <span className="status-dot"></span>
            <span style={{ fontWeight: 600, color: '#fcfcfc' }}>
              {status?.status === 'online' ? 'System Operational' : 'Connecting...'}
            </span>
          </div>
          <span style={{ color: '#71717e', fontFamily: 'var(--font-mono)', fontSize: '0.7rem' }}>
            v2.0
          </span>
        </div>
      </div>
    </aside>
  );
}
