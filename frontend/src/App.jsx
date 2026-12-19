import React, { useState, useEffect } from 'react';
import Navigation from './components/Navigation';
import TopBar from './components/TopBar';
import PipelineStepper from './components/PipelineStepper';

import OverviewView from './views/OverviewView';
import FederatedView from './views/FederatedView';
import ZkpView from './views/ZkpView';
import InferenceView from './views/InferenceView';
import LiveMonitorView from './views/LiveMonitorView';
import ArchitectureView from './views/ArchitectureView';
import EvaluationView from './views/EvaluationView';
import GuideView from './views/GuideView';

export default function App() {
  const [activeTab, setActiveTab] = useState('overview');
  const [activeDataset, setActiveDataset] = useState('nsl-kdd'); // 'nsl-kdd' or 'unsw-nb15'
  const [explainMode, setExplainMode] = useState(true);
  const [status, setStatus] = useState(null);

  useEffect(() => {
    const statusUrl = activeDataset === 'unsw-nb15' ? '/api/unsw/status' : '/api/status';
    fetch(statusUrl)
      .then((res) => res.json())
      .then((json) => setStatus(json))
      .catch((err) => console.error('Status fetch failed', err));
  }, [activeDataset]);

  return (
    <div className="app-container">
      {/* Sidebar Navigation */}
      <Navigation
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        activeDataset={activeDataset}
        setActiveDataset={setActiveDataset}
        status={status}
      />

      {/* Main Content Area */}
      <main className="main-wrapper">
        <TopBar
          activeTab={activeTab}
          activeDataset={activeDataset}
          setActiveDataset={setActiveDataset}
          explainMode={explainMode}
          setExplainMode={setExplainMode}
          status={status}
        />

        <div className="content-body">
          {/* Visual 5-Stage Stepper Header */}
          <PipelineStepper
            activeTab={activeTab}
            onSelectTab={setActiveTab}
          />

          {/* Active View */}
          {activeTab === 'overview' && (
            <OverviewView
              status={status}
              activeDataset={activeDataset}
              setActiveDataset={setActiveDataset}
              explainMode={explainMode}
              onNavigate={setActiveTab}
            />
          )}

          {activeTab === 'federated' && (
            <FederatedView
              activeDataset={activeDataset}
              explainMode={explainMode}
            />
          )}

          {activeTab === 'zkp' && (
            <ZkpView
              activeDataset={activeDataset}
              explainMode={explainMode}
            />
          )}

          {activeTab === 'inference' && (
            <InferenceView
              activeDataset={activeDataset}
              explainMode={explainMode}
            />
          )}

          {activeTab === 'live' && (
            <LiveMonitorView
              activeDataset={activeDataset}
              explainMode={explainMode}
            />
          )}

          {activeTab === 'architecture' && (
            <ArchitectureView
              activeDataset={activeDataset}
              explainMode={explainMode}
            />
          )}

          {activeTab === 'evaluation' && (
            <EvaluationView
              activeDataset={activeDataset}
              explainMode={explainMode}
            />
          )}

          {activeTab === 'guide' && (
            <GuideView
              activeDataset={activeDataset}
              explainMode={explainMode}
              onNavigate={setActiveTab}
            />
          )}
        </div>
      </main>
    </div>
  );
}
