import React from 'react';
import { Users, ShieldCheck, Cpu, PlayCircle, Radio } from 'lucide-react';

export default function PipelineStepper({ activeTab, onSelectTab }) {
  const steps = [
    { id: 'federated', label: '1. Non-IID Clients', icon: Users },
    { id: 'zkp', label: '2. ZKP Proof Verifier', icon: ShieldCheck },
    { id: 'architecture', label: '3. Global Model Aggregation', icon: Cpu },
    { id: 'inference', label: '4. IDS Inference Demo', icon: PlayCircle },
    { id: 'live', label: '5. Live Traffic Capture', icon: Radio },
  ];

  return (
    <div className="pipeline-stepper">
      {steps.map((step, idx) => {
        const Icon = step.icon;
        const isActive = activeTab === step.id;
        return (
          <React.Fragment key={step.id}>
            <div
              className={`step-node ${isActive ? 'active' : ''}`}
              onClick={() => onSelectTab(step.id)}
              title={`Jump to ${step.label}`}
            >
              <div className="step-num">
                <Icon size={12} />
              </div>
              <span className="step-label">{step.label}</span>
            </div>
            {idx < steps.length - 1 && <span className="step-arrow">→</span>}
          </React.Fragment>
        );
      })}
    </div>
  );
}
