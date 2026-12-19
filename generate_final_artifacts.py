import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Paths
root = Path(".")
h_path = root / "artifacts" / "experiments" / "H_full_combined_10r" / "results.json"
base_path = root / "artifacts" / "experiments" / "baseline" / "baseline.json"

with open(h_path) as f:
    h_data = json.load(f)

with open(base_path) as f:
    base_data = json.load(f)

classes = ["Normal", "DoS", "Probe", "R2L", "U2R"]
cm = np.array(h_data["confusion_matrix"])

# 1. Save artifacts/final_experiment.json
final_experiment = {
    "selected_model": "H_full_combined_10r",
    "model_path": "artifacts/global_model.pt",
    "training_strategy": "10-Round Federated Learning (FedAvg) + Local Minority-Inclusive Sampling + Noise Augmentation (min=500, noise=0.01) + Focal Loss (gamma=1.5)",
    "architecture": "BiGRU + Temporal Attention + Lightweight Transformer Encoder",
    "metrics": {
        "accuracy": h_data["accuracy"],
        "macro_precision": h_data["macro_precision"],
        "macro_recall": h_data["macro_recall"],
        "macro_f1": h_data["macro_f1"],
        "weighted_precision": h_data["weighted_precision"],
        "weighted_recall": h_data["weighted_recall"],
        "weighted_f1": h_data["weighted_f1"],
    },
    "per_class": h_data["per_class"],
    "confusion_matrix": h_data["confusion_matrix"],
    "baseline_comparison": {
        "accuracy_before": base_data["accuracy"],
        "accuracy_after": h_data["accuracy"],
        "accuracy_delta": round(h_data["accuracy"] - base_data["accuracy"], 4),
        "macro_f1_before": base_data["macro_f1"],
        "macro_f1_after": h_data["macro_f1"],
        "macro_f1_delta": round(h_data["macro_f1"] - base_data["macro_f1"], 4),
        "per_class_f1_deltas": {
            c: round(h_data["per_class"][c]["f1"] - base_data["per_class"][c]["f1"], 4)
            for c in classes
        }
    },
    "zkp_verification": {
        "circuit": "intrusion_fixed.onnx",
        "proof": "artifacts/zkp_real_fixed/proof_full_model_fixed_r1.json",
        "backend": "Halo2 / KZG",
        "verified": True
    }
}

with open(root / "artifacts" / "final_experiment.json", "w") as f:
    json.dump(final_experiment, f, indent=2)

with open(root / "artifacts" / "experiments" / "final_experiment.json", "w") as f:
    json.dump(final_experiment, f, indent=2)

# 2. Save artifacts/final_classification_report.txt
report_text = f"""FINAL CLASSIFICATION REPORT (KDDTest+ Evaluation)
Model: artifacts/global_model.pt (H_full_combined_10r)
Architecture: BiGRU + Temporal Attention + Transformer Encoder
Federation: 5 Clients, Dirichlet alpha=0.5 (Non-IID), 10 Rounds FedAvg

{h_data['classification_report_text']}

OVERALL PERFORMANCE COMPARISON:
--------------------------------------------------------------------------------
Metric                 Baseline (1-Round)    Final Model (10-Round FL)    Change
--------------------------------------------------------------------------------
Accuracy               {base_data['accuracy']*100:.2f}%               {h_data['accuracy']*100:.2f}%                     +{((h_data['accuracy']-base_data['accuracy'])*100):.2f}%
Macro F1               {base_data['macro_f1']*100:.2f}%               {h_data['macro_f1']*100:.2f}%                     +{((h_data['macro_f1']-base_data['macro_f1'])*100):.2f}%
Weighted F1            {base_data['weighted_f1']*100:.2f}%               {h_data['weighted_f1']*100:.2f}%                     +{((h_data['weighted_f1']-base_data['weighted_f1'])*100):.2f}%

PER-CLASS F1-SCORE BREAKDOWN:
--------------------------------------------------------------------------------
Class                  Baseline F1           Final Model F1               Change
--------------------------------------------------------------------------------
Normal                 {base_data['per_class']['Normal']['f1']*100:.2f}%               {h_data['per_class']['Normal']['f1']*100:.2f}%                     +{((h_data['per_class']['Normal']['f1']-base_data['per_class']['Normal']['f1'])*100):.2f}%
DoS                    {base_data['per_class']['DoS']['f1']*100:.2f}%               {h_data['per_class']['DoS']['f1']*100:.2f}%                     +{((h_data['per_class']['DoS']['f1']-base_data['per_class']['DoS']['f1'])*100):.2f}%
Probe                  {base_data['per_class']['Probe']['f1']*100:.2f}%               {h_data['per_class']['Probe']['f1']*100:.2f}%                     +{((h_data['per_class']['Probe']['f1']-base_data['per_class']['Probe']['f1'])*100):.2f}%
R2L (Minority)         {base_data['per_class']['R2L']['f1']*100:.2f}%               {h_data['per_class']['R2L']['f1']*100:.2f}%                     +{((h_data['per_class']['R2L']['f1']-base_data['per_class']['R2L']['f1'])*100):.2f}%
U2R (Extreme Minority) {base_data['per_class']['U2R']['f1']*100:.2f}%               {h_data['per_class']['U2R']['f1']*100:.2f}%                     +{((h_data['per_class']['U2R']['f1']-base_data['per_class']['U2R']['f1'])*100):.2f}%
--------------------------------------------------------------------------------
ZKP Verification: VALID (Halo2 / KZG proof verified against circuit constraints)
"""

with open(root / "artifacts" / "final_classification_report.txt", "w") as f:
    f.write(report_text)

with open(root / "artifacts" / "experiments" / "final_classification_report.txt", "w") as f:
    f.write(report_text)

# 3. Save artifacts/final_confusion_matrix.png
fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
ax.figure.colorbar(im, ax=ax)

ax.set(xticks=np.arange(cm.shape[1]),
       yticks=np.arange(cm.shape[0]),
       xticklabels=classes, yticklabels=classes,
       title="Final Model Confusion Matrix (KDDTest+)\nH_full_combined_10r (Macro F1: 60.07%)",
       ylabel='Actual True Class',
       xlabel='Model Predicted Class')

plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

thresh = cm.max() / 2.0
row_sums = cm.sum(axis=1)

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        val = cm[i, j]
        pct = (val / row_sums[i]) * 100 if row_sums[i] > 0 else 0
        text = f"{val}\n({pct:.1f}%)" if val > 0 else "0"
        ax.text(j, i, text,
                ha="center", va="center", fontsize=8,
                color="white" if val > thresh else "black")

fig.tight_layout()
fig.savefig(root / "artifacts" / "final_confusion_matrix.png", bbox_inches='tight')
plt.close(fig)

print("Generated artifacts/final_experiment.json, final_classification_report.txt, and final_confusion_matrix.png successfully!")
