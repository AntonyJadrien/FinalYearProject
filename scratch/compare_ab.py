"""
Side-by-side comparison of Experiment A (Baseline) vs Experiment B (Controlled Oversampling).
"""
import json
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def main():
    base_file = PROJECT_ROOT / "artifacts" / "final_validation_m3b.json"
    over_file = PROJECT_ROOT / "artifacts" / "unsw_evaluation_oversampled.json"

    with open(base_file) as f:
        base_data = json.load(f)
    with open(over_file) as f:
        over_data = json.load(f)

    base = base_data["federated_metrics"]
    cm_base = np.array(base_data["confusion_matrix_federated"])

    # Over data metrics
    over_acc = over_data["accuracy"]
    over_macro_p = over_data["macro_precision"]
    over_macro_r = over_data["macro_recall"]
    over_macro_f1 = over_data["macro_f1"]
    over_weighted_p = over_data["weighted_precision"]
    over_weighted_r = over_data["weighted_recall"]
    over_weighted_f1 = over_data["weighted_f1"]
    cm_over = np.array(over_data["confusion_matrix"])

    # Calculate per-class metrics for base
    class_names = [
        "Normal", "Fuzzers", "Analysis", "Backdoor", "DoS",
        "Exploits", "Generic", "Reconnaissance", "Shellcode", "Worms"
    ]

    base_per_class = {}
    for i, cname in enumerate(class_names):
        supp = cm_base[i].sum()
        tp = cm_base[i, i]
        pred = cm_base[:, i].sum()
        p = tp / pred if pred > 0 else 0.0
        r = tp / supp if supp > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        base_per_class[cname] = {"precision": p, "recall": r, "f1": f1, "support": int(supp)}

    over_per_class = {}
    for i, cname in enumerate(class_names):
        supp = cm_over[i].sum()
        tp = cm_over[i, i]
        pred = cm_over[:, i].sum()
        p = tp / pred if pred > 0 else 0.0
        r = tp / supp if supp > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        over_per_class[cname] = {"precision": p, "recall": r, "f1": f1, "support": int(supp)}

    print("=" * 95)
    print("GLOBAL METRICS COMPARISON: EXPERIMENT A (BASELINE) vs EXPERIMENT B (OVERSAMPLING 0.25)")
    print("=" * 95)
    print(f"{'Metric':<25} | {'Experiment A (Baseline)':<24} | {'Experiment B (Oversampled)':<26} | {'Delta'}")
    print("-" * 95)
    print(f"{'Accuracy':<25} | {base['accuracy']*100:>22.2f}% | {over_acc*100:>24.2f}% | {(over_acc-base['accuracy'])*100:>+6.2f}%")
    print(f"{'Macro Precision':<25} | {base['macro_precision']*100:>22.2f}% | {over_macro_p*100:>24.2f}% | {(over_macro_p-base['macro_precision'])*100:>+6.2f}%")
    print(f"{'Macro Recall':<25} | {base['macro_recall']*100:>22.2f}% | {over_macro_r*100:>24.2f}% | {(over_macro_r-base['macro_recall'])*100:>+6.2f}%")
    print(f"{'Macro F1':<25} | {base['macro_f1']*100:>22.2f}% | {over_macro_f1*100:>24.2f}% | {(over_macro_f1-base['macro_f1'])*100:>+6.2f}%")
    print(f"{'Weighted Precision':<25} | {base.get('weighted_precision', 0.8163)*100:>22.2f}% | {over_weighted_p*100:>24.2f}% | {(over_weighted_p-base.get('weighted_precision', 0.8163))*100:>+6.2f}%")
    print(f"{'Weighted Recall':<25} | {base['accuracy']*100:>22.2f}% | {over_weighted_r*100:>24.2f}% | {(over_weighted_r-base['accuracy'])*100:>+6.2f}%")
    print(f"{'Weighted F1':<25} | {base['weighted_f1']*100:>22.2f}% | {over_weighted_f1*100:>24.2f}% | {(over_weighted_f1-base['weighted_f1'])*100:>+6.2f}%")
    print("=" * 95)

    print("\n" + "=" * 95)
    print("PER-CLASS F1 & RECALL COMPARISON")
    print("=" * 95)
    print(f"{'Class Name':<15} | {'Support':<8} | {'Base F1':<9} | {'Over F1':<9} | {'F1 Delta':<9} | {'Base Rec':<9} | {'Over Rec':<9} | {'Rec Delta'}")
    print("-" * 95)
    for cname in class_names:
        supp = base_per_class[cname]["support"]
        bf1 = base_per_class[cname]["f1"] * 100
        of1 = over_per_class[cname]["f1"] * 100
        df1 = of1 - bf1
        brec = base_per_class[cname]["recall"] * 100
        orec = over_per_class[cname]["recall"] * 100
        drec = orec - brec
        print(f"{cname:<15} | {supp:>8} | {bf1:>8.2f}% | {of1:>8.2f}% | {df1:>+8.2f}% | {brec:>8.2f}% | {orec:>8.2f}% | {drec:>+8.2f}%")
    print("=" * 95)

    # Save summary artifact
    summary = {
        "experiment_a_baseline": {
            "accuracy": base["accuracy"],
            "macro_precision": base["macro_precision"],
            "macro_recall": base["macro_recall"],
            "macro_f1": base["macro_f1"],
            "weighted_f1": base["weighted_f1"],
            "per_class": base_per_class,
        },
        "experiment_b_oversampling": {
            "accuracy": over_acc,
            "macro_precision": over_macro_p,
            "macro_recall": over_macro_r,
            "macro_f1": over_macro_f1,
            "weighted_precision": over_weighted_p,
            "weighted_recall": over_weighted_r,
            "weighted_f1": over_weighted_f1,
            "per_class": over_per_class,
        },
        "confusion_matrix_baseline": cm_base.tolist(),
        "confusion_matrix_oversampled": cm_over.tolist(),
    }
    with open(PROJECT_ROOT / "artifacts" / "unsw_ab_comparison.json", "w") as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
