import json
from pathlib import Path
import numpy as np
import yaml

from src.agent import DrugRepurposingAgent


def calibrate_threshold() -> None:
    agent = DrugRepurposingAgent()
    in_domain = [
        "Parkinson's disease drug repurposing",
        "MASLD clinical trial repurposing",
        "Glioblastoma repurposed therapy",
        "Idiopathic Pulmonary Fibrosis therapeutic repurposing",
        "Multiple Myeloma drug repositioning",
    ]
    out_of_domain = [
        "Wilson's disease copper chelation repurposing",
        "Fibrodysplasia Ossificans Progressiva clinical trial",
        "Hutchinson-Gilford Progeria Syndrome repurposing",
        "Quantum computing compiler optimization",
        "Sourdough bread fermentation kinetics",
    ]

    in_scores = [agent.retrieve_with_confidence(q, k=8)[1] for q in in_domain]
    ood_scores = [agent.retrieve_with_confidence(q, k=8)[1] for q in out_of_domain]

    sweep_results = []
    best_tau = 0.68
    best_f1 = -1.0
    best_taus: list[float] = []

    for tau in np.round(np.arange(0.45, 0.86, 0.03), 2):
        # Positive class = should trigger live fallback (out-of-domain / low confidence)
        tp = sum(1 for s in ood_scores if s < tau)
        fp = sum(1 for s in in_scores if s < tau)
        fn = sum(1 for s in ood_scores if s >= tau)

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        sweep_results.append(
            {"tau": float(tau), "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}
        )
        if f1 > best_f1:
            best_f1 = f1
            best_taus = [float(tau)]
        elif f1 == best_f1:
            best_taus.append(float(tau))

    if best_taus:
        best_tau = best_taus[len(best_taus) // 2]

    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["retrieval"]["tau"] = best_tau
    with open("config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    Path("evals").mkdir(exist_ok=True)
    Path("evals/calibration_report.json").write_text(
        json.dumps(
            {
                "optimal_tau": best_tau,
                "best_f1": round(best_f1, 3),
                "in_domain_mean_conf": round(float(np.mean(in_scores)), 3),
                "ood_mean_conf": round(float(np.mean(ood_scores)), 3),
                "sweep": sweep_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Calibrated optimal tau = {best_tau} (F1 = {best_f1:.3f}) -> saved to config.yaml")


if __name__ == "__main__":
    calibrate_threshold()
