"""Select one paper backbone for future ablations using validation alone."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def select_reference(folder):
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    fits = json.loads((folder / "fit_summary.json").read_text(encoding="utf-8"))
    expected = {(model, seed) for model in plan["models"] for seed in plan["seeds"]}
    if {(r["model"], r["seed"]) for r in fits} != expected:
        raise ValueError("Complete all declared fits before choosing the reference")
    evidence, hashes = [], {}
    for fit in fits:
        path = folder / f"{fit['model']}_{fit['seed']}_history.json"
        history = json.loads(path.read_text(encoding="utf-8"))
        best = next(row for row in history if row["epoch"] == fit["best_epoch"])
        if best["validation_loss"] != fit["best_validation_loss"]:
            raise ValueError("Fit summary and validation history differ")
        evidence.append({"model": fit["model"], "seed": fit["seed"], "checkpoint_epoch": fit["best_epoch"],
                         "validation_mae_24h": best["validation_mae_1_6_24"][2]})
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    scores = {model: float(np.mean([r["validation_mae_24h"] for r in evidence if r["model"] == model]))
              for model in plan["models"]}
    if not all(np.isfinite(value) for value in scores.values()):
        raise ValueError("Nonfinite validation score")
    return {"selected_model": min(scores, key=lambda model: (scores[model], model)),
            "rule": "Lowest mean +24h validation MAE across declared seeds, evaluated at each paper-faithful MSE-selected checkpoint; lexical model name resolves exact ties",
            "scope": "Select one fixed backbone for future input ablations and HFED retraining; do not switch backbones by feature level or test score",
            "selection_uses_test_results": False, "mean_validation_mae_24h": scores,
            "validation_evidence": evidence, "history_sha256": hashes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    result = select_reference(args.results)
    path = args.results / "reference_selection.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != result:
        raise ValueError("A different reference selection already exists")
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
