"""Fresh-clone preflight and isolated v7 reproduction (stdlib-only entry point)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "reproducibility/manifest.json"


def verify_assets(root=ROOT, training=False):
    manifest = json.loads((root / "reproducibility/manifest.json").read_text(encoding="utf-8"))
    errors = []
    files = dict(manifest["files"])
    if training:
        files.update(manifest.get("training_files", {}))
    for name, expected in files.items():
        path = root / name
        if not path.is_file():
            errors.append(f"Missing: {name}")
        else:
            with path.open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if actual != expected:
                errors.append(f"SHA256 mismatch: {name}")
    return errors


def recompute_results(root=ROOT):
    """Recalculate aggregate scores from saved seed metrics, without model weights."""
    folder = root / "results/coherent_daily_v7"
    with (folder / "metrics_by_seed.csv").open(newline="", encoding="utf-8") as handle:
        seeds = list(csv.DictReader(handle))
    with (folder / "metrics_mean_std.csv").open(newline="", encoding="utf-8") as handle:
        published = list(csv.DictReader(handle))
    fields = ["dataset", "period", "model", "level"]
    groups = {}
    for row in seeds:
        key = tuple(row[field] for field in fields)
        group = groups.setdefault(key, {})
        if row["seed"] in group:
            raise ValueError(f"Duplicate seed for {key}: {row['seed']}")
        group[row["seed"]] = row
    keys = [tuple(row[field] for field in fields) for row in published]
    if len(set(keys)) != len(keys) or set(keys) != set(groups):
        raise ValueError("Published and per-seed score groups differ")
    for row, key in zip(published, keys):
        group = groups[key]
        expected = {"0"} if row["model"] == "naive" else {"42", "123", "456"}
        if set(group) != expected:
            raise ValueError(f"Incomplete seed set for {key}")
        for metric in ["mae", "rmse", "mape"]:
            values = [float(item[metric]) for item in group.values()]
            checks = {"mean": statistics.mean(values)}
            if len(values) > 1:
                checks["std"] = statistics.stdev(values)
            for suffix, value in checks.items():
                if not math.isclose(value, float(row[f"{metric}_{suffix}"]), rel_tol=1e-10, abs_tol=1e-8):
                    raise ValueError(f"Aggregate mismatch: {key} {metric}_{suffix}")
    return published


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def check_dependencies():
    errors = []
    if sys.version_info[:2] != (3, 12):
        errors.append("Use Python 3.12 (the supported research environment).")
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        spec = line.split("#", 1)[0].strip()
        if "==" not in spec:
            continue
        name, expected = spec.split("==")
        name = name.split("[", 1)[0]
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            errors.append(f"Missing dependency: {name}=={expected}")
            continue
        # A CPU/CUDA local wheel suffix is compatible with the pinned torch release.
        if actual.split("+", 1)[0] != expected:
            errors.append(f"Dependency mismatch: {name}=={actual}; expected {expected}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "results", "prepare", "train", "ablations", "baselines"])
    parser.add_argument("--output", type=Path, default=ROOT / "results/reproduced_v7")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--assets-only", action="store_true", help="Check frozen inputs without installed ML packages")
    args = parser.parse_args()
    if args.assets_only and args.stage != "check":
        parser.error("--assets-only is only valid for check")
    errors = verify_assets(training=args.stage not in ["check", "results"])
    if not args.assets_only and args.stage != "results":
        errors += check_dependencies()
    if errors:
        print("Preflight failed:\n" + "\n".join(errors), file=sys.stderr)
        return 1
    print("Frozen research assets verified.", flush=True)
    if args.stage == "results":
        rows = recompute_results()
        print(f"Verified {len(rows)} aggregate rows against their per-seed metrics.")
        print("This verifies saved score aggregation; predictions and model inference are not replayed.")
        for row in rows:
            if row["model"] == "dyn_gcn_intertie" and row["level"] == "D":
                print(f"{row['dataset']} {row['period']}: MAE {float(row['mae_mean']):.2f} MW")
        return 0
    if args.stage == "check":
        return 0
    output = args.output.resolve()
    # Keep published artifacts and all other tracked result directories untouched.
    if output.parent != (ROOT / "results").resolve() or not output.name.startswith("reproduced_"):
        parser.error("--output must be results/reproduced_<name> inside this checkout")
    if args.stage == "prepare":
        run("scripts/download_grid_aware.py")
        graphs = output / "graphs"
        graphs.mkdir(parents=True, exist_ok=True)
        for name in ["graphs.json", "graphs.md"]:
            source = ROOT / "results/coherent_daily_v7/graphs" / name
            target = graphs / name
            if target.exists() and target.read_bytes() != source.read_bytes():
                raise ValueError(f"Refusing to replace different frozen graph: {target}")
            shutil.copyfile(source, target)
        run("scripts/run_coherent_benchmark_v7.py", "prepare", "--output", output, "--device", args.device)
    elif args.stage == "train":
        if not (output / "plan.json").exists():
            parser.error("Run prepare with this --output first")
        run("scripts/run_coherent_benchmark_v7.py", "all", "--output", output, "--device", args.device)
    elif args.stage == "ablations":
        run("scripts/run_ablations_v7.py", "--results", output, "--device", args.device)
    else:
        run("scripts/run_baselines.py", "--results", output / "baselines", "--v7results", output, "--device", args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
