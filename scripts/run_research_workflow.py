"""Resumable supervisor: matched historical matrix, then reserved confirmation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.confirm_coherent_2026 import reserve


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"results/coherent_daily_v1")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    reserve(args.output)
    status=args.output/"workflow_status.json"
    stages=[("training_and_historical_evaluation",["scripts/run_coherent_benchmark.py","all"]),
            ("reserved_confirmation",["scripts/confirm_coherent_2026.py"])]
    for stage,command in stages:
        status.write_text(json.dumps({"stage":stage,"status":"running"},indent=2),encoding="utf-8")
        with (args.output/f"{stage}.log").open("a",encoding="utf-8",buffering=1) as log:
            result=subprocess.run([sys.executable,"-u",*command,"--output",str(args.output)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            status.write_text(json.dumps({"stage":stage,"status":"failed","exit_code":result.returncode},indent=2),encoding="utf-8")
            raise SystemExit(result.returncode)
    status.write_text(json.dumps({"stage":"complete","status":"complete"},indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
