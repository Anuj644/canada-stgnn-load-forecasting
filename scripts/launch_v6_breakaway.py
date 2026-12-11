"""Launch the ITEC 5205 protocol-v6 residual-way hybrid detached (breakaway)
so it survives SSH drops.

Writes the child's stdout/stderr to results/coherent_daily_v6/run.log and
records launch_info.json with the PID. Exits immediately after spawning.
Stages: prepare (frozen plan) -> train_pred (train predictions by inference
only) -> corrector (fit + select on validation) -> report (apply to test,
judge the predeclared criterion). v1-v5 and the v6 signal round untouched.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

JP = "".join(chr(c) for c in (0x30C9, 0x30AD, 0x30E5, 0x30E1, 0x30F3, 0x30C8))
REPO = Path(r"C:\Users\ragha\OneDrive") / JP / r"Projects\canada-stgnn-load-forecasting"
PYTHON = REPO / r".venv\python-runtime\cpython-3.12.16-windows-x86_64-none\python.exe"
OUT = REPO / r"results\coherent_daily_v6"

CREATE_BREAKAWAY_FROM_JOB = 0x01000000
DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200

OUT.mkdir(parents=True, exist_ok=True)
log_path = OUT / "run.log"
cmd = [str(PYTHON), "-u", str(REPO / r"scripts\run_coherent_benchmark_v6.py"),
       "all", "--output", str(OUT), "--device", "cuda"]
env = dict(os.environ)
env["PYTHONPATH"] = os.pathsep.join([str(REPO), str(REPO / r".venv\Lib\site-packages")])

log = open(log_path, "wb")
proc = subprocess.Popen(
    cmd, cwd=str(REPO), env=env,
    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
    creationflags=CREATE_BREAKAWAY_FROM_JOB | DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
    close_fds=True,
)
info = {"pid": proc.pid, "command": cmd, "log": str(log_path), "cwd": str(REPO)}
(OUT / "launch_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print(json.dumps(info))
