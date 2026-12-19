"""
Save and load plans, and keep the URSim verification records that gate
real-robot execution.

A plan file (JSON) holds the raw planner path, the smoothed path that will be
executed, metrics, and two hashes:
  plan_hash   : hash of the executed waypoints (rounded to 1e-6 rad)
  safety_hash : hash of the safety settings the plan was validated under

`urpp execute --target real` only runs a plan whose plan_hash has a passing
URSim record in results/sim_verified/ made under the same safety_hash.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .config import PROJECT_ROOT, Config

SIM_VERIFIED_DIR = PROJECT_ROOT / "results" / "sim_verified"
RUNS_DIR = PROJECT_ROOT / "results" / "runs"


def path_hash(path) -> str:
    arr = np.round(np.asarray(path, float), 6)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def save_plan(file: str | Path, *, cfg: Config, planner: str, start, goal, raw_path, path,
              result_info: dict, metrics: dict, seed) -> dict:
    data = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "planner": planner,
        "seed": seed,
        "start": np.asarray(start).tolist(),
        "goal": np.asarray(goal).tolist(),
        "raw_path": np.asarray(raw_path).tolist(),
        "path": np.asarray(path).tolist(),
        "result": result_info,
        "metrics": metrics,
        "plan_hash": path_hash(path),
        "safety_hash": cfg.safety_hash(),
        "config_file": cfg.path,
    }
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(data, indent=2, default=_json_default))
    return data


def load_plan(file: str | Path) -> dict:
    data = json.loads(Path(file).read_text())
    data["path"] = np.asarray(data["path"], float)
    data["raw_path"] = np.asarray(data["raw_path"], float)
    data["start"] = np.asarray(data["start"], float)
    data["goal"] = np.asarray(data["goal"], float)
    if path_hash(data["path"]) != data["plan_hash"]:
        raise ValueError(f"{file}: waypoints do not match plan_hash (file edited by hand?)")
    return data


def record_sim_verification(plan: dict, run_dir: Path, summary: dict) -> Path:
    SIM_VERIFIED_DIR.mkdir(parents=True, exist_ok=True)
    rec = {
        "plan_hash": plan["plan_hash"],
        "safety_hash": plan["safety_hash"],
        "passed": bool(summary["passed"]),
        "verified": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_dir": str(run_dir),
        "summary": summary,
    }
    out = SIM_VERIFIED_DIR / f"{plan['plan_hash']}.json"
    out.write_text(json.dumps(rec, indent=2, default=_json_default))
    return out


def sim_verification(plan: dict):
    f = SIM_VERIFIED_DIR / f"{plan['plan_hash']}.json"
    if not f.is_file():
        return None
    return json.loads(f.read_text())


def new_run_dir(tag: str) -> Path:
    d = RUNS_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")
