"""Run and verify the archived experiments using allowlisted local historical inputs."""
import argparse
import ast
import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from prepare import STAGES, prepare

A3 = "a3_20261117"
DEP = "departure_20261215"
CROSS = "factorial_20261215"
FLOOR = "floor_20261215"
A3_INPUTS = ["context", "calendar_periods", "holidays", "annual_population_sources",
             "headcount_area_schema"] + [f"{k}_{y}" for k in ["gate", "headcount"] for y in range(2023, 2027)]
SHARED_LEGACY = ["work/" + name + ".json" for name in
                 ["gate_hourly_aggregated", "headcount_audit_response", "headcount_datestring"]]
INPUTS = {
    "round1": SHARED_LEGACY,
    "round2": ["outputs/round2/gate_updates.json", "outputs/round2/headcount_updates.json"],
    "round3": ["outputs/round3/academic_dates.py"],
    A3: [f"outputs/{A3}/data/{n}.json" for n in A3_INPUTS],
    DEP: [f"outputs/{DEP}/data/floor_{y}.json" for y in range(2023, 2027)],
    CROSS: [],
    FLOOR: [],
}
COMMANDS = {
    "round1": [["run.py"]],
    "round2": [["run.py"]],
    "round3": [["run.py"]],
    A3: [["run.py", "--mode", "full"]],
    DEP: [["run.py"], ["run.py", "--all-labels"]],
    CROSS: [["run.py"], ["diagnostics.py"]],
    FLOOR: [["run.py"], ["diagnose.py"], ["hourly.py"]],
}
DEPENDENCIES = {"round2": ["round1"], "round3": ["round2"], DEP: [A3], CROSS: [DEP], FLOOR: [CROSS]}
TABLES = {
    "round1": ["metrics", "entries", "hourly_forecasts", "occupancy_checks"],
    "round2": ["validation_15_configs", "baseline_comparison", "rolling_predictions", "historical_predictions",
               "independent_predictions", "monthly_comparison"],
    "round3": ["comparison", "validation", "predictions", "alignment_sensitivity", "error_diagnosis", "monthly", "calendar_hourly"],
    A3: ["entry_metrics", "entry_predictions", "occupancy_metrics", "occupancy_predictions", "coefficients",
         "tuning_cv", "tuning_validation", "ablation_validation", "secondary_headcounts", "sensitivity"],
    DEP: ["parameters", "validation_metrics", "rolling_historical_metrics", "fixed_historical_metrics",
          "predictions", "error_decomposition", "sensitivity", "legacy_bridge",
          "unfiltered/rolling_historical_metrics", "unfiltered/parameters", "unfiltered/predictions"],
    CROSS: ["a4_tuning", "arrival_metrics", "arrival_predictions", "reconstruction_metrics", "reconstruction_predictions",
            "departure_tuning", "departure_parameters", "factorial_metrics", "factorial_predictions",
            "timing_16h", "supplementary_metrics", "error_attribution", "paired_date_bootstrap"],
    FLOOR: ["metrics", "floor_metrics", "tuning", "prediction_rows", "decomposition", "paired_bootstrap",
            "leave_hour", "headcount_audit", "upstream_coverage", "lg1_conditional", "timing_sensitivity",
            "frozen_upstream", "typical_days"],
}
JSON_CHECKS = {"round3": ("fitted_parameters",), CROSS: ("departure_final",),
               FLOOR: ("selection", "fitted_parameters")}
ATOL = 5e-6
RTOL = 2e-8


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def input_path(archive, name):
    path = (archive / name).resolve(strict=True)
    if not path.is_relative_to(archive):
        raise ValueError(f"Archive member escapes the historical root: {name}")
    return path


def stage_inputs(stage, archive, workspace):
    stamps = {}
    for name in INPUTS[stage]:
        source = input_path(archive, name)
        stamps[name] = digest(source)
        dst = workspace / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if stage == "round3" and name.endswith("academic_dates.py"):
            tree = ast.parse(source.read_text())
            spec = next(x.value for x in tree.body if isinstance(x, ast.Assign) and
                        any(isinstance(t, ast.Name) and t.id == "SPECS" for t in x.targets))
            atomic_json(dst.parent / "academic_specs.json", ast.literal_eval(spec))
        elif not dst.exists() or digest(dst) != stamps[name]:
            shutil.copy2(source, dst)
    return stamps


def compare_frame(original, replayed):
    a = pd.read_csv(original, low_memory=False)
    b = pd.read_csv(replayed, low_memory=False)
    if a.shape != b.shape or a.columns.to_list() != b.columns.to_list():
        return {"ok": False, "archived_shape": list(a.shape), "replay_shape": list(b.shape),
                "archived_only_columns": list(a.columns.difference(b.columns)),
                "replay_only_columns": list(b.columns.difference(a.columns))}
    diff = 0.0
    failures = []
    for col in a:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            x = a[col].to_numpy(dtype=float)
            y = b[col].to_numpy(dtype=float)
            valid = np.isfinite(x) & np.isfinite(y)
            if valid.any():
                diff = max(diff, float(np.max(np.abs(x[valid] - y[valid]))))
            mismatch = ~np.isclose(x, y, atol=ATOL, rtol=RTOL, equal_nan=True)
        else:
            x = a[col].fillna("").astype(str)
            y = b[col].fillna("").astype(str)
            mismatch = x.ne(y)
        if mismatch.sum():
            failures.append({"column": col, "different_rows": int(mismatch.sum())})
    return {"ok": not failures, "rows": len(a), "max_absolute_diff": diff,
            "byte_identical": digest(original) == digest(replayed), "mismatches": failures}


def compare_json(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(compare_json(a[key], b[key]) for key in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(compare_json(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return bool(np.isclose(a, b, atol=ATOL, rtol=RTOL, equal_nan=True))
    return a == b


def check(stage, archived, replayed):
    prefix = "" if stage.startswith("round") else "results/"
    result = {}
    for stem in TABLES[stage]:
        name = prefix + stem + ".csv"
        result[name] = compare_frame(archived / name, replayed / name)
    for stem in JSON_CHECKS.get(stage, ()):
        name = prefix + stem + ".json"
        a, b = [(r / name).read_text() for r in [archived, replayed]]
        result[name] = {"ok": compare_json(json.loads(a), json.loads(b)), "byte_identical": a == b}
    if stage == A3:
        a, b = [json.loads((r / "results/experiment.json").read_text()) for r in [archived, replayed]]
        names = ["selected_A3_model", "selected_A3d_configuration", "selected_duration", "duration_parameters",
                 "primary_folds"]  # use the keys provided by the preserved source
        result["results/experiment.json selection"] = {"ok": all(compare_json(a.get(k), b.get(k)) for k in names)}
    return result


def stage_sequence(target):
    wanted = set(STAGES if target == "all" else [target])
    while True:
        have = wanted | {d for s in wanted for d in DEPENDENCIES.get(s, [])}
        if have == wanted:
            return [s for s in STAGES if s in wanted]
        wanted = have


def run(archive, workspace, target, verify_only=False):
    archive = archive.resolve()
    workspace = workspace.resolve()
    if workspace == archive or archive.is_relative_to(workspace) or any(
        workspace.is_relative_to(archive / name) for name in ["outputs", "work"]
    ) or workspace.is_relative_to(REPO / "src"):
        raise ValueError("Use an isolated workspace outside the archived inputs and project sources.")
    workspace.mkdir(parents=True, exist_ok=True)
    logdir = workspace / "logs"
    logdir.mkdir(exist_ok=True)
    with (logdir / "replay.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        work = prepare(workspace / "outputs") if not verify_only else workspace / "outputs"
        for stage in stage_sequence(target):
            archived = archive / "outputs" / stage
            replayed = work / stage
            stamp = logdir / f"{stage}.json"
            if verify_only:
                result = check(stage, archived, replayed)
                atomic_json(logdir / f"{stage}_comparison.json", result)
                if not all(x["ok"] for x in result.values()):
                    raise RuntimeError(f"{stage} numerical check failed")
                continue
            inputs = stage_inputs(stage, archive, workspace)
            code = {name: digest(replayed / (name + ".py")) for name in STAGES[stage]}
            deps = {s: digest(logdir / f"{s}.json") for s in DEPENDENCIES.get(stage, [])}
            settings = {"inputs": inputs, "code": code, "upstream": deps,
                        "python": sys.version,
                        "packages": {k: current_version(k) for k in ["numpy", "pandas", "scipy", "numba", "xgboost"]},
                        "compare": {"atol": ATOL, "rtol": RTOL, "audit_code": digest(Path(__file__))}}
            prior = json.loads(stamp.read_text()) if stamp.exists() else {}
            if prior.get("settings") == settings and prior.get("status") == "verified" and all(
                (replayed / name).is_file() and digest(replayed / name) == sha
                for name, sha in prior.get("output_hashes", {}).items()
            ):
                print(f"{stage}: verified checkpoint found, skipping", flush=True)
                continue
            atomic_json(stamp, {"status": "running", "settings": settings})
            logfile = logdir / f"{stage}.log"
            env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "2", "PYTHONDONTWRITEBYTECODE": "1",
                   "MPLCONFIGDIR": str(workspace / "matplotlib")}
            print(f"{stage}: running, log at {logfile}", flush=True)
            try:
                with logfile.open("w") as file:
                    for cmd in COMMANDS[stage]:
                        file.write("Running: " + " ".join(cmd) + "\n")
                        file.flush()
                        subprocess.run([sys.executable, *cmd], cwd=replayed, env=env,
                                       stdout=file, stderr=subprocess.STDOUT, check=True)
                result = check(stage, archived, replayed)
                atomic_json(logdir / f"{stage}_comparison.json", result)
                bad = [name for name, outcome in result.items() if not outcome["ok"]]
                if bad:
                    raise RuntimeError(f"{stage}: differences in {bad}")
                hashes = {name: digest(replayed / name) for name in result if (replayed / name).is_file()}
                atomic_json(stamp, {"status": "verified", "settings": settings, "output_hashes": hashes})
                print(f"{stage}: verified {len(result)} comparisons", flush=True)
            except Exception as err:
                atomic_json(stamp, {"status": "failed", "settings": settings, "reason": str(err)})
                raise


def current_version(name):
    with contextlib.suppress(importlib.metadata.PackageNotFoundError):
        return importlib.metadata.version(name)
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True, help="Local parent of the historical outputs/ and work/ folders")
    p.add_argument("--run-dir", type=Path, default=REPO / ".local/history")
    p.add_argument("--stage", choices=["all", *STAGES], default="all")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    run(args.archive, args.run_dir, args.stage, args.verify_only)


if __name__ == "__main__":
    main()
