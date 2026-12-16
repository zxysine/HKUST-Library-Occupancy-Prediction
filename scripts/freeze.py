"""Bind named historical model artifacts to a clean Git commit. No manual input."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tomllib

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs/final_test.toml"
A3 = "a3_20261117"
CROSS = "factorial_20261215"
FLOOR = "floor_20261215"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def freeze(workspace, target):
    workspace = workspace.resolve()
    args = ["git", "-C", str(REPO)]
    version = subprocess.check_output([*args, "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output([*args, "status", "--porcelain", "--untracked-files=normal"], text=True).strip():
        raise RuntimeError("Commit the reviewed code before binding a frozen candidate.")
    stages = (A3, "departure_20261215", CROSS, FLOOR)
    for stage in stages:
        check = json.loads((workspace / "logs" / f"{stage}.json").read_text())
        if check["status"] != "verified":
            raise RuntimeError(f"Historical run did not verify {stage}")
        for name, digest in check.get("output_hashes", {}).items():
            if sha(workspace / "outputs" / stage / name) != digest:
                raise RuntimeError(f"Verified output changed: {stage}/{name}")
    opts = tomllib.loads(CONFIG.read_text())["freeze"]
    methods = [opts["primary"], *opts["controls"]]
    filenames = [f"{CROSS}/results/{name}" for name in ["A4.json", "a4_details.json", "departure_final.json"]]
    filenames.extend(f"{FLOOR}/models/{m}.pkl" for m in sorted({x.rsplit("+", 1)[1] for x in methods}))
    filenames.extend([f"{A3}/run.py", f"{A3}/results/coefficients.csv",
                      f"{FLOOR}/data.py", f"{FLOOR}/models.py",
                      f"{CROSS}/results/selection_summary.json", f"{FLOOR}/results/selection.json"])
    # The model replays its historical feature-fitting scale from unchanged input.
    filenames.extend(str(p.relative_to(workspace / "outputs")) for p in sorted((workspace / "outputs" / A3 / "data").glob("*.json")))
    files = {name: sha(workspace / "outputs" / name) for name in filenames}
    floor = json.loads((workspace / "outputs" / FLOOR / "results/selection.json").read_text())
    combo = json.loads((workspace / "outputs" / CROSS / "results/selection_summary.json").read_text())
    if floor["primary"] != "F6d" or combo["validation_open_winner"] != "A4+D4":
        raise ValueError("Historical selection and the prespecified frozen main model disagree.")
    payload = {"git_commit": version, "protocol": opts, "artifacts": files, "status": "manual final test NOT RUN"}
    payload["freeze_id"] = identity(payload)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"Use a new freeze path; existing freeze is preserved: {target}")
    target.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Bound A4+D4+F6d and controls to {version[:12]}, freeze {payload['freeze_id'][:12]}. Manual test NOT RUN.")


def load_freeze(workspace, manifest):
    info = json.loads(manifest.read_text())
    example = dict(info)
    freeze_id = example.pop("freeze_id")
    if identity(example) != freeze_id or not isinstance(info.get("artifacts"), dict):
        raise ValueError("Invalid freeze ID")
    root = (workspace / "outputs").resolve()
    for name, expected in info["artifacts"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha(path) != expected:
            raise ValueError(f"Frozen artifact mismatch: {name}")
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    freeze(a.run_dir, a.out)
