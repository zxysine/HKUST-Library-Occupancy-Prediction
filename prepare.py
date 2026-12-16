"""Restore original module names in a separate working directory, without data."""
import argparse
from pathlib import Path
from shutil import copyfile
import sys

ROOT = Path(__file__).resolve().parent
STAGES = {
    "round1": ["run"],
    "round2": ["run"],
    "round3": ["run", "academic_dates"],
    "a3_20261117": ["run"],
    "departure_20261215": ["run"],
    "factorial_20261215": ["arrival", "departure", "run", "diagnostics"],
    "floor_20261215": ["data", "models", "run", "predict", "hourly", "diagnose"],
}


def prepare(destination):
    destination = Path(destination)
    copies = []
    for folder, modules in STAGES.items():
        prefix = folder.split("_")[0]
        for module in modules:
            src = ROOT / "src" / "history" / f"{prefix}_{module}.py"
            dest = destination / folder / f"{module}.py"
            compile(src.read_bytes(), src.name, "exec")
            if dest.exists() and dest.read_bytes() != src.read_bytes():
                raise FileExistsError(f"Refusing to replace a modified file at {dest}")
            copies.append((src, dest))
    for src, dest in copies:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            copyfile(src, dest)
    for folder in ("a3_20261117", "departure_20261215", "factorial_20261215", "floor_20261215"):
        (destination / folder / "results").mkdir(exist_ok=True)
    (destination / "floor_20261215" / "models").mkdir(exist_ok=True)
    return destination


def check(work):
    import importlib.util
    import numpy as np

    def load(stage, filename):
        name = f"check_{stage}_{filename}"
        path = work / stage / f"{filename}.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    if not __debug__:
        raise RuntimeError("Run checks without Python optimization")
    a3, initial, combo, floor = list(STAGES)[-4:]
    baseline = load(a3, "run")
    np.testing.assert_allclose(baseline.duration_weights("D1", 0.5)[:3], [1, 0.5, 0.25])
    assert baseline.metric([10, 20], [13, 19])["MAE"] == 2
    load(initial, "run").scripted_checks()
    sys.path.insert(0, str(work / combo))
    cross = load(combo, "run")
    cross.checks()
    assert len(cross.FAMILIES) == 8
    sys.path.insert(0, str(work / floor))
    model = load(floor, "models")
    assert len(set(model.CANDIDATES)) == 21
    shares, counts = model.apply_open([[0.2] * 5], [53], [[0, 0, 1, 0, 0]])
    np.testing.assert_allclose(counts[0], [0, 0, 53, 0, 0])
    assert model.largest_remainder(shares[0], 53).sum() == 53
    assert model.largest_remainder([0.2] * 5, 53).sum() == 53
    print("Synthetic checks passed. No observations or saved fits were loaded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Run synthetic checks")
    parser.add_argument("--destination", type=Path, default=ROOT / "experiments")
    args = parser.parse_args()
    work = prepare(args.destination)
    print(f"Prepared {len(STAGES)} experiment folders under {work}")
    if args.check:
        check(work)
