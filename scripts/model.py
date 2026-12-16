"""Select a model ID, replay its original stage if requested, and print summary rows."""
import argparse
from pathlib import Path

import pandas as pd

from replay import A3, CROSS, DEP, FLOOR, REPO, STAGES, run

VINTAGES = {
    "round1": ["metrics"], "round2": ["baseline_comparison", "validation_15_configs"],
    "round3": ["comparison", "validation"], A3: ["entry_metrics", "occupancy_metrics", "tuning_validation"],
    DEP: ["rolling_historical_metrics", "validation_metrics", "unfiltered/rolling_historical_metrics"],
    CROSS: ["arrival_metrics", "reconstruction_metrics", "factorial_metrics", "supplementary_metrics"],
    FLOOR: ["metrics"],
}
ALIASES = {
    "D0": (A3, ["reconstruction_D0", "A3_selected_D0"]),
    "D1_previous": (DEP, ["D1_previous"]),
    "D4a": (CROSS, ["actual+D4a", "A3d+D4a", "A4+D4a"]),
    "D4b": (CROSS, ["actual+D4b", "A3d+D4b", "A4+D4b"]),
    "D5g": (CROSS, ["actual+D5g", "A3d+D5g", "A4+D5g"]),
}


def locate(name, explicit):
    if explicit:
        return explicit, [name]
    if name in ALIASES:
        return ALIASES[name]
    if name.startswith("F") or "+F" in name:
        return FLOOR, [name]
    if name.startswith(("A4", "D")) or "+" in name:
        return CROSS, [name]
    return A3, [name]


def model_rows(table, stage, requested, aliases):
    if "model" not in table:
        return table.iloc[0:0]
    if stage == FLOOR and "+" in requested:
        upstream, f = requested.rsplit("+", 1)
        z = table[table.model.eq(f) & table.source.eq(upstream)]
    else:
        z = table[table.model.isin(aliases)]
    if "scope" in z:
        z = z[z.scope.isin(["primary", "overall"])]
    if "slice" in z:
        z = z[z.slice.eq("overall") | (z["slice"].eq("opening") & z.value.eq("five_open_reference"))]
    return z


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_id")
    p.add_argument("--stage", choices=list(STAGES))
    p.add_argument("--archive", type=Path, help="If supplied, run or resume the original coupled experiment.")
    p.add_argument("--run-dir", type=Path, default=REPO / ".local/history")
    a = p.parse_args()
    stage, names = locate(a.model_id, a.stage)
    if a.archive:
        run(a.archive, a.run_dir, stage)
    if not (a.run_dir / "logs" / f"{stage}.json").exists():
        p.error(f"No replay checkpoint for {stage}; use --archive.")
    root = a.run_dir / "outputs" / stage
    if not stage.startswith("round"):
        root /= "results"
    found = False
    for name in VINTAGES[stage]:
        z = model_rows(pd.read_csv(root / (name + ".csv")), stage, a.model_id, names)
        if len(z):
            found = True
            print(f"{stage}/{name}.csv")
            print(z.round(5).to_string(index=False))
    if not found:
        p.error("No exact model ID in this vintage. Check the model guide or pass --stage.")


if __name__ == "__main__":
    main()
