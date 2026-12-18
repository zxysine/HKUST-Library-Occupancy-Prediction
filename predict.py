"""Print the frozen primary HKUST Library forecast for one Hong Kong hour."""
import argparse
from datetime import datetime
import math
from pathlib import Path
import re
import sys
import tomllib


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / ".local/predict.toml"
GATE_COLUMNS = ["bucket_hkt", "available_hkt", "entries"]


def read_target():
    while True:
        day = input("Date (YYYY-MM-DD, Hong Kong time): ").strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
            try:
                datetime.strptime(day, "%Y-%m-%d")
                break
            except ValueError:
                pass
        print("Enter a valid date, such as 2026-12-17.")
    while True:
        hour = input("Hour (HH:00, 24-hour clock): ").strip()
        if re.fullmatch(r"(?:[01]\d|2[0-3]):00", hour):
            return datetime.fromisoformat(f"{day} {hour}")
        print("Enter a whole hour, such as 16:00.")


def forecast(target, config_path):
    if not config_path.is_file():
        raise ValueError(f"Forecast setup is missing. Ask the project maintainer to create {config_path}.")
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    paths = {key: config_path.parent / config[key] for key in ("run_dir", "freeze", "gate_vintages")}

    import pandas as pd

    sys.path.insert(0, str(ROOT / "scripts"))
    from forecast_dates import FLOORS, Forecaster, clock, validate_gate

    service = Forecaster(paths["run_dir"], paths["freeze"])
    gate_path = paths["gate_vintages"]
    gate_rows = pd.read_csv(gate_path) if gate_path.is_file() else pd.DataFrame(columns=GATE_COLUMNS)
    gate = validate_gate(gate_rows, service.archived.index[-1])
    scope = "five"
    if "opening_scopes" in config:
        opening = pd.read_csv(config_path.parent / config["opening_scopes"])
        if set(opening.columns) != {"target_hkt", "scope"}:
            raise ValueError("Opening hours must have target_hkt and scope columns.")
        opening["target_hkt"] = clock(opening.target_hkt)
        if opening.target_hkt.duplicated().any() or not opening.scope.isin(["five", "lg1_only_confirmed"]).all():
            raise ValueError("Provide one valid opening scope per timestamp.")
        scope = opening.set_index("target_hkt").scope.get(target, "five")
    try:
        rows = service.predict(pd.Timestamp(target), gate, scope)
    except ValueError as exc:
        if str(exc) == "No recent eligible Gate anchor at issuance.":
            raise ValueError("No recent Gate snapshot was available by midnight Hong Kong time for that date.") from exc
        raise
    primary = next(row for row in rows if row["model"] == service.info["protocol"]["primary"])
    return primary, FLOORS


def print_forecast(target, row, floors):
    values = [row[floor] for floor in floors]
    counts = [math.floor(value) for value in values]
    total = round(row["total"])
    # Give the remaining people to the floors with the largest fractional parts.
    order = sorted(range(len(floors)), key=lambda i: values[i] - counts[i], reverse=True)
    for index in order[:total - sum(counts)]:
        counts[index] += 1
    print(f"\nEstimated occupancy for {target:%Y-%m-%d %H:%M} HKT")
    scope = "LG1 only (confirmed)" if row["scope"] == "lg1_only_confirmed" else "all five floors"
    print(f"Opening scope: {scope}")
    for floor, count in zip(floors, counts):
        print(f"{'G/F' if floor == 'GF' else floor:<6} {count:>5}")
    print(f"{'Total':<6} {total:>5}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Override the local setup file.")
    args = parser.parse_args()
    try:
        target = read_target()
        row, floors = forecast(target, args.config)
        print_forecast(target, row, floors)
    except (EOFError, KeyboardInterrupt):
        print("\nForecast cancelled.", file=sys.stderr)
        return 1
    except ImportError as exc:
        print(f"Forecast unavailable: {exc}. Install the packages in requirements.txt.", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError) as exc:
        print(f"Forecast unavailable: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
