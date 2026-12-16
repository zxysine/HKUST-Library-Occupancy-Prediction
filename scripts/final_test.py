"""Score an explicitly authorized independent field test against frozen predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_dates import FLOORS, Forecaster, clock

AUTHORIZATION = "开始跑最终人工测试集"
OBSERVATION_COLUMNS = {"round_id", "nominal_hkt", "actual_start_hkt", "actual_end_hkt", "source_group",
                       "status", "scope", "prior_diagnostic", *FLOORS}
FORECAST_COLUMNS = {"target_hkt", "issue_hkt", "latest_allowed_gate_hkt", "scope", "freeze_id", "model", "total", *FLOORS}


def clean_observations(original, timing_limit):
    if set(original.columns) != OBSERVATION_COLUMNS:
        raise ValueError("Observation CSV columns do not match the field protocol.")
    rows = original.copy()
    rows["nominal_hkt"] = clock(rows.nominal_hkt)
    if rows.round_id.isna().any():
        raise ValueError("Each visit needs a stable opaque round ID.")
    if not rows.source_group.isin(["validation", "test", "trial"]).all():
        raise ValueError("Use validation, test, or trial as source_group.")
    if not rows.prior_diagnostic.astype(str).str.lower().isin(["true", "false"]).all():
        raise ValueError("Declare prior_diagnostic explicitly for every round.")
    rows["prior_diagnostic"] = rows.prior_diagnostic.astype(str).str.lower().eq("true")
    for key in ["actual_start_hkt", "actual_end_hkt"]:
        parsed = pd.to_datetime(rows[key], errors="raise", format="ISO8601")
        if parsed.dt.tz is not None:
            raise ValueError("Survey clocks must be plain local Hong Kong timestamps.")
        rows[key] = parsed
    for key in FLOORS:
        rows[key] = pd.to_numeric(rows[key], errors="raise")
    start, end = rows.actual_start_hkt, rows.actual_end_hkt
    both = start.notna() & end.notna()
    midpoint = start + (end - start) / 2
    offsets = (midpoint - rows.nominal_hkt).dt.total_seconds().abs() / 60
    rows["timing"] = np.where(both, "clock_logged", "nominal_only")
    valid_scope = rows.scope.isin(["five", "lg1_only_confirmed"])
    structural = rows.scope.eq("lg1_only_confirmed")
    closed = [f for f in FLOORS if f != "LG1"]
    invalid_closed = structural & rows[closed].fillna(0).ne(0).any(axis=1)
    rows.loc[structural, closed] = rows.loc[structural, closed].fillna(0)
    y = rows[FLOORS].to_numpy(dtype=float)
    complete = np.isfinite(y).all(axis=1) & (y >= 0).all(axis=1) & (np.mod(y, 1.) == 0).all(axis=1)
    rows["reason"] = np.select(
        [rows.round_id.duplicated(keep=False) | rows.nominal_hkt.duplicated(keep=False),
         rows.source_group.eq("trial"), ~rows.status.eq("complete"), ~valid_scope, invalid_closed, ~complete,
         rows.nominal_hkt.ne(rows.nominal_hkt.dt.floor("h")), both & ((end < start) | (offsets > timing_limit))],
        ["duplicate", "trial", "not_complete", "opening_scope_unknown", "contradictory_clearing",
         "missing_or_invalid_counts", "not_nominal_hour", "timing_mismatch"], default="eligible")
    rows["analysis_group"] = np.where(rows.prior_diagnostic, "prior_diagnostic_supplement", "independent")
    return rows


def clean_forecasts(rows, freeze_id, methods):
    if set(rows.columns) != FORECAST_COLUMNS:
        raise ValueError("Forecast CSV columns do not match the frozen protocol.")
    rows = rows.copy()
    for col in ["target_hkt", "issue_hkt", "latest_allowed_gate_hkt"]:
        rows[col] = clock(rows[col])
    if not rows.freeze_id.eq(freeze_id).all() or not rows.model.isin(methods).all():
        raise ValueError("Prediction source is outside the frozen candidate set.")
    if rows.duplicated(["target_hkt", "model"]).any():
        raise ValueError("Forecast CSV has duplicate model and target pairs.")
    if ((rows.issue_hkt != rows.target_hkt.dt.normalize()) |
        (rows.latest_allowed_gate_hkt > rows.issue_hkt)).any():
        raise ValueError("Forecast publication or Gate cutoff violates midnight information availability.")
    values = rows[["total", *FLOORS]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Forecast counts must be finite and nonnegative.")
    np.testing.assert_allclose(values[:, 1:].sum(axis=1), values[:, 0], rtol=1e-9, atol=1e-8)
    structural = rows.scope.eq("lg1_only_confirmed")
    if rows.loc[structural, [f for f in FLOORS if f != "LG1"]].ne(0).any().any():
        raise ValueError("Forecast places people on a confirmed cleared floor.")
    return rows


def aggregate(errors, groups):
    out = []
    for key, rows in errors.groupby(groups, sort=True, dropna=False):
        p = rows.error.to_numpy()
        out.append({**dict(zip(groups, key)), "n_values": len(p), "n_rounds": rows.round_id.nunique(),
                    "n_dates": rows.date.nunique(), "mae": float(np.mean(np.abs(p))),
                    "rmse": float(np.sqrt(np.mean(p**2))), "bias": float(np.mean(p)),
                    "limited_support": bool(rows.date.nunique() < 5)})
    return out


def evaluate(obs, pred, info, conditional):
    methods = [info["protocol"]["primary"], *info["protocol"]["controls"]]
    checks = clean_observations(obs, info["protocol"]["timing_limit_minutes"])
    checked = clean_forecasts(pred, info["freeze_id"], methods)
    predict_at = checked.set_index(["target_hkt", "model"])
    details = []
    coverage = []
    for _, row in checks[checks.reason.eq("eligible")].iterrows():
        t = row.nominal_hkt
        y = row[FLOORS].to_numpy(dtype=float)
        total = float(y.sum())
        by_model = {}
        for model in methods:
            key = t, model
            by_model[model] = key in predict_at.index and predict_at.loc[key, "scope"] == row.scope
        common = all(by_model.values())
        for model in methods:
            f = model.rsplit("+", 1)[1]
            estimate = np.asarray(conditional(t, total, row.scope, f), dtype=float)
            if not np.isfinite(estimate).all() or (estimate < 0).any() or not np.isclose(estimate.sum(), total):
                raise ValueError("Conditional model violated floor or total constraints.")
            common_fields = {"round_id": row.round_id, "date": str(t.date()), "model": model,
                             "analysis_group": row.analysis_group, "scope": row.scope,
                             "timing": row.timing, "common_forecast": common}
            def add(task, labels, errors):
                details.extend({**common_fields, "task": task, "floor": k, "error": float(e)}
                               for k, e in zip(labels, errors))
            add("known_total_floor", FLOORS, estimate - y)
            available = by_model[model]
            coverage.append({**common_fields, "forecast_available": available})
            if available:
                forecast = predict_at.loc[(t, model)]
                add("total", ["TOTAL"], [forecast.total - total])
                add("end_to_end_floor", FLOORS, forecast[FLOORS].to_numpy(dtype=float) - y)
    output_audit = checks[["round_id", "nominal_hkt", "analysis_group", "timing", "scope", "reason"]]
    if not details:
        return output_audit, pd.DataFrame(coverage), pd.DataFrame(), []
    values = pd.DataFrame(details)
    scopes = {"task_available": values, "matched_all_candidates": values[values.common_forecast],
              "clock_logged_sensitivity": values[values.timing.eq("clock_logged")]}
    summary = []
    for name, z in scopes.items():
        g = ["analysis_group", "scope", "model", "task"]
        groups = aggregate(z, [*g, "floor"]) + [dict(x, floor="MEAN_OVER_FLOORS") for x in
                                                aggregate(z[z.floor.ne("TOTAL")], g)]
        summary.extend(dict(x, sample=name) for x in groups)
    return output_audit, pd.DataFrame(coverage), values, summary


def synthetic():
    obs = pd.DataFrame([{"round_id": "S01", "nominal_hkt": "2026-12-01 16:00:00",
        "actual_start_hkt": "2026-12-01 15:58:00", "actual_end_hkt": "2026-12-01 16:05:00",
        "source_group": "test", "status": "complete", "scope": "five", "prior_diagnostic": False,
        **dict(zip(FLOORS, [10, 18, 22, 20, 30]))}])
    pred = pd.DataFrame([{"target_hkt": "2026-12-01 16:00:00", "issue_hkt": "2026-12-01 00:00:00",
        "latest_allowed_gate_hkt": "2026-12-01 00:00:00", "scope": "five", "freeze_id": "synthetic",
        "model": "A4+D4+F6d", "total": 80, **dict(zip(FLOORS, [8, 14, 18, 16, 24]))}])
    info = {"freeze_id": "synthetic", "protocol": {"primary": "A4+D4+F6d", "controls": [], "timing_limit_minutes": 30}}
    return obs, pred, info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--synthetic", action="store_true")
    for name in ["run-dir", "freeze", "observations", "predictions", "out"]:
        p.add_argument("--" + name, type=Path)
    p.add_argument("--authorization")
    a = p.parse_args()
    if a.synthetic:
        if any([a.observations, a.predictions, a.freeze, a.run_dir, a.out, a.authorization]):
            p.error("Synthetic checks take no input or output paths.")
        obs, pred, info = synthetic()
        _, _, _, stats = evaluate(obs, pred, info, lambda t, n, s, f: [n/5]*5)
        assert any(x["task"]=="total" and x["mae"]==20.0 for x in stats)
        print("Synthetic scoring passed. Manual final test NOT RUN.")
        return
    if a.authorization != AUTHORIZATION:
        p.error("Final test is locked. Obtain explicit user authorization before loading any observations.")
    if not all([a.run_dir, a.freeze, a.observations, a.predictions, a.out]):
        p.error("Final scoring requires all five explicit paths.")
    if a.out.exists():
        raise FileExistsError("Choose a new private score directory. Existing results are preserved.")
    if a.observations.suffix.lower() != ".csv":
        p.error("Supply the authorized standardized observation CSV.")
    f = Forecaster(a.run_dir, a.freeze)
    predictions = pd.read_csv(a.predictions)
    methods = [f.info["protocol"]["primary"], *f.info["protocol"]["controls"]]
    clean_forecasts(predictions, f.info["freeze_id"], methods)
    raw = pd.read_csv(a.observations)
    # Samples on or before the historical cutoff cannot be a prospective field holdout.
    if (clock(raw.nominal_hkt) < pd.Timestamp(f.info["protocol"]["historical_gate_cutoff"]) + pd.Timedelta(days=1)).any():
        raise ValueError("An authorized field round overlaps the historical cutoff.")
    audit, coverage, errors, stats = evaluate(raw, predictions, f.info, f.conditional)
    a.out.mkdir(parents=True)
    audit.to_csv(a.out / "screening.csv", index=False)
    coverage.to_csv(a.out / "coverage.csv", index=False)
    errors.to_csv(a.out / "per_round_errors.csv", index=False)
    (a.out / "summary.json").write_text(json.dumps({"freeze_id": f.info["freeze_id"], "metrics": stats}, indent=2) + "\n")


if __name__ == "__main__":
    main()
