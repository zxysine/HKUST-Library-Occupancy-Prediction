"""Replay frozen midnight forecasts for predeclared clock hours, before viewing observations."""
import argparse
import importlib.util
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
import xgboost as xgb

from freeze import A3, CROSS, FLOOR, load_freeze


FLOORS = ["1F", "GF", "LG1", "LG3", "LG4"]


def load_source(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def clock(values):
    dates = pd.to_datetime(values, errors="raise", format="ISO8601")
    if dates.isna().any() or dates.dt.tz is not None:
        raise ValueError("Use nonblank Hong Kong local clock timestamps with no timezone suffix.")
    return dates


def validate_gate(gate, last_archive):
    required = {"bucket_hkt", "available_hkt", "entries"}
    if set(gate.columns) != required:
        raise ValueError("Gate export must contain only bucket_hkt, available_hkt, entries.")
    gate = gate.copy()
    gate["bucket_hkt"] = clock(gate.bucket_hkt)
    gate["available_hkt"] = clock(gate.available_hkt)
    n = pd.to_numeric(gate.entries, errors="raise").astype(float)
    if not np.isfinite(n).all() or (n < 0).any():
        raise ValueError("Gate entries must be finite and nonnegative.")
    if (gate.bucket_hkt != gate.bucket_hkt.dt.floor("h")).any() or (gate.bucket_hkt <= last_archive).any():
        raise ValueError("Post-cutoff Gate must use nonoverlapping hourly buckets.")
    if (gate.available_hkt < gate.bucket_hkt + pd.Timedelta(hours=1)).any():
        raise ValueError("A completed Gate bucket cannot be available before it ends.")
    if gate.duplicated(["bucket_hkt", "available_hkt"]).any():
        raise ValueError("Ambiguous duplicate publication of a Gate bucket.")
    return gate.assign(entries=n).sort_values("available_hkt")


def at_issue(gate, issue):
    seen = gate[(gate.available_hkt <= issue) & (gate.bucket_hkt < issue)].drop_duplicates("bucket_hkt", keep="last")
    return seen.set_index("bucket_hkt").entries


def duration_probs(name, params, calendar):
    index = calendar.index
    blocks = np.searchsorted([8, 12, 14, 18, 20], index.hour, side="right")
    day = (index.dayofweek >= 5).astype(int) * 6
    if name == "D4":
        return params[day + blocks]
    if name == "D3b":
        return params[blocks]
    if name == "D1":
        return np.repeat(params[0], len(index))
    p = calendar.phase
    holiday = calendar.holiday.eq(1)
    interterm = p.eq("interterm")
    stage = np.select([holiday, p.str.contains("classes"), p.str.contains("study_break"), p.str.contains("exams"),
                       interterm & index.month.isin([12, 1, 2]), interterm & index.month.isin([6, 7, 8]),
                       p.isin(["winter_term", "summer_term"])], [5, 0, 1, 2, 3, 4, 6], default=7)
    base = params[day + blocks]
    return expit(np.log(base / (1. - base)) + np.r_[0, params[12:]][stage])


def occupancy(m, p):
    state = 0.
    for a, q in zip(m, p):
        state = state * (1. - q) + a
    return state


class Forecaster:
    def __init__(self, workspace, manifest):
        self.info = load_freeze(workspace, manifest)
        self.root = workspace / "outputs"
        self.a3 = load_source(self.root / A3 / "run.py", "frozen_a3")
        self.archived, _, _ = self.a3.load_data()
        self.parameters = json.loads((self.root / CROSS / "results/departure_final.json").read_text())["fits"]
        self.features = json.loads((self.root / CROSS / "results/a4_details.json").read_text())["A4_features"]
        self.booster = xgb.Booster(params={"nthread": 2})
        self.booster.load_model(self.root / CROSS / "results/A4.json")
        sys.path.insert(0, str(self.root / FLOOR))
        import data
        import models
        self.floor_data, self.floor_models = data, models
        self.methods = [self.info["protocol"]["primary"], *self.info["protocol"]["controls"]]
        self.fits = {}
        for name in {m.rsplit("+", 1)[1] for m in self.methods}:
            with (self.root / FLOOR / f"models/{name}.pkl").open("rb") as f:
                self.fits[name] = pickle.load(f)
        source = pd.read_csv(self.root / A3 / "results/coefficients.csv")
        self.ridge = source[source.model.eq("A3d")]

    def arrivals(self, timestamp, observed):
        index = pd.date_range(self.archived.index[0], timestamp, freq="h")
        a = self.archived.reindex(index)
        a.loc[observed.index] = observed
        calendar = self.a3.make_calendar(index)
        if calendar.population.isna().any():
            raise ValueError("The frozen enrollment context does not cover this horizon.")
        model = self.a3.EntryModel(a, calendar)
        x, names = model.features(family="classes", weeks=8, class_window=90)
        if names != self.features or self.ridge.feature.tolist() != ["intercept", *names]:
            raise ValueError("Arrival feature order differs from the frozen model.")
        fit = (index >= "2023-07-01") & (index < "2025-07-01") & a.notna()
        scale = x[fit].std(axis=0)
        scale[scale < 1e-10] = 1
        coef = self.ridge.standardized_coefficient.to_numpy()
        forecast_ridge = np.maximum(0, coef[0] + ((x - x[fit].mean(axis=0)) / scale) @ coef[1:])
        pos = index >= timestamp.normalize()
        forecast_tree = pd.Series(0.0, index=index)
        forecast_tree.loc[pos] = np.maximum(0, self.booster.predict(xgb.DMatrix(x[pos].astype("float32"), nthread=2)))
        # The unregularized imputer is fit on the same historical slice as in the archived replay.
        filled, _ = model.fit_predict(self.a3.FIT_END, alpha=0, warmup=True)
        past = a.fillna(pd.Series(filled, index=index))
        return calendar, past, {"A4": forecast_tree, "A3d": pd.Series(forecast_ridge, index=index)}

    def predict(self, timestamp, gate, scope):
        issue = timestamp.normalize()
        if issue <= self.archived.index[-1]:
            raise ValueError("Use historical replay for dates within the historical snapshot.")
        if issue < pd.Timestamp(self.info["protocol"]["historical_snapshot_available_hkt"]):
            raise ValueError("The frozen historical Gate snapshot was not yet available at issuance.")
        observed = at_issue(gate, issue)
        threshold = pd.Timedelta(hours=self.info["protocol"]["maximum_anchor_age_hours"])
        anchor = max(observed.index.max(), self.archived.dropna().index[-1]) if len(observed) else self.archived.dropna().index[-1]
        if issue - anchor - pd.Timedelta(hours=1) > threshold:
            raise ValueError("No recent eligible Gate anchor at issuance.")
        calendar, past, forecast = self.arrivals(timestamp, observed)
        buckets = pd.date_range(timestamp - pd.Timedelta(hours=self.info["protocol"]["lookback_hours"]),
                                timestamp - pd.Timedelta(hours=1), freq="h")
        floor_meta = self.floor_data.temporal(pd.DatetimeIndex([timestamp]))
        mask = [[False, False, True, False, False]] if scope == "lg1_only_confirmed" else None
        described = []
        for method in self.methods:
            a, d, f = method.split("+")
            mixed = np.where(buckets < issue, past.loc[buckets], forecast[a].loc[buckets])
            pp = np.array(self.parameters[d]["reported_values"])
            total = occupancy(mixed, duration_probs(d, pp, calendar.loc[buckets]))
            shares, n = self.floor_models.apply_open(self.fits[f].predict(floor_meta, np.array([total])), [total], mask)
            described.append({"target_hkt": timestamp, "issue_hkt": issue, "latest_allowed_gate_hkt": issue,
                              "scope": scope, "freeze_id": self.info["freeze_id"], "model": method, "total": total,
                              **dict(zip(FLOORS, n[0]))})
        return described

    def conditional(self, timestamp, total, scope, f):
        meta = self.floor_data.temporal(pd.DatetimeIndex([timestamp]))
        p = self.fits[f].predict(meta, np.array([total]))
        mask = [[False, False, True, False, False]] if scope == "lg1_only_confirmed" else None
        return self.floor_models.apply_open(p, [total], mask)[1][0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["run-dir", "freeze", "requests", "gate-vintages", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or a.out.with_suffix(".coverage.json").exists():
        raise FileExistsError("Choose a new forecast output path.")
    service = Forecaster(a.run_dir, a.freeze)
    requests = pd.read_csv(a.requests)
    if set(requests.columns) != {"target_hkt", "scope"}:
        raise ValueError("Forecast appointments must contain target_hkt and scope, never the observations.")
    requests["target_hkt"] = clock(requests.target_hkt)
    if (requests.target_hkt != requests.target_hkt.dt.floor("h")).any() or requests.target_hkt.duplicated().any():
        raise ValueError("Forecast appointments require unique nominal hours.")
    gate = validate_gate(pd.read_csv(a.gate_vintages), service.archived.index[-1])
    result = []
    errors = []
    for r in requests.itertuples(index=False):
        if r.scope not in ["five", "lg1_only_confirmed"]:
            raise ValueError("Scope is five or lg1_only_confirmed.")
        try:
            result += service.predict(r.target_hkt, gate, r.scope)
        except ValueError as exc:
            errors.append({"target_hkt": str(r.target_hkt), "reason": str(exc)})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    columns = ["target_hkt", "issue_hkt", "latest_allowed_gate_hkt", "scope", "freeze_id", "model", "total", *FLOORS]
    pd.DataFrame(result, columns=columns).to_csv(a.out, index=False)
    a.out.with_suffix(".coverage.json").write_text(json.dumps({
        "freeze_id": service.info["freeze_id"], "requested": len(requests), "unavailable": errors,
        "issue_rule": "00:00 HKT; extension uses latest completed Gate publication at issue only"}, indent=2) + "\n")


if __name__ == "__main__":
    main()
