"""Controlled departure comparison. Historical inputs only; see REPORT.html."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import least_squares

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
A3 = ROOT.parent / "a3_20261117"
OUT = ROOT / "results"
SEED = 20261215
MODELS = {
    "D1": ["all"],
    "D2": ["weekday", "weekend"],
    "D3a": ["00–08", "08–18", "18–24"],
    "D3b": ["00–08", "08–12", "12–14", "14–18", "18–20", "20–24"],
}
LAYOUT = {
    "1F": ("1F", 1, 1), "GF (Exclude IC)": ("GF", 1, 1), "GF (IC)": ("GF", 3, 3),
    "LG1 (LC)": ("LG1", 7, 6), "LG1 (Media)": ("LG1", 1, 1),
    "LG3": ("LG3", 1, 1), "LG4": ("LG4", 2, 2),
}
FLOORS = ["1F", "GF", "LG1", "LG3", "LG4"]
VALIDATION = [("V1", "2025-07-01", "2025-10-01"), ("V2", "2025-10-01", "2026-01-01")]
BACKTEST = [("H1", "2026-01-01", "2026-04-01"), ("H2", "2026-04-01", "2026-07-01"),
            ("H3", "2026-07-01", "2026-09-30"), ("H4", "2026-09-30", "2026-11-17")]
LAMBDAS = [0., .01, .1, 1.]
LOOKBACK = 168


def previous_round():
    spec = importlib.util.spec_from_file_location("prior_a3", A3 / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path):
    return pd.DataFrame(json.loads(path.read_text())["result"][0]["data"])


def aggregate_floors(rows):
    rows = rows.copy()
    rows["timestamp"] = pd.to_datetime(rows.timestamp)
    assert not rows.duplicated(["timestamp", "floor"]).any()
    selected = rows[rows.floor.isin(LAYOUT)].copy()
    expected = pd.DataFrame.from_dict(LAYOUT, orient="index", columns=["level", "expected", "numeric"])
    selected = selected.join(expected, on="floor")
    good = (selected.rows.eq(selected.expected) & selected.areas.eq(selected.expected) &
            selected.numeric_rows.eq(selected.numeric) & selected.people.ge(0))
    counts = selected.where(good).groupby(["timestamp", "level"]).people.sum(min_count=1).unstack()
    good_count = selected.loc[good].groupby("timestamp").size().reindex(counts.index, fill_value=0)
    counts["five"] = counts[FLOORS].sum(axis=1, min_count=len(FLOORS)).where(good_count.eq(len(LAYOUT)))
    return counts


def load():
    prior = previous_round()
    actual, calendar, old = prior.load_data()
    frozen = pd.read_csv(A3 / "results/entry_predictions.csv", parse_dates=["timestamp"]).set_index("timestamp")
    assert frozen.index.equals(actual.index) and actual.index[-1] == pd.Timestamp("2026-11-16 23:00")
    assert frozen.actual.equals(actual) and frozen.A3d.equals(frozen.A3_selected)
    history, provenance = prior.historical_imputation(prior.EntryModel(actual, calendar))
    rows = pd.concat([read_json(ROOT / "data" / f"floor_{y}.json") for y in range(2023, 2027)])
    rows.timestamp = pd.to_datetime(rows.timestamp)
    assert rows.timestamp.max() < prior.DATA_END
    floors = aggregate_floors(rows)
    gross = rows.groupby("timestamp").agg(gross=("people", "sum"), rows=("rows", "sum"),
                                         numeric=("numeric_rows", "sum"), labels=("floor", "size"))
    audit = floors.join(gross, how="outer").join(old[["people", "rows", "floors", "numeric_rows",
                                                     "main_time", "primary_eligible"]].add_prefix("old_"))
    audit["same_frozen_snapshot"] = (audit.gross.eq(audit.old_people) & audit.rows.eq(audit.old_rows) &
                                     audit.numeric.eq(audit.old_numeric_rows) & audit.labels.eq(audit.old_floors))
    audit["status"] = np.select(
        [~audit.same_frozen_snapshot, audit.five.isna(), audit.five.eq(0), audit.index < prior.FIT_START],
        ["differs_from_frozen_totals_or_schema", "incomplete_five", "unverified_five_zero", "warmup"],
        default="eligible")
    # The regular G/F schedule is a coverage flag, not evidence that a given
    # historical day kept those hours. Out-of-schedule zero floors stay in scope.
    idx = audit.index
    opens = np.select([idx.dayofweek < 5, idx.dayofweek == 5], [8, 9], default=10)
    closes = np.where(idx.dayofweek < 5, 23, 21)
    audit["usual_g_open"] = (idx.hour >= opens) & (idx.hour < closes)
    audit["only_lg1_positive"] = audit.five.gt(0) & audit.five.eq(audit.LG1)
    audit["coverage_flag"] = audit.status.eq("eligible") & audit.usual_g_open & audit.only_lg1_positive
    labels = audit[audit.status.eq("eligible")].copy()
    labels = labels.join(calendar[["phase", "holiday", "G_reference_open", "G_reference_applicable"]])
    labels["day_type"] = np.where(labels.index.dayofweek < 5, "weekday", "weekend")
    labels["stage"] = np.select(
        [labels.holiday.eq(1), labels.phase.str.contains("classes"), labels.phase.str.contains("study_break"),
         labels.phase.str.contains("exams"), labels.phase.str.contains("term") & labels.phase.ne("interterm")],
        ["holiday_break", "teaching", "study", "exam", "winter_summer_teaching"], default="holiday_break")
    labels["opening_reference"] = np.select(
        [labels.G_reference_applicable.ne(1), labels.G_reference_open.eq(1)],
        ["unknown", "G_open"], default="G_closed")
    return prior, actual, calendar, frozen, history, provenance, audit, labels


def groups(name, t):
    if name == "D1":
        return np.zeros(len(t), dtype=np.int64)
    if name == "D2":
        return (t.dayofweek >= 5).astype(np.int64)
    boundaries = [8, 18] if name == "D3a" else [8, 12, 14, 18, 20]
    return np.searchsorted(boundaries, t.hour, side="right")


@njit
def simulate(inputs, bins, p, initial):
    """Inputs and bins run from oldest to newest hourly bucket."""
    n, length = inputs.shape
    value = np.full(n, initial)
    gradient = np.zeros((n, len(p)))
    for i in range(n):
        for j in range(length):
            b = bins[i, j]
            survival = 1. - p[b]
            for k in range(len(p)):
                gradient[i, k] *= survival
            gradient[i, b] -= value[i]
            value[i] = survival * value[i] + inputs[i, j]
    return value, gradient


class Design:
    def __init__(self, index, observed, history, forecast):
        self.index = index
        self.observed = observed.to_numpy()
        self.history = history
        self.forecast = forecast
        self.group_index = {m: groups(m, index) for m in MODELS}

    def matrices(self, times, shift=0):
        positions = self.index.get_indexer(times)
        midnight = self.index.get_indexer(times.normalize())[:, None]
        ids = positions[:, None] - LOOKBACK + shift + np.arange(LOOKBACK)
        assert np.all(positions >= 0) and ids.min() >= 0 and ids.max() < len(self.index)
        actual = self.history[ids]
        forecast = np.where(ids >= midnight, self.forecast[ids], actual)
        assert np.isfinite(actual).all() and np.isfinite(forecast).all()
        raw = self.observed[ids]
        return actual, forecast, {m: a[ids] for m, a in self.group_index.items()}, np.isnan(raw).sum(axis=1)


def fit(x, bins, truth, k, center, shrink, rng, all_starts=True):
    scale = 1000.
    weight = np.sqrt(len(truth) * shrink / k)
    last = {}

    def values(p):
        if "p" not in last or not np.array_equal(last["p"], p):
            prediction, jac = simulate(x, bins, p, 0.)
            last.update(p=p.copy(), prediction=prediction, jac=jac)
        return last["prediction"], last["jac"]

    def residual(p):
        pred, _ = values(p)
        return np.r_[(pred-truth)/scale, weight*(p-center)]

    def derivative(p):
        _, jac = values(p)
        return np.vstack([jac/scale, np.eye(k)*weight])

    starts = [np.full(k, center)]
    if all_starts:
        starts += [np.full(k, .16), np.full(k, .84), rng.uniform(.10, .95, k), rng.uniform(.10, .95, k)]
    solutions = [least_squares(residual, np.clip(p, .000001, .999999), jac=derivative,
                               bounds=(0., 1.), max_nfev=150, ftol=1e-9, xtol=1e-9, gtol=1e-9)
                 for p in starts]
    wins = sorted((res for res in solutions if res.success), key=lambda res: res.cost)
    if not wins:
        raise RuntimeError("Departure least squares did not converge")
    best = wins[0]
    pred, jac = simulate(x, bins, best.x, 0.)
    singular = np.linalg.svd(jac, compute_uv=False)
    near = [res.x for res in wins if res.cost <= best.cost + 1e-7 * max(best.cost, 1)]
    info = {
        "train_n": len(truth), "train_mae": np.abs(pred-truth).mean(), "train_rmse": np.sqrt(np.mean((pred-truth)**2)),
        "lambda": shrink, "jac_rank": np.linalg.matrix_rank(jac),
        "jac_condition": singular[0]/singular[-1] if singular[-1] > 1e-12 else np.inf,
        "starts": len(starts), "converged": len(wins),
        "max_cost_gap": max(sol.cost for sol in wins)-best.cost,
        "max_near_opt_p_range": np.ptp(near, axis=0).max(),
    }
    parameter_info = [{"direct_n": int(np.sum(np.abs(jac[:, i]) >= 10.)),
                       "jac_norm": np.linalg.norm(jac[:, i]),
                       "bound": bool(p < 1e-6 or p > 1-1e-6)}
                      for i, p in enumerate(best.x)]
    return best.x, info, parameter_info


def measures(residual):
    return {"n": len(residual), "MAE": np.mean(np.abs(residual)), "RMSE": np.sqrt(np.mean(residual**2)),
            "Bias": np.mean(residual)}


def summaries(predictions, dimensions):
    records = []
    for slice_name, column in dimensions.items():
        frames = [("all", predictions)] if column is None else predictions.groupby(column, sort=True)
        for value, part in frames:
            for experiment, inputs in part.groupby("experiment"):
                base = inputs[inputs.model.eq("D1")].error.to_numpy()
                baseline = measures(base)["MAE"]
                for model, model_rows in inputs.groupby("model"):
                    assert len(model_rows) == len(base)
                    metrics = measures(model_rows.error.to_numpy())
                    records.append({"slice": slice_name, "value": value, "experiment": experiment, "model": model,
                                    **metrics, "MAE_gain_pct": 100*(1-metrics["MAE"]/baseline) if baseline else np.nan})
    return pd.DataFrame(records)


def scripted_checks():
    x = np.array([[12., 7., 9.]])
    g = np.array([[0, 1, 1]])
    p = np.array([.25, .5])
    val, jac = simulate(x, g, p, 10.)
    assert np.allclose(val, [17.375])
    assert np.allclose(simulate(x, g, np.zeros(2), 0.)[0], [28.])
    assert np.allclose(simulate(x, g, np.ones(2), 99.)[0], [9.])
    for i in range(2):
        epsilon = np.eye(2)[i]*1e-6
        centered = (simulate(x, g, p+epsilon, 10.)[0] - simulate(x, g, p-epsilon, 10.)[0])/2e-6
        assert np.allclose(jac[:, i], centered)
    t = pd.DatetimeIndex(["2026-11-06 23:00", "2026-11-07 00:00", "2026-11-07 08:00"])
    assert groups("D2", t).tolist() == [0, 1, 1] and groups("D3b", t).tolist() == [5, 0, 1]


def main(smoke=False, all_labels=False):
    scripted_checks()
    prior, actual, calendar, frozen, history, provenance, audit, labels = load()
    if not all_labels:
        labels = labels[~labels.coverage_flag].copy()
    design = Design(actual.index, actual, history, frozen.A3d.to_numpy())
    x, x_forecast, bins, missing = design.matrices(labels.index)
    truth = labels.five.to_numpy()
    dates = labels.index
    labels["missing_168"] = missing
    latest = ("all_history", "2026-11-17", "2026-11-17")
    anchors = ("anchor", "2026-01-01", "2026-11-17")
    rng = np.random.default_rng(SEED)
    tuning_rows, param_rows, fit_rows, pred_frames, spec_rows = [], [], [], [], []
    validation_fits = {}
    sensitivity_rows = []
    chosen = {m: 0. for m in MODELS}

    def split(start, stop):
        return dates < start, (dates >= start) & (dates < stop)

    # Choose shrinkage independently for each time model on the two 2025 validation blocks.
    for fold, begin, end in VALIDATION:
        train, evaluate = split(begin, end)
        if smoke:
            evaluate &= dates < pd.Timestamp(begin) + pd.Timedelta(days=10)
        p1, _, _ = fit(x[train], bins["D1"][train], truth[train], 1, .625, 0., rng, not smoke)
        for m in MODELS:
            for lam in LAMBDAS if m.startswith("D3") and not smoke else [0.]:
                p, _, _ = fit(x[train], bins[m][train], truth[train], len(MODELS[m]), p1[0], lam, rng, not smoke)
                validation_fits[fold, m, lam] = p
                end_pred = simulate(x_forecast[evaluate], bins[m][evaluate], p, 0.)[0]
                tuning_rows.append({"fold": fold, "model": m, "lambda": lam, **measures(end_pred-truth[evaluate])})
    tuning = pd.DataFrame(tuning_rows)
    for m in MODELS:
        part = tuning[tuning.model.eq(m)]
        ranking = part.assign(absolute=part.MAE*part.n).groupby("lambda")[["absolute", "n"]].sum()
        chosen[m] = float((ranking.absolute/ranking.n).idxmin())
    if smoke:
        print(tuning.to_string(index=False))
        print(f"main_labels={len(labels)} dates={len(labels.index.normalize().unique())}")
        return

    for fold, begin, end in VALIDATION + BACKTEST + [anchors, latest]:
        train, evaluate = split(begin, end)
        spec_rows.append({"fold": fold, "fit_start": str(prior.FIT_START.date()), "fit_end_exclusive": begin,
                          "score_end_exclusive": end, "train_n": int(train.sum()), "n": int(evaluate.sum())})
        p1, _, _ = fit(x[train], bins["D1"][train], truth[train], 1, .625, 0., rng)
        folded = {}
        for m, measure_bins in bins.items():
            k, lam = len(MODELS[m]), chosen[m]
            p, info, par_info = fit(x[train], measure_bins[train], truth[train], k, p1[0], lam, rng)
            if fold in {"V1", "V2"}:
                assert np.allclose(p, validation_fits[fold, m, lam], atol=1e-4)
            folded[m] = p
            fit_rows.append({"fold": fold, "model": m, **info})
            param_rows.extend({"fold": fold, "model": m, "parameter": name, "p": value, **par}
                              for name, value, par in zip(MODELS[m], p, par_info))
        if not evaluate.any():
            continue
        folded["D1_previous"] = np.array([.625])
        selected = labels.loc[evaluate]
        for m, p in folded.items():
            key = "D1" if m == "D1_previous" else m
            z = bins[key][evaluate]
            for experiment, xx in [("actual", x), ("A3d", x_forecast)]:
                pred, _ = simulate(xx[evaluate], z, p, 0.)
                frame = selected.assign(fold=fold, model=m, experiment=experiment, predicted=pred, error=pred-truth[evaluate],
                                        hour=selected.index.hour)
                pred_frames.append(frame)
            if fold == "anchor" and m in MODELS:
                common = selected.index[(selected.index.hour != 0) & (selected.index.hour != 23)]
                for shift in [-1, 0, 1]:
                    xs, fs, gs, _ = design.matrices(common, shift=shift)
                    for experiment, inputs in [("actual", xs), ("A3d", fs)]:
                        projected = simulate(inputs, gs[m], p, 0.)[0]
                        sensitivity_rows.append({"model":m, "experiment":experiment, "diagnostic":"headcount_hour_shift",
                            "value":shift, **measures(projected-selected.loc[common].five.to_numpy())})
                fitted = simulate(x_forecast[evaluate], z, p, 0.)[0]
                seeded = simulate(x_forecast[evaluate], z, p, 2000.)[0]
                sensitivity_rows.append({"model":m, "experiment":"A3d", "diagnostic":"initial_population",
                    "value":2000, **measures(seeded-fitted)})

    preds = pd.concat(pred_frames).rename_axis("timestamp").reset_index()
    vals = preds[preds.fold.isin([f[0] for f in VALIDATION])]
    hist = preds[preds.fold.isin([f[0] for f in BACKTEST])]
    anchor = preds[preds.fold.eq("anchor")]
    dims = {"overall": None, "day_type": "day_type", "hour": "hour", "stage": "stage",
            "fold": "fold", "opening": "opening_reference", "main_time": "old_main_time"}
    for name, df in [("validation", vals), ("rolling_historical", hist), ("fixed_historical", anchor)]:
        summaries(df, dims).to_csv(OUT / f"{name}_metrics.csv", index=False)
    complete = hist[hist.missing_168.eq(0)]
    if len(complete):
        summaries(complete, {"overall": None, "hour": "hour"}).to_csv(OUT / "complete_entry_metrics.csv", index=False)
    historical_bridge(preds)
    typical_curves(design, labels, calendar, param_rows)
    error_decomposition(hist).to_csv(OUT / "error_decomposition.csv", index=False)
    pd.DataFrame(param_rows).to_csv(OUT / "parameters.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(OUT / "fit_diagnostics.csv", index=False)
    pd.DataFrame(spec_rows).to_csv(OUT / "folds.csv", index=False)
    pd.DataFrame(sensitivity_rows).to_csv(OUT / "sensitivity.csv", index=False)
    tuning.assign(chosen=tuning.apply(lambda row: row["lambda"] == chosen[row.model], axis=1)).to_csv(
        OUT / "shrinkage_validation.csv", index=False)
    preds[["timestamp", "fold", "model", "experiment", "five", "predicted", "error", "hour", "day_type", "stage",
           "missing_168", "opening_reference", "old_main_time"]].to_csv(OUT / "predictions.csv", index=False)
    audit.to_csv(OUT / "target_audit.csv", index_label="timestamp")
    source_files = [A3 / "run.py", A3 / "results/entry_predictions.csv", A3 / "results/occupancy_predictions.csv",
                    *[A3 / "data" / f for f in ("context.json", "holidays.json", "calendar_periods.json")],
                    *sorted((A3 / "data").glob("gate_20*.json")), *sorted((A3 / "data").glob("headcount_20*.json")),
                    *sorted((ROOT / "data").glob("floor_20*.json"))]
    record = {"seed":SEED, "coverage_rule": "all structural rows" if all_labels else "usual-hours LG1-only flags excluded", "lambda":chosen, "imputation":provenance, "history_hours":LOOKBACK,
              "history_end":"2026-11-16", "inputs_sha256":{
                  str(f.relative_to(ROOT.parent)): hashlib.sha256(f.read_bytes()).hexdigest() for f in source_files}}
    (OUT / "run_details.json").write_text(json.dumps(record, indent=2))
    print(summaries(hist, {"overall":None}).to_string(index=False), flush=True)


def historical_bridge(preds):
    old_p = pd.read_csv(A3 / "results/occupancy_predictions.csv", parse_dates=["timestamp"])
    mask = old_p.split.eq("historical") & old_p.weekly_headcount.notna()
    old_p = old_p.loc[mask, ["timestamp", "actual", "A3_selected_D1"]]
    records = [{"model":"D1_original_173", "target":"old_full", **measures(old_p.A3_selected_D1-old_p.actual)}]
    old_common = preds[preds.fold.eq("anchor") & preds.experiment.eq("A3d")].merge(old_p, on="timestamp")
    original = old_common[old_common.model.eq("D1_previous")]
    assert np.allclose(original.predicted, original.A3_selected_D1)
    records += [{"model":"D1_original_matched", "target":"old_full", **measures(original.predicted-original.actual)}]
    rolling = preds[preds.fold.isin([f[0] for f in BACKTEST]) & preds.experiment.eq("A3d")].merge(old_p, on="timestamp")
    for procedure, frame in [("fixed_pre2026", old_common), ("rolling", rolling)]:
        for model, part in frame.groupby("model"):
            records.append({"model":model, "target":"five", "procedure":procedure, **measures(part.error.to_numpy())})
    pd.DataFrame(records).to_csv(OUT / "legacy_bridge.csv", index=False)


def typical_curves(design, labels, calendar, params):
    frame = pd.DataFrame(params)
    days = labels[labels.index.year == 2026].copy()
    days["date"] = days.index.normalize()
    frames = []
    for scenario, selected in [("Teaching weekday", days.stage.eq("teaching") & days.day_type.eq("weekday")),
                               ("Weekend", days.day_type.eq("weekend") & days.stage.eq("teaching")),
                               ("Exam day", days.stage.eq("exam") & days.day_type.eq("weekday"))]:
        dates = days[selected & (days.index.hour == 16)].date.drop_duplicates().sort_values()
        date = dates.iloc[len(dates)//2]
        t = pd.date_range(date, periods=24, freq="h")
        fold = next(label for label, begin, end in BACKTEST if pd.Timestamp(begin) <= date < pd.Timestamp(end))
        x, xf, g, _ = design.matrices(t)
        for m in MODELS:
            p = frame[frame.fold.eq(fold) & frame.model.eq(m)].p.to_numpy()
            for exp, inp in [("A3d", xf), ("actual", x)]:
                curve = simulate(inp, g[m], p, 0.)[0]
                frames.append(pd.DataFrame({"timestamp":t, "scenario":scenario, "fold":fold, "model":m,
                    "experiment":exp, "predicted":curve, "observed":labels.five.reindex(t).to_numpy()}))
    pd.concat(frames).to_csv(OUT / "typical_curves.csv", index=False)


def error_decomposition(hist):
    pivot = hist.pivot(index=["timestamp", "model"], columns="experiment", values="error").reset_index()
    rows = []
    for model, part in pivot.groupby("model"):
        departure = part.actual.to_numpy()
        inflow = part.A3d.to_numpy()-departure
        rows.append({"model":model, "n":len(part), "MSE_actual":np.mean(departure**2),
            "MSE_entry_contribution":np.mean(inflow**2), "cross_term":2*np.mean(departure*inflow),
            "MSE_end_to_end":np.mean(part.A3d**2), "entry_effect_bias":np.mean(inflow),
            "entry_effect_MAE":np.mean(np.abs(inflow)), "fraction_opposite_sign":np.mean(inflow*departure < 0),
            "fraction_absolute_error_reduced":np.mean(np.abs(part.A3d)<np.abs(departure))})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--all-labels", action="store_true", help="Sensitivity retaining usual-hours LG1-only labels.")
    args = parser.parse_args()
    if args.all_labels:
        OUT = OUT / "unfiltered"
    OUT.mkdir(exist_ok=True, parents=True)
    main(args.smoke, args.all_labels)
