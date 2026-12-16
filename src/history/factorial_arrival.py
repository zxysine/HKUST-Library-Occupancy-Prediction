"""Compare frozen A3d with an XGBoost learner on the same feature matrix."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

SEED = 15342
A3_OPTIONS = dict(family="classes", weeks=8, months=24, alpha=100., class_window=90)
INNER = [
    ("A1", "2024-01-01", "2024-04-01"),
    ("A2", "2024-07-01", "2024-10-01"),
    ("A3", "2025-01-01", "2025-04-01"),
]
CONFIGS = [
    # max_depth, learning_rate, min_child_weight, subsample, colsample, L1, L2, max rounds
    (2,.04,12,1.,1.,0.,8.,500),
    (2,.08,24,.85,.80,1.,12.,400),
    (3,.025,6,.85,.85,0.,3.,700),
    (3,.04,18,.8,1.,.5,5.,600),
    (3,.06,30,1.,.8,2.,15.,500),
    (4,.035,10,.85,.8,1.,6.,600),
    (4,.055,24,.8,.8,2.,15.,500),
    (4,.025,35,1.,1.,0.,20.,700),
    (5,.03,20,.8,.8,1.,12.,600),
    (5,.06,40,.9,.9,3.,25.,450),
    (6,.025,30,.8,.75,2.,15.,650),
    (6,.05,55,.85,.85,5.,30.,500),
]
KEYS = ["max_depth","learning_rate","min_child_weight","subsample","colsample_bytree","reg_alpha","reg_lambda","n_estimators"]


def observed_mae(y, pred):
    return np.abs(y - np.maximum(0., pred)).mean()


def booster(config, train, rounds, stopping=None):
    params = dict(zip(KEYS, config))
    params.pop("n_estimators")
    params.update(objective="reg:squarederror",tree_method="hist",eval_metric="mae",seed=SEED,nthread=2)
    return xgb.train(params, train, num_boost_round=rounds,
                     evals=[(stopping,"early_stop")] if stopping is not None else (),
                     early_stopping_rounds=28 if stopping is not None else None, verbose_eval=False)


def matrix(x, y=None):
    return xgb.DMatrix(x,label=y,nthread=2)


def ridge_without_last_snapshot(x, y, train):
    keep = x[train]
    mean, std = keep.mean(axis=0), keep.std(axis=0)
    std[std < 1e-10] = 1.
    matrix = np.c_[np.ones(train.sum()), (keep-mean)/std]
    pen = np.eye(matrix.shape[1])*100
    pen[0,0] = 0
    coef = np.linalg.solve(matrix.T @ matrix + pen, matrix.T @ y[train])
    return np.maximum(0, coef[0] + ((x-mean)/std)@coef[1:])


def fit_arrival(prior, actual, calendar, frozen, out, smoke=False):
    model = prior.EntryModel(actual, calendar)
    frozen_reproduced, coefficients = model.fit_predict(prior.FIT_END, **A3_OPTIONS)
    np.testing.assert_allclose(frozen_reproduced, frozen.A3d.to_numpy(), rtol=1e-10, atol=1e-8)
    original = pd.read_csv(Path(prior.RESULTS)/"coefficients.csv")
    original = original[original.model.eq("A3d")]
    assert original.feature.to_list() == coefficients.feature.to_list()
    np.testing.assert_allclose(original.standardized_coefficient, coefficients.standardized_coefficient,
                               rtol=1e-10, atol=1e-8)
    x, features = model.features(family="classes", weeks=8, class_window=90)
    # The primary comparison uses the identical retrospective design.
    # The parallel no-enrollment sensitivity removes uncertain publication timing.
    y = actual.to_numpy()
    t = actual.index
    has = actual.notna().to_numpy()
    d = np.array(features) != "student_population"
    x = x.astype("float32")
    x_audited = x[:, d].copy()
    rows = []
    config_rows = list(enumerate(CONFIGS[:1] if smoke else CONFIGS))
    tuning_folds = INNER[-1:] if smoke else INNER
    # The external calendar/Ridge validation dates are not used for A4 tuning.
    # An inner tail block chooses round count; the following untouched fold
    # compares configurations. All are earlier than the common fit cutoff.
    def trial(i,config):
        for fold, begin, end in tuning_folds:
            cutoff = pd.Timestamp(begin)
            tail = cutoff-pd.Timedelta(days=35)
            start = max(prior.FIT_START,cutoff-pd.DateOffset(months=24))
            fit = has & (t >= start) & (t < tail)
            stopping = has & (t >= tail) & (t < cutoff)
            train = fit|stopping
            test = has & (t>=cutoff) & (t<end)
            blocks = 40 if smoke else config[-1]
            early = booster(config,matrix(x[fit],y[fit]),blocks,matrix(x[stopping],y[stopping]))
            rounds = early.best_iteration + 1
            train_data = matrix(x[train],y[train])
            estimate = booster(config,train_data,rounds)
            score = observed_mae(y[test],estimate.predict(matrix(x[test])))
            rows.append({"config":i,"fold":fold,"fit_start":str(start.date()),"early_start":str(tail.date()),
                         "val_start":begin,"val_end_exclusive":end,"n":int(test.sum()),"train_n":int(train.sum()),
                         "eligible_mae":score,"train_mae":observed_mae(y[train],estimate.predict(train_data)),
                         "rounds":rounds,**dict(zip(KEYS,config))})
        print(f"A4 configuration {i+1} ready",flush=True)

    def pick():
        trials = pd.DataFrame(rows)
        rank = trials.assign(ae=trials.eligible_mae*trials.n).groupby("config")[["ae","n"]].sum()
        return trials, int((rank.ae/rank.n).idxmin())

    for i,config in config_rows:
        trial(i,config)
    trials,choice = pick()
    trial_configs = dict(config_rows)
    extension = None
    reached = trials[trials.config.eq(choice)]
    if not smoke and int((reached.rounds>=reached.n_estimators-1).sum())>=2:
        previous = trial_configs[choice]
        extension = len(trial_configs)
        trial_configs[extension] = (*previous[:-1],2*previous[-1])
        trial(extension,trial_configs[extension])
        trials,choice = pick()
    rounds = int(np.median(trials[trials.config.eq(choice)].rounds))
    config = trial_configs[choice]
    fit = has & (t>=pd.Timestamp("2023-07-01")) & (t<prior.FIT_END)
    best = booster(config,matrix(x[fit],y[fit]),rounds)
    prediction = np.maximum(0.,best.predict(matrix(x)).astype(float))
    audited = booster(config,matrix(x_audited[fit],y[fit]),rounds)
    results = frozen[["A0","A1","A2","A3a","A3b","A3c","A3d"]].copy()
    results["A4"] = prediction
    results["A3d_no_enrollment"] = ridge_without_last_snapshot(x_audited.astype("float64"),y,fit)
    results["A4_no_enrollment"] = np.maximum(0.,audited.predict(matrix(x_audited)).astype(float))
    raw_gain = best.get_score(importance_type="total_gain")
    importance = pd.DataFrame({"feature":features,"gain":[raw_gain.get(f"f{i}",0.) for i in range(len(features))]})
    importance["percent"] = importance.gain/importance.gain.sum()*100
    importance = importance.sort_values("gain",ascending=False)
    meta = {"config":choice,"cap_extension_configuration":extension,"chosen_rounds":rounds,"training_rows":int(fit.sum()),
            "fit_begin":"2023-07-01","fit_end_exclusive":"2025-07-01","A3d_features":features,
            "A4_features":features,"parameters":dict(zip(KEYS,config)),
            "A3d_replayed_max_abs":float(np.max(np.abs(frozen_reproduced-frozen.A3d))),
            "refit_train_mae":{m:float(observed_mae(y[fit],results.loc[fit,m].to_numpy()))
                               for m in ["A3d","A4","A3d_no_enrollment","A4_no_enrollment"]}}
    if not smoke:
        trials.assign(selected=trials.config.eq(choice)).to_csv(out/"a4_tuning.csv",index=False)
        importance.to_csv(out/"a4_importance.csv",index=False)
        best.save_model(out/"A4.json")
        audited.save_model(out/"A4_no_enrollment.json")
        (out/"a4_details.json").write_text(json.dumps(meta,indent=2))
    return results, meta
