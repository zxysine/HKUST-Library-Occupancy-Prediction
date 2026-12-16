"""Frozen public snapshots and inference-time-only metadata."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
A3 = ROOT.parent / "a3_20261117"
OLD = ROOT.parent / "departure_20261215"
AD = ROOT.parent / "factorial_20261215"
FLOORS = ["1F", "GF", "LG1", "LG3", "LG4"]
SOURCES = ["A4+D4", "A4+D5", "A3d+D3b"]
CUTOFF = pd.Timestamp("2026-11-17")
FOLDS = [("V1","2025-01-01","2025-04-01"),("V2","2025-04-01","2025-07-01"),
         ("V3","2025-07-01","2025-10-01"),("V4","2025-10-01","2026-01-01")]
HIST = ("H","2026-01-01","2026-11-17")
TIMES = [15,16,18,20,22]
STAGES = ["teaching","study","exam","holiday","short_term","other"]


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def temporal(t):
    a3=module(A3/"run.py","f_prior_arrival")
    t=pd.DatetimeIndex(t)
    cal=a3.make_calendar(t)
    exams=cal.phase.str.endswith("_exams")
    study=cal.phase.str.endswith("_study_break")
    inter=cal.phase.eq("interterm")
    teaching=cal.phase.isin(["fall_classes","spring_classes"]) & cal.holiday.eq(0)
    winter=inter & t.month.isin([12,1,2])
    summer=inter & t.month.isin([6,7,8])
    stage=np.select([cal.holiday.eq(1),teaching,study,exams,winter|summer,cal.phase.isin(["winter_term","summer_term"])],
                    ["holiday","teaching","study","exam","holiday","short_term"],default="other")
    dow=t.dayofweek
    hour=t.hour+t.minute/60
    begin=np.where(dow<5,8,np.where(dow==5,9,10))
    end=np.where(dow<5,23,21)
    holiday=cal.holiday.eq(1)
    boundary=teaching & ((hour==begin)|(hour==end))
    teaching_core=teaching & (hour>begin)&(hour<end)
    # No past dated clearing record is available. Far from transitions this is
    # a stated *reference* regime, used only for separate structural scenarios.
    lg1_ref=teaching & ((hour<begin)|(hour>=end+1))
    exam_ext=exams & ~holiday & (hour>=end)&(hour<24)
    exam_open=exams & ~holiday & (hour>begin)&(hour<end)
    status=np.select([boundary,teaching_core,lg1_ref,exam_ext,exam_open,exams & (hour<begin)],
                   ["transition","normal_reference","lg1_reference","exam_extension_reference",
                    "exam_day_reference","exam_night_unknown"],default="unknown")
    cf=pd.DataFrame({"hour":hour,"dow":dow,"weekend":dow>=5,"stage":stage,"phase":cal.phase,
                     "status":status,"teach_core":teaching_core,"public_holiday":holiday,
                     "open_delta":np.where(teaching,hour-begin,0.),
                     "close_delta":np.where(teaching,end-hour,0.)},index=t)
    # Future calendar facts are used only against the supplied academic calendar.
    origin=json.loads((A3/"data/calendar_periods.json").read_text())
    term_starts=pd.DatetimeIndex(sorted(pd.Timestamp(y["periods"][s]["start"]) for y in origin for s in ["fall_classes","spring_classes"]))
    future_exams=pd.DatetimeIndex(sorted(pd.Timestamp(y["periods"][s]["start"]) for y in origin for s in ["fall_exams","spring_exams"]))
    g=np.searchsorted(term_starts.asi8,t.asi8,side="right")-1
    cf["term_week"]=np.clip((t-term_starts[np.maximum(g,0)]).total_seconds()/604800,0,16)
    cf.loc[~teaching,"term_week"]=0.
    j=np.searchsorted(future_exams.asi8,t.normalize().asi8,side="left")
    cf["to_exam"]=np.clip((future_exams[np.minimum(j,len(future_exams)-1)]-t.normalize()).days,0,42)
    cf.loc[(j==len(future_exams))&~exams,"to_exam"]=42
    cf.loc[exams,"to_exam"]=0.
    return cf


def load():
    prev=module(OLD/"run.py","f_prior_departure")
    prior,actual,_,_,history,_,audit,_=prev.load()
    index=actual.index
    calendar=temporal(index)
    for col in calendar:
        audit["operating_regime" if col=="status" else col]=calendar.loc[audit.index,col]
    prior_scan=pd.read_csv(AD/"results/headcount_screening.csv",parse_dates=["timestamp"]).set_index("timestamp")
    audit["questioned_11_2026"]=prior_scan.questioned_2026_11h
    assert audit.questioned_11_2026.sum()==144
    values=audit[FLOORS]
    audit["positive_floors"]=values.gt(0).sum(axis=1)
    available=audit.same_frozen_snapshot & values.notna().all(axis=1) & audit.five.notna()
    all_positive=values.gt(0).all(axis=1)
    # One plausible real zero is admitted only well inside the reported
    # teaching schedule, with all other floors positive; keep an explicit flag.
    possible_zero=audit.teach_core & audit.hour.isin([15,16,18,20]) & audit.positive_floors.eq(4)
    blocked=audit.questioned_11_2026 | audit.coverage_flag
    audit["selected"]=(available & (all_positive | possible_zero) & ~blocked)
    audit["open_set_observed"]=np.select([audit.selected & all_positive,audit.selected & possible_zero,
        available & audit.positive_floors.eq(1)&audit.LG1.gt(0)&audit.operating_regime.eq("lg1_reference")],
        ["all_five_positive","plausible_open_zero","LG1_only_reference_pattern"],default="unverified")
    # retain the previous-stage reason independently of the operating regime
    audit["reason"]=np.select([~audit.same_frozen_snapshot,~available,audit.questioned_11_2026,
                              available & audit.five.eq(0),blocked,audit.selected & all_positive,
                              audit.selected & possible_zero,audit.open_set_observed.eq("LG1_only_reference_pattern")],
        ["prefreeze_mismatch","missing_or_invalid_source","11h_2026_exclusion","all_zero_unverified","prior_scope_flag",
         "complete_all_positive","complete_plausible_zero","lg1_reference_diagnostic"],default="partially_observed_or_ambiguous")
    valid=audit[audit.selected].copy()
    valid["status"]=valid.operating_regime
    assert np.allclose(valid.five,valid[FLOORS].sum(axis=1))
    assert not valid.index.duplicated().any() and valid.index.max()<CUTOFF
    return actual,history,calendar,audit,valid


def upstream(actual,history,calendar):
    p=pd.read_csv(AD/"results/departure_parameters.csv")
    g=pd.read_csv(AD/"results/arrival_predictions.csv",parse_dates=["timestamp"]).set_index("timestamp")
    prior_forecast=pd.read_csv(AD/"results/factorial_predictions.csv",parse_dates=["timestamp"])
    folds=pd.read_csv(AD/"results/occupancy_folds.csv")
    prior_a3=module(A3/"run.py","f_calendar_upstream")
    cal=prior_a3.make_calendar(actual.index)
    exam=cal.phase.str.contains("exams")
    vacation=cal.phase.eq("interterm")
    ph=np.select([cal.holiday.eq(1),cal.phase.str.contains("classes"),cal.phase.str.contains("study_break"),exam,
                  vacation & actual.index.month.isin([12,1,2]),vacation & actual.index.month.isin([6,7,8]),
                  cal.phase.isin(["winter_term","summer_term"])],[5,0,1,2,3,4,6],default=7)
    b=(actual.index.dayofweek>=5).astype(int)*6+np.searchsorted([8,12,14,18,20],actual.index.hour,side="right")
    rebuilt=[]
    for s in folds[folds.split.ne("final")].itertuples():
        t=actual.index[(actual.index>=s.depart_train_end_exclusive)&(actual.index<s.score_end_exclusive)]
        j=actual.index.get_indexer(t)
        midnight=actual.index.get_indexer(t.normalize())
        ids=j[:,None]-168+np.arange(168)
        hv=history[ids]
        assert j.min()>168 and np.isfinite(hv).all()
        v=pd.DataFrame(index=t)
        for name in SOURCES:
            a,d=name.split("+")
            param=p[p.fold.eq(s.fold)&p.model.eq(d)].value.to_numpy()
            if d=="D4":
                prob=param[b[ids]]
            elif d=="D3b":
                prob=param[b[ids]%6]
            else:
                log_odds=np.log(param[:12]/(1-param[:12]))
                prob=expit(log_odds[b[ids]]+np.r_[0,param[12:]][ph[ids]])
            x=np.where(ids>=midnight[:,None],g[a].to_numpy()[ids],hv)
            vector=np.zeros(len(t))
            for h in range(168):
                vector=(1-prob[:,h])*vector+x[:,h]
            v[name]=vector
        v["upstream_fold"]=s.fold
        rebuilt.append(v)
    v=pd.concat(rebuilt).rename_axis("timestamp")
    for name in SOURCES:
        z=prior_forecast[prior_forecast.model.eq(name)].set_index("timestamp")
        np.testing.assert_allclose(v.loc[z.index,name],z.predicted,atol=1e-8,rtol=1e-10)
    return v


def input_files():
    paths=[A3/"run.py",OLD/"run.py",A3/"results/entry_predictions.csv",
        *sorted((A3/"data").glob("gate_20*.json")),*sorted((A3/"data").glob("headcount_20*.json")),
        *sorted((OLD/"data").glob("floor_20*.json")),
        *[A3/"data"/s for s in ["calendar_periods.json","holidays.json","context.json","headcount_area_schema.json"]],
        *[AD/"results"/s for s in ["headcount_screening.csv","arrival_predictions.csv",
            "departure_parameters.csv","occupancy_folds.csv","factorial_predictions.csv"]]]
    return paths
