"""Offline HKUST arrival × departure historical comparison."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import logit

import arrival
from departure import FAMILIES, PHASES, PENALTIES, Fit, checks, fit, labels, weibull, mixture, AGES

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/"departure_20261215"
A3 = ROOT.parent/"a3_20261117"
OUT = ROOT/"results"
MODELS_A = ["A3d","A4"]
A_ALL = ["A0","A1","A2","A3a","A3b","A3c","A3d","A4","A3d_no_enrollment","A4_no_enrollment"]
SEED = 261215
SHRINK_BASE = {"D1":0.,"D2":0.,"D3a":1.,"D3b":.01}
L = 168
TOL = 2e-4


def previous():
    spec = importlib.util.spec_from_file_location("previous_lab",OLD/"run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def timeline(calendar):
    t = calendar.index
    phase = calendar.phase
    interterm = phase.eq("interterm")
    names = np.select([calendar.holiday.eq(1),phase.str.contains("classes"),phase.str.contains("study_break"),
                       phase.str.contains("exams"),interterm & t.month.isin([12,1,2]),
                       interterm & t.month.isin([6,7,8]),phase.isin(["winter_term","summer_term"])],
                      ["public_holiday","teaching","study","exam","winter_vacation","summer_vacation","short_term"],
                      default="other_break")
    stage = pd.Categorical(names,categories=PHASES).codes
    daytype = (t.dayofweek>=5).astype("int64")
    h3 = np.searchsorted([8,18],t.hour,side="right")
    h6 = np.searchsorted([8,12,14,18,20],t.hour,side="right")
    b = {"D1": np.zeros(len(t),dtype=np.int64), "D2":daytype,"D3a":h3,"D3b":h6,
         "D4":daytype*6+h6,"D5":stage*12+daytype*6+h6}
    opening = np.select([calendar.G_reference_applicable.eq(1)&calendar.G_reference_open.eq(1),
                         calendar.G_reference_applicable.eq(1)&calendar.G_reference_open.eq(0)],["five_open_reference","LG1_only_reference"],
                        default="hours_unknown")
    meta = pd.DataFrame({"phase":phase,"stage":names,"day_type":np.where(daytype,"weekend","weekday"),"opening":opening,
                         "hour":t.hour,"peak":np.where((t.hour>=14)&(t.hour<18),"14–18","other_hours")},index=t)
    return b,meta


class Dataset:
    def __init__(self,actual,history,forecast,calendar):
        self.index=actual.index
        self.history=history
        self.f=forecast
        self.raw=actual.to_numpy()
        self.b,self.meta=timeline(calendar)

    def matrices(self,t,shift=0,alternative=False):
        j=self.index.get_indexer(t)
        midnight=self.index.get_indexer(t.normalize())[:,None]
        ids=j[:,None]-L+shift+np.arange(L)
        assert (j>=0).all() and ids.min()>=0 and ids.max()<len(self.raw)
        x=self.history[ids]
        assert np.isfinite(x).all()
        models=MODELS_A + (["A3d_no_enrollment","A4_no_enrollment"] if alternative else [])
        mixed={m:np.where(ids>=midnight,self.f[m].to_numpy()[ids],x) for m in models}
        b={m:g[ids] for m,g in self.b.items()}
        return x,mixed,b,np.isnan(self.raw[ids[:,-24:]]).sum(axis=1)


def error(e):
    e=np.asarray(e,dtype=float)
    return {"n":len(e),"MAE":np.abs(e).mean(),"RMSE":np.sqrt(np.mean(e**2)),"Bias":e.mean()}


def calibration(model,center,lam,x,b,y,rng,smoke):
    return fit(model,np.asarray(x,order="C"),b,y,np.asarray(center),lam,rng,smoke)


def core_fit(x,b,y,rng,smoke):
    d1=calibration("D1",[.625],0.,x,b,y,rng,smoke)
    p=d1.vector[0]
    c={"D1":d1}
    for m,n in [("D2",2),("D3a",3),("D3b",6)]:
        c[m]=calibration(m,[p]*n,SHRINK_BASE[m],x,b,y,rng,smoke)
    return c


def fit_extra(model,base,x,b,y,lam,rng,smoke):
    d3=base["D3b"].vector
    if model=="D4":
        center=np.tile(d3,2)
    elif model in ["D5","D5g"]:
        # A matched calendar-free logit model uses the same 12 intercepts.
        z=logit(np.clip(np.tile(d3,2),.06,.94))
        center=np.r_[z,np.zeros(len(PHASES)-1)] if model=="D5" else z
    elif model=="D6":
        center=[.65,.24,.65]
    else:
        center=[-1/np.log1p(-min(float(base["D1"].vector[0]),.999)),1.]
    return calibration(model,center,lam,x,b,y,rng,smoke)


def named_masks(name,frame):
    yield ("overall","all",frame)
    for dim in ["hour","day_type","stage","opening","peak","fold"]:
        for key,q in frame.groupby(dim,sort=True):
            yield (dim,key,q)


def summarize(frame, type_):
    all_rows=[]
    for split,z in frame.groupby("split"):
        for subset,key,q in named_masks(type_,z):
            by=q.groupby("model",sort=True)
            for model,k in by:
                row={"split":split,"slice":subset,"value":key,"model":model,**error(k.error)}
                row["days"]=k.timestamp.dt.normalize().nunique()
                row["n_hours"]=k.hour.nunique()
                row["equal_hour_MAE"]=k.assign(ae=k.error.abs()).groupby("hour").ae.mean().mean()
                all_rows.append(row)
    ans=pd.DataFrame(all_rows)
    baselines={"arrival":["A0","A3d"],"reconstruct":["D1","D3b"],"factorial":["A3d+D1","A3d+D3b"]}[type_]
    keys=["split","slice","value"]
    for baseline in baselines:
        lookup=ans[ans.model.eq(baseline)][keys+["MAE"]]
        ans=ans.merge(lookup.rename(columns={"MAE":"base_mae"}),on=keys,how="left",validate="many_to_one")
        ans[f"improve_{baseline}"]=100*(1-ans.MAE/ans.base_mae.replace(0,np.nan))
        ans=ans.drop(columns="base_mae")
    return ans


def score_frame(t,truth,meta,pred,model,fold,split):
    z=meta.loc[t].copy()
    z["observed"]=truth
    z["predicted"]=pred
    z["error"]=pred-truth
    z["model"]=model
    z["fold"]=fold
    z["split"]=split
    return z.rename_axis("timestamp").reset_index()


def fit_and_score(old,labels_frame,design,smoke):
    rng=np.random.default_rng(SEED)
    t=labels_frame.index
    truth=labels_frame.five.to_numpy()
    x,mix,g,missing = design.matrices(t,alternative=True)
    survey=labels_frame[["five"]].join(design.meta)
    survey["missing_gate_past24"]=missing
    val_folds=old.VALIDATION[:1] if smoke else old.VALIDATION
    back_folds=[] if smoke else old.BACKTEST
    border=(*val_folds,*back_folds,("final","2026-11-17","2026-11-17"))
    tuning, split_rows, parameters, diagnostics, starts = [],[],[],[],[]
    recons, total, extra, timewin = [],[],[],[]
    stored={}
    selected={}
    fold_models={}
    p_prior=pd.read_csv(OLD/"results/parameters.csv")
    for fold,begin,end in val_folds:
        train=t<begin
        test=(t>=begin)&(t<end)
        xt,btr,yt=x[train],{m:j[train] for m,j in g.items()},truth[train]
        base=core_fit(xt,btr,yt,rng,smoke)
        for m in ["D4","D5"]:
            for lam in (PENALTIES[m][:1] if smoke else PENALTIES[m]):
                estimate=fit_extra(m,base,xt,btr,yt,lam,rng,smoke)
                pred=estimate.predict(x[test],{m:j[test] for m,j in g.items()})
                tuning.append({"fold":fold,"model":m,"lambda":lam,**error(pred-truth[test]),
                               **estimate.stats})
                stored[fold,m,lam]=estimate
    trials=pd.DataFrame(tuning)
    for m in ["D4","D5"]:
        q=trials[trials.model.eq(m)]
        grouped=q.assign(ae=q.MAE*q.n).groupby("lambda")[["ae","n"]].sum()
        selected[m]=float((grouped.ae/grouped.n).idxmin())
    if not smoke:
        trials.assign(selected=trials.apply(lambda row:row["lambda"]==selected[row.model],axis=1)).to_csv(
            OUT/"departure_tuning.csv",index=False)

    for fold,begin,end in (border[:1] if smoke else border):
        train_pool=t<begin
        check=(t>=begin)&(t<end)
        xt,btr,yt=x[train_pool],{m:j[train_pool] for m,j in g.items()},truth[train_pool]
        base=core_fit(xt,btr,yt,rng,smoke)
        fold_models[fold]=base
        estimate=base.copy()
        for m in ["D4","D5","D6","D7"]:
            lam=selected.get(m,0.)
            estimate[m]=stored.get((fold,m,lam)) or fit_extra(m,base,xt,btr,yt,lam,rng,smoke)
        variants={}
        for option,lam,model in [("D4a",0.,"D4"),("D4b",min([v for v in PENALTIES["D4"] if v>0],
                        key=lambda v:(trials[trials.model.eq("D4")&trials["lambda"].eq(v)].MAE*
                                      trials[trials.model.eq("D4")&trials["lambda"].eq(v)].n).sum()
                        if not smoke else v),"D4"),("D5g",selected["D5"],"D5g")]:
            variants[option]=stored.get((fold,model,lam)) or (
                estimate[model] if model in estimate and lam==selected.get(model,0.) else
                fit_extra(model,base,xt,btr,yt,lam,rng,smoke))
        # Frozen D1–D3b fits are reproduced when the scope equals the previous round.
        if not smoke:
            previous_fold="all_history" if fold=="final" else fold
            for m in FAMILIES[:4]:
                old_p=p_prior[p_prior.fold.eq(previous_fold)&p_prior.model.eq(m)].p.to_numpy()
                assert np.allclose(estimate[m].vector,old_p,atol=TOL), (fold,m,estimate[m].vector,old_p)
        fold_models[fold]=estimate
        split="validation" if fold in {v[0] for v in old.VALIDATION} else "historical"
        if fold=="final": split="final"
        split_rows.append({"fold":fold,"split":split,"depart_train_end_exclusive":begin,"score_end_exclusive":end,
                           "train_n":int(train_pool.sum()),"n":int(check.sum())})
        for key,z in {**estimate,**variants}.items():
            for name,p in zip(labels(z.name),z.reported()):
                parameters.append({"model":key,"fold":fold,"parameter":name,"value":p})
            diagnostics.append({"model":key,"fold":fold,**z.stats})
            for s in z.starts:
                starts.append({"model":key,"fold":fold,**s})
        if not check.any():
            continue
        test_times=t[check]
        bg={m:v[check] for m,v in g.items()}
        xa=x[check]
        y=truth[check]
        for name,z in estimate.items():
            recons.append(score_frame(test_times,y,design.meta,z.predict(xa,bg),name,fold,split))
            for ar in MODELS_A:
                total.append(score_frame(test_times,y,design.meta,z.predict(mix[ar][check],bg),f"{ar}+{name}",fold,split))
        for name,z in variants.items():
            for ar,xx in [("actual",xa),*((m,mix[m][check]) for m in MODELS_A)]:
                extra.append(score_frame(test_times,y,design.meta,z.predict(xx,bg),f"{ar}+{name}",fold,split))
        # Compare the two learners without the uncertain enrollment feature
        # using the same independently calibrated D parameters.
        for n,z in estimate.items():
            for ar in ["A3d_no_enrollment","A4_no_enrollment"]:
                extra.append(score_frame(test_times,y,design.meta,z.predict(mix[ar][check],bg),f"{ar}+{n}",fold,split))
        t16=test_times[test_times.hour==16]
        if len(t16):
            base_y=survey.loc[t16,"five"].to_numpy()
            for name,z in estimate.items():
                for shift in [-1,0,1]:
                    _,mu,gen,_=design.matrices(t16,shift=shift)
                    for ar in MODELS_A:
                        pp=z.predict(mu[ar],gen)
                        timewin.append(pd.DataFrame({"timestamp":t16,"fold":fold,"split":split,"model":f"{ar}+{name}",
                                                     "shift":shift,"predicted":pp,"observed":base_y}))
        print("D fit",fold,"ready",len(yt),int(check.sum()),flush=True)
    recons=pd.concat(recons,ignore_index=True)
    total=pd.concat(total,ignore_index=True)
    extra=pd.concat(extra,ignore_index=True)
    if smoke:
        print(total.groupby("model").error.apply(lambda e: float(e.abs().mean())).to_string(),flush=True)
        return
    for name,frame,metrics_type in [("reconstruction",recons,"reconstruct"),("factorial",total,"factorial")]:
        frame.to_csv(OUT/f"{name}_predictions.csv",index=False)
        summarize(frame,metrics_type).to_csv(OUT/f"{name}_metrics.csv",index=False)
    # Supplemental metrics share the same observed points as the primary runs.
    extra.to_csv(OUT/"supplementary_predictions.csv",index=False)
    summarize(extra,"factorial").to_csv(OUT/"supplementary_metrics.csv",index=False)
    survey.to_csv(OUT/"labels_used.csv",index_label="timestamp")
    pd.DataFrame(parameters).to_csv(OUT/"departure_parameters.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/"departure_fit.csv",index=False)
    pd.DataFrame(starts).to_csv(OUT/"departure_multistart.csv",index=False)
    pd.DataFrame(split_rows).to_csv(OUT/"occupancy_folds.csv",index=False)
    final={m:{"internal_parameters":v.vector.tolist(),"reported_labels":labels(v.name),
              "reported_values":v.reported().tolist()} for m,v in fold_models["final"].items()}
    (OUT/"departure_final.json").write_text(json.dumps({"selected_shrinkage":selected,"fits":final},indent=2))
    profiles=[]
    for m in ["D6","D7"]:
        for key,v in fold_models.items():
            model=v[m]
            fn=mixture if m=="D6" else weibull
            remaining=fn(model.vector,np.array([168.,336.]))[0]
            profiles.append({"fold":key,"model":m,"S168":remaining[0],"S336":remaining[1]})
    pd.DataFrame(profiles).to_csv(OUT/"survival_truncation.csv",index=False)
    holdout=total[total.split.eq("historical")]
    bootstrap(holdout).to_csv(OUT/"paired_date_bootstrap.csv",index=False)
    decomposition(total,recons).to_csv(OUT/"error_attribution.csv",index=False)
    sensitivity(pd.concat(timewin)).to_csv(OUT/"timing_16h.csv",index=False)
    typical(design,survey,fold_models,back_folds,total).to_csv(OUT/"typical_days.csv",index=False)
    probability_grid(fold_models).to_csv(OUT/"probability_grid.csv",index=False)


def bootstrap(frame):
    pivot=frame.pivot(index="timestamp",columns="model",values="error").abs()
    per_day=pivot.groupby(pivot.index.normalize())
    num=per_day.sum()
    counts=per_day.size().to_numpy()
    rng=np.random.default_rng(SEED)
    draw=rng.integers(0,len(num),(2000,len(num)))
    out=[]
    for baseline in ["A3d+D1","A3d+D3b"]:
        for m in pivot.columns:
            diff=(num[m]-num[baseline]).to_numpy()
            d=diff[draw].sum(axis=1)/counts[draw].sum(axis=1)
            out.append({"benchmark":baseline,"model":m,"n_days":len(num),"n":len(pivot),"draws":len(d),
                        "delta_mae":diff.sum()/counts.sum(),"p025":np.quantile(d,.025),"p975":np.quantile(d,.975)})
    return pd.DataFrame(out)


def decomposition(total,recons):
    recon=recons[["timestamp","split","model","error"]].rename(columns={"model":"departure","error":"recon_error"})
    forecast=total.assign(departure=total.model.str.split("+",regex=False).str[1]).merge(
        recon,on=["timestamp","split","departure"],validate="many_to_one")
    result=[]
    for dim in ["overall","opening","hour"]:
        groups=forecast.groupby(["split","model"]+([dim] if dim!="overall" else []))
        for keys,q in groups:
            base=q.recon_error.to_numpy()
            diff=q.error.to_numpy()-base
            result.append({"split":keys[0],"model":keys[1],"slice":dim,"value":keys[2] if len(keys)>2 else "all",
                           "n":len(q),"reconstruction_MSE":np.mean(base**2),"arrival_input_MSE":np.mean(diff**2),
                           "cross_term":2*np.mean(base*diff),"full_MSE":np.mean(q.error**2),
                           "input_change_MAE":np.mean(np.abs(diff))})
    return pd.DataFrame(result)


def sensitivity(frame):
    z=frame.pivot(index=["timestamp","fold","split","model","observed"],columns="shift",values="predicted").reset_index()
    forecasts={"15:50":z[0]+(z[-1]-z[0])/6,"16:00":z[0],"16:10":z[0]+(z[1]-z[0])/6}
    out=[]
    for k,v in forecasts.items():
        for (split,m),q in z.assign(error=v-z.observed).groupby(["split","model"]):
            out.append({"split":split,"model":m,"assumed_time":k,**error(q.error)})
    return pd.DataFrame(out)


def typical(design,survey,all_fits,back_folds,total):
    v=total[total.split.eq("validation") & total.opening.eq("five_open_reference")].copy()
    lead=v.assign(ae=v.error.abs()).groupby("model").ae.mean().idxmin()
    candidates=list(dict.fromkeys(["A3d+D1","A3d+D3b",lead,"A4+D3b"]))
    masks={"Teaching weekday":survey.stage.eq("teaching")&survey.day_type.eq("weekday"),
           "Teaching weekend":survey.stage.eq("teaching")&survey.day_type.eq("weekend"),
           "Exam day":survey.stage.eq("exam")&survey.day_type.eq("weekday")}
    curves=[]
    for k,mask in masks.items():
        d=survey.index[mask&(survey.index.year==2026)&(survey.index.hour==16)].normalize().unique()
        date=d[len(d)//2]
        fold=next(f for f,a,b in back_folds if pd.Timestamp(a)<=date<pd.Timestamp(b))
        ts=pd.date_range(date,periods=24,freq="h")
        _,mixed,bins,_=design.matrices(ts)
        for name in candidates:
            ar,dep=name.split("+")
            y=all_fits[fold][dep].predict(mixed[ar],bins)
            curves.append(pd.DataFrame({"scenario":k,"fold":fold,"model":name,"timestamp":ts,
                                        "observed":survey.five.reindex(ts).to_numpy(),"predicted":y}))
    return pd.concat(curves,ignore_index=True)


def probability_grid(all_fits):
    out=[]
    for fold,est in all_fits.items():
        for m in ["D3b","D4","D5"]:
            z=est[m].probabilities()
            for s,stage in enumerate(PHASES):
                for w,day in enumerate(["weekday","weekend"]):
                    for h in range(24):
                        b=np.searchsorted([8,12,14,18,20],h,side="right")
                        i=b+(w*6 if m!="D3b" else 0)+(s*12 if m=="D5" else 0)
                        out.append({"fold":fold,"model":m,"stage":stage,"day_type":day,"hour":h,"p":z[i]})
    return pd.DataFrame(out)


def scope_labels(audit,labels_frame):
    # The last round already excluded the entire set of 144 questioned 2026
    # 11:00 points via the usual-hours-only-LG1 coverage rule. Assert by time.
    target=(audit.index.year==2026)&(audit.index.hour==11)&audit.status.eq("eligible")&audit.coverage_flag
    assert int(target.sum())==144
    audit=audit.assign(questioned_2026_11h=target)
    return audit,labels_frame.loc[~labels_frame.coverage_flag].copy()


def main(smoke):
    checks()
    old=previous()
    prior,arrivals,calendar,frozen,history,provenance,audit,labels_frame=old.load()
    audit,labels_frame=scope_labels(audit,labels_frame)
    all_forecasts,meta=arrival.fit_arrival(prior,arrivals,calendar,frozen,OUT,smoke)
    design=Dataset(arrivals,history,all_forecasts,calendar)
    fit_and_score(old,labels_frame,design,smoke)
    if smoke:
        return
    audit.to_csv(OUT/"headcount_screening.csv",index_label="timestamp")
    gate_frames=[]
    for fold,begin,end in old.VALIDATION + old.BACKTEST:
        t=arrivals.index[(arrivals.index>=begin)&(arrivals.index<end)&arrivals.notna()]
        part="validation" if begin.startswith("2025") else "historical"
        for m in A_ALL:
            gate_frames.append(score_frame(t,arrivals.loc[t].to_numpy(),design.meta,all_forecasts.loc[t,m].to_numpy(),m,fold,part))
    forecasts=pd.concat(gate_frames,ignore_index=True)
    summarize(forecasts,"arrival").to_csv(OUT/"arrival_metrics.csv",index=False)
    all_forecasts.join(arrivals.rename("observed")).to_csv(OUT/"arrival_predictions.csv",index_label="timestamp")
    # Save effective shut-down-aware metadata, while leaving the recurrence unchanged.
    hashes_from=json.loads((OLD/"results/run_details.json").read_text())["inputs_sha256"]
    inputs={**hashes_from}
    for f in [OLD/"run.py",OLD/"results/parameters.csv",OLD/"results/rolling_historical_metrics.csv",
              OLD/"results/predictions.csv",A3/"results/coefficients.csv",A3/"data/annual_population_sources.json"]:
        inputs[str(f.relative_to(ROOT.parent))]=hashlib.sha256(f.read_bytes()).hexdigest()
    for filename,h in inputs.items():
        assert hashlib.sha256((ROOT.parent/filename).read_bytes()).hexdigest()==h
    (OUT/"data_manifest.json").write_text(json.dumps({"seed":SEED,"cutoff":"2026-11-16",
                    "history_hours":L,"gate_gap_provenance":provenance,"input_files":inputs},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    main(parser.parse_args().smoke)
