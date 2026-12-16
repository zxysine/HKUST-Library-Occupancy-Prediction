"""Forward F1–F7 validation, fixed-cutoff backtest and upstream counterfactuals."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

from data import ROOT,FLOORS,SOURCES,FOLDS,HIST,TIMES,CUTOFF,input_files,load,upstream
from models import CANDIDATES,GroupFit,apply_open,largest_remainder,specs,support,train

sys.dont_write_bytecode=True
R=ROOT/"results"
SEED=261218
REAL="actual_total"
FIT_END="2026-01-01"
BANDS=[0,500,1000,1500,np.inf]
OLEVELS=["1–500","501–1000","1001–1500","1500+"]
LOHO={"F1a":{},"F2b":{"lam":14.},"F5d":{"lam":.025,"wt":1},"F6c":{"lam":.004,"wt":1},"F7b":{"config":0,"enhanced":True}}


def arrays(model,meta,total):
    total=np.asarray(total)
    q,level=model.predict(meta,total,with_info=True)
    share,values=apply_open(q,total)
    if len(values):
        assert np.max(np.abs(values.sum(axis=1)-total))<1e-8
    return values,share,level


def training_eval(fit,entry,cfg):
    model=train(entry,cfg,fit)
    q,_,_=arrays(model,fit,fit.five)
    return model,float(np.abs(q-fit[FLOORS].to_numpy()).mean())


def design(frame,folds):
    for name,a,b in folds:
        yield name,frame[frame.index<a],frame[(frame.index>=a)&(frame.index<b)]


def tune(valid,smoke):
    locks={}
    logs=[]
    trial_folds=FOLDS[:1] if smoke else FOLDS
    for name in CANDIDATES:
        options=specs(name)[:1] if smoke else specs(name)
        for code,cfg in enumerate(options):
            for fold,fit,score in design(valid,trial_folds):
                model=train(name,cfg,fit,quick=smoke)
                primary=score[score.teach_core]
                pred,_,level=arrays(model,primary,primary.five)
                actual=primary[FLOORS].to_numpy(dtype=float)
                train_mae=np.nan
                if not smoke:
                    q,_,_=arrays(model,fit,fit.five)
                    train_mae=float(np.abs(q-fit[FLOORS].to_numpy()).mean())
                logs.append({"model":name,"config":code,"fold":fold,"n":len(primary),"train_n":len(fit),
                             "Floor_MAE":float(np.abs(pred-actual).mean()),"train_Floor_MAE":train_mae,
                             "fallback_global_share":float(np.mean(level==0)),
                             "iterations_or_rounds":(model.metadata.get("rounds",model.metadata.get("iterations"))
                                  if hasattr(model,"metadata") else None),
                             "parameters_json":json.dumps(cfg,sort_keys=True)})
        z=pd.DataFrame(logs)
        z=z[z.model.eq(name)]
        rank=z.assign(sum_error=z.Floor_MAE*z.n).groupby("config")[["sum_error","n"]].sum()
        index=int((rank.sum_error/rank.n).idxmin())
        locks[name]=options[index]
        print("tuned",name,index,round(float((rank.sum_error/rank.n).min()),3),flush=True)
    return locks,pd.DataFrame(logs)


def output(valid,lock,total_pred,smoke):
    rows,splitlog,grps=[],[],[]
    frozen={}
    folds=FOLDS[:1] if smoke else FOLDS+[HIST]
    for fold,train_meta,test in design(valid,folds):
        splitlog.append({"fold":fold,"train_n":len(train_meta),"test_n":len(test),
                         "train_start":str(train_meta.index.min()),"train_end":str(train_meta.index.max()),
                         "test_start":str(test.index.min()),"test_end":str(test.index.max())})
        context=test[["hour","stage","phase","weekend","status","teach_core","open_set_observed","five"]].copy()
        context["support"]=support(test,train_meta)
        context["fold"]=fold
        context["split"]="historical" if fold=="H" else "validation"
        context["actual_band"]=pd.cut(context.five,BANDS,labels=OLEVELS,include_lowest=True)
        y=test[FLOORS].to_numpy(dtype=float)
        for name,cfg in lock.items():
            model=train(name,cfg,train_meta,quick=smoke)
            if fold=="H": frozen[name]=model
            if isinstance(model,GroupFit):
                for item in model.export()["groups"]:
                    grps.append({"model":name,"fold":fold,"scope":item["scope"],"key":json.dumps(item["key"]),
                                 "n":item["n"],**dict(zip(FLOORS,item["share"]))})
            actualp,actualq,base_level=arrays(model,test,test.five)
            base_error=actualp-y
            for source in [REAL,*SOURCES]:
                if source==REAL:
                    t=test
                    m=test.five.to_numpy()
                    pred,shares,level=actualp,actualq,base_level
                    d0=np.zeros_like(y);d1=np.zeros_like(y);d2=base_error
                    yy=y
                else:
                    a=total_pred[source].reindex(test.index)
                    match=a.notna().to_numpy()
                    if not match.any(): continue
                    t=test[match]
                    yy=y[match]
                    m=a.loc[t.index].to_numpy()
                    pred,shares,level=arrays(model,t,m)
                    d0=(m-t.five.to_numpy())[:,None]*shares
                    d1=t.five.to_numpy()[:,None]*(shares-actualq[match])
                    d2=base_error[match]
                    np.testing.assert_allclose(d0+d1+d2,pred-yy,atol=1e-10)
                c=context.loc[t.index].copy()
                c["model"]=name;c["source"]=source;c["input_total"]=m;c["group_level"]=level
                c["input_band"]=pd.cut(m,BANDS,labels=OLEVELS,include_lowest=True)
                for i,k in enumerate(FLOORS):
                    c[f"actual_{k}"]=yy[:,i]
                    c[f"est_{k}"]=pred[:,i]
                    c[f"share_{k}"]=shares[:,i]
                    c[f"direct_{k}"]=d0[:,i]
                    c[f"share_delta_{k}"]=d1[:,i]
                    c[f"allocation_{k}"]=d2[:,i]
                rows.append(c.rename_axis("timestamp").reset_index())
        print("scored",fold,len(train_meta),len(test),flush=True)
    return pd.concat(rows,ignore_index=True),pd.DataFrame(splitlog),pd.DataFrame(grps),frozen


def hour_validation(valid,quick=False):
    out=[]
    for fold,base,validate in design(valid,FOLDS[:1] if quick else FOLDS):
        for name,cfg in LOHO.items():
            seen=train(name,cfg,base,quick)
            for h in TIMES[:1] if quick else TIMES:
                q=validate[validate.hour.eq(h)]
                if q.empty:
                    out.append({"model":name,"hour":h,"fold":fold,"n":0,"days":0})
                    continue
                unseen=train(name,cfg,base[base.hour.ne(h)],quick)
                y=q[FLOORS].to_numpy()
                p_before=arrays(seen,q,q.five)[0]
                p_after=arrays(unseen,q,q.five)[0]
                for k in range(len(q)):
                    one=np.abs(p_before[k]-y[k]).mean()
                    two=np.abs(p_after[k]-y[k]).mean()
                    out.append({"model":name,"hour":h,"fold":fold,"timestamp":q.index[k],"n":1,"days":1,
                                "seen":one,"unseen":two,"delta":two-one,
                                "primary":bool(q.teach_core.iloc[k]),"train_seen_n":int(base.hour.eq(h).sum())})
        print("leave-hour",fold,"ready",flush=True)
    return pd.DataFrame(out)


def metric(frame):
    e=frame[[f"est_{k}" for k in FLOORS]].to_numpy()-frame[[f"actual_{k}" for k in FLOORS]].to_numpy()
    r=frame[[f"share_{k}" for k in FLOORS]].to_numpy()
    a=frame[[f"actual_{k}" for k in FLOORS]].to_numpy()/frame.five.to_numpy()[:,None]
    sp=np.abs(r-a)
    return {"n":len(frame),"days":frame.timestamp.dt.normalize().nunique(),
            "floor_mae":np.abs(e).mean(),"floor_rmse":np.sqrt(np.mean(e**2)),
            "share_mae_pp":100*sp.mean(),"tvd":.5*sp.sum(axis=1).mean(),
            "reassignment_if_true_total":.5*np.abs(e).sum(axis=1).mean() if frame.source.eq(REAL).all() else np.nan,
            "conservation_max":np.abs(frame[[f"est_{k}" for k in FLOORS]].sum(axis=1)-frame.input_total).max()}


def metrics(rows):
    broad=[]; per=[]
    df=rows.copy()
    df["year"]=df.timestamp.dt.year
    df["month"]=df.timestamp.dt.to_period("M").astype(str)
    df["dow"]=df.timestamp.dt.dayofweek
    df["timeband"]=pd.cut(df.hour,[-1,8,12,18,21,24],right=False,labels=["overnight","08–12","12–18","18–21","21–24"])
    dims=["hour","timeband","dow","weekend","stage","actual_band","input_band","year","month","fold","status","support"]
    for (split,m,source),f in df.groupby(["split","model","source"],sort=False):
        scopes=[("overall","all",f),("primary","normal_reference",f[f.teach_core]),
                ("complete_positive_only","all",f[f.open_set_observed.eq("all_five_positive")]),
                ("common_upstream","all",f[f.common_upstream])]
        for dim in dims:
            scopes.extend((dim,str(k),v) for k,v in f.groupby(dim,sort=True,observed=True))
        for key,value,z in scopes:
            if z.empty: continue
            common={"split":split,"model":m,"source":source,"scope":key,"value":value}
            broad.append({**common,**metric(z)})
            for floor in FLOORS:
                e=z["est_"+floor]-z["actual_"+floor]
                share=z["share_"+floor]-z["actual_"+floor]/z.five
                per.append({**common,"floor":floor,"n":len(z),"days":z.timestamp.dt.normalize().nunique(),
                            "mae":e.abs().mean(),"rmse":np.sqrt((e**2).mean()),"bias":e.mean(),
                            "share_mae_pp":share.abs().mean()*100})
        keep=f.groupby("hour").size()
        keep=keep[keep>=10].index
        z=f[f.hour.isin(keep)]
        if len(z):
            scores=[metric(a) for _,a in z.groupby("hour")]
            broad.append({"split":split,"model":m,"source":source,"scope":"equal_supported_hour","value":"min10",
                     "n":len(z),"days":z.timestamp.dt.normalize().nunique(),"n_hours":len(scores),
                     **{k:np.mean([t[k] for t in scores]) for k in ["floor_mae","floor_rmse","share_mae_pp","tvd"]}})
    macro=pd.DataFrame(broad)
    cols=["split","source","scope","value"]
    f1=macro[macro.model.eq("F1a")][cols+["floor_mae"]].rename(columns={"floor_mae":"mae_f1a"})
    macro=macro.merge(f1,on=cols,how="left",validate="many_to_one")
    macro["gain_pct"]=100*(1-macro.floor_mae/macro.mae_f1a.replace(0,np.nan))
    return macro,pd.DataFrame(per)


def paired(frame,a,b,measurement):
    x=frame.groupby(frame.timestamp.dt.normalize())[["a","b"]].agg(["sum","size"])
    diff=(x.a["sum"]-x.b["sum"]).to_numpy()
    n=x.a["size"].to_numpy()
    draw=np.random.default_rng(SEED).integers(0,len(n),size=(2000,len(n)))
    delta=diff[draw].sum(axis=1)/n[draw].sum(axis=1)
    return {"scope":measurement,"a":a,"b":b,"n":int(n.sum()),"days":len(n),"delta":diff.sum()/n.sum(),
            "low":np.quantile(delta,.025),"high":np.quantile(delta,.975)}


def uncertainty(rows,main):
    res=[]
    for split in ["validation","historical"]:
        z=rows[(rows.split==split)&rows.teach_core]
        for source in [REAL,*SOURCES]:
            w=z[z.source.eq(source)].copy()
            if w.empty: continue
            w["ae"]=np.abs(w[[f"est_{k}" for k in FLOORS]].to_numpy()-w[[f"actual_{k}" for k in FLOORS]].to_numpy()).mean(axis=1)
            wide=w.pivot(index="timestamp",columns="model",values="ae").reset_index()
            for name in CANDIDATES:
                res.append({"split":split,"source":source,**paired(wide.rename(columns={name:"a","F1a":"b"}),name,"F1a","primary")}
                       if name!="F1a" else {"split":split,"source":source,**paired(
                           wide.assign(a=wide.F1a,b=wide.F1a),name,name,"primary")})
        groups=z[z.model.eq(main)].copy()
        groups["ae"]=np.abs(groups[[f"est_{k}" for k in FLOORS]].to_numpy()-groups[[f"actual_{k}" for k in FLOORS]].to_numpy()).mean(axis=1)
        wide=groups.pivot(index="timestamp",columns="source",values="ae").reset_index()
        for name in SOURCES:
            if name not in wide: continue
            v=wide.dropna(subset=[name,REAL]).rename(columns={name:"a",REAL:"b"})
            res.append({"split":split,"source":"upstream_increment",**paired(v,name,REAL,"primary")})
    return pd.DataFrame(res)


def decomposition(rows,main):
    parts=[]
    match=rows[(rows.split=="historical")&rows.source.ne(REAL)]
    for (m,s),q in match.groupby(["model","source"]):
        for opening,z in [("all",q),("normal_reference",q[q.teach_core])]:
            for k in FLOORS:
                v=np.column_stack([z[f"direct_{k}"],z[f"share_delta_{k}"],z[f"allocation_{k}"]])
                signed=v.mean(axis=0)
                mae=np.abs(v).mean(axis=0)
                cross=np.mean(v[:,0]*v[:,1]+v[:,0]*v[:,2]+v[:,1]*v[:,2])*2
                parts.append({"model":m,"source":s,"status":opening,"floor":k,"n":len(v),
                    "direct_bias":signed[0],"share_bias":signed[1],"allocation_bias":signed[2],
                    "direct_mae":mae[0],"share_change_mae":mae[1],"allocation_mae":mae[2],
                    "e2e_mae":np.abs(v.sum(axis=1)).mean(),"cross_mse":cross,"mse":np.mean(v.sum(axis=1)**2),
                    "reconstruction_max_error":np.max(np.abs(v.sum(axis=1)-(z[f"est_{k}"]-z[f"actual_{k}"])))})
    return pd.DataFrame(parts)


def typical(valid,models,calendar,totals,main):
    score=valid[(valid.index.year==2026)&(valid.hour==16)]
    details=[]
    flags=[("Normal weekday",score.stage.eq("teaching")&~score.weekend),
           ("Normal weekend",score.stage.eq("teaching")&score.weekend),
           ("Exam day",score.stage.eq("exam")),("Holiday",score.stage.eq("holiday"))]
    fit=valid[valid.index<FIT_END]
    for label,mask in flags:
        t=score[mask].index.normalize().unique()
        if not len(t):
            t=calendar[(calendar.index.year==2026)&calendar.stage.eq("holiday")].index.normalize().unique()
        selected=t[len(t)//2]
        ix=pd.date_range(selected,periods=24,freq="h")
        q=calendar.loc[ix]
        upstream_tot=totals.loc[ix,"A4+D4"].to_numpy()
        for m in dict.fromkeys([main,"F1a"]):
            shares=models[m].predict(q,upstream_tot)
            proposed=q.status.eq("lg1_reference").to_numpy()
            caveat=support(q,fit)
            pred=apply_open(shares,upstream_tot)[1]
            restricted=np.ones((len(q),5),bool)
            restricted[proposed]=[False,False,True,False,False]
            scenario=apply_open(shares,upstream_tot,restricted)[1]
            for f,name in enumerate(FLOORS):
                details.append(pd.DataFrame({"timestamp":ix,"scenario":label,"model":m,"floor":name,
                     "predicted":pred[:,f],"if_LG1_reference_cleared":scenario[:,f],"actual":valid[name].reindex(ix).to_numpy(),
                     "status":q.status.to_numpy(),"input_total":upstream_tot,"support":caveat}))
    return pd.concat(details,ignore_index=True)


def structural(audit,up):
    # This is a conditional scenario, not a forecast or inference of actual closure.
    lab=audit[audit.open_set_observed.eq("LG1_only_reference_pattern")].copy()
    stats=[]
    for split,frame in lab.groupby(np.where(lab.index.year==2026,"historical","development")):
        for name in [REAL,*SOURCES]:
            total=frame.five if name==REAL else up[name].reindex(frame.index)
            q=total.notna()
            n=int(q.sum())
            if not n: continue
            err=total[q]-frame.loc[q,"LG1"]
            stats.append({"split":split,"source":name,"n":n,"days":err.index.normalize().nunique(),
                          "lg1_mae":err.abs().mean(),"floor_mae":err.abs().mean()/5})
    transition=audit[(audit.operating_regime=="transition")&audit.same_frozen_snapshot&audit.five.gt(0)&~audit.questioned_11_2026]
    return pd.DataFrame(stats),transition.reset_index()


def write_csv(obj,name):
    obj.to_csv(R/f"{name}.csv",index=False)


def main(smoke):
    actual,history,calendar,audit,valid=load()
    total_pred=upstream(actual,history,calendar)
    locks,trial=tune(valid,smoke)
    rows,splits,grps,models=output(valid,locks,total_pred,smoke)
    if smoke:
        print("verified",len(valid),"usable targets",len(rows),"prediction rows",audit.questioned_11_2026.sum(),"excluded 11h rows",flush=True)
        return
    rows["common_upstream"]=rows.timestamp.isin(total_pred.dropna(subset=SOURCES).index)
    broad,byfloor=metrics(rows)
    v=broad[(broad.split=="validation")&broad.source.eq(REAL)&broad.scope.eq("primary")].sort_values("floor_mae")
    chosen=v.iloc[0].model
    alternative=v[v.model.isin(["F1a","F1b","F2a","F2b","F3a","F3b","F4a","F4b","F4c"])].iloc[0].model
    folds=hour_validation(valid)
    tstats=[]
    usable=folds[folds.n>0].copy()
    usable["timestamp"]=pd.to_datetime(usable.timestamp)
    for (family,h),a in usable.groupby(["model","hour"]):
        z=a.rename(columns={"unseen":"a","seen":"b"})
        tstats.append({"model":family,"hour":h,"seen":a.seen.mean(),"unseen":a.unseen.mean(),
                       **paired(z,"unseen","seen","2025_rolling")})
    scores=pd.DataFrame(tstats)
    for model,h in [(m,h) for m in LOHO for h in TIMES]:
        if not ((scores.model==model)&(scores.hour==h)).any():
            scores=pd.concat([scores,pd.DataFrame([{"model":model,"hour":h,"n":0,"days":0}])],ignore_index=True)
    structural_scores,boundaries=structural(audit,total_pred)
    compared=rows[rows.source.eq(REAL)].drop_duplicates(["split","timestamp"])
    covers=[]
    for split,d in compared.groupby("split"):
        for source in SOURCES:
            yes=total_pred[source].reindex(d.timestamp).notna()
            covers.append({"split":split,"source":source,"available":int(yes.sum()),"eligible":len(d),
                           "first_available":str(total_pred.index.min()),"missing":len(d)-int(yes.sum())})
    for name,cfg in locks.items():
        fitted=models[name]
        out=ROOT/"models"/f"{name}.pkl"
        with out.open("wb") as f: pickle.dump(fitted,f)
    attributes={name:(obj.export() if isinstance(obj,GroupFit) else
                      {"metadata":obj.metadata,"encoding":asdict(obj.encoder),"coefficients":obj.coef}) for name,obj in models.items()}
    def serialize(x):
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,np.generic): return x.item()
        raise TypeError(type(x))
    (R/"selection.json").write_text(json.dumps({"primary":chosen,"simple":alternative,"configs":locks,"seed":SEED},indent=2))
    (R/"fitted_parameters.json").write_text(json.dumps(attributes,default=serialize,indent=2))
    (R/"input_hashes.json").write_text(json.dumps({str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest()
                                           for p in input_files()},indent=2))
    for n,out in [("prediction_rows",rows),("metrics",broad),("floor_metrics",byfloor),("tuning",trial),
                  ("splits",splits),("group_parameters",grps),("leave_hour_points",folds),("leave_hour",scores),
                  ("paired_bootstrap",uncertainty(rows,chosen)),("decomposition",decomposition(rows,chosen)),
                  ("upstream_coverage",pd.DataFrame(covers)),("typical_days",typical(valid,models,calendar,total_pred,chosen)),
                  ("lg1_conditional",structural_scores),("transition_audit",boundaries),
                  ("headcount_audit",audit.rename_axis("timestamp").reset_index()),
                  ("frozen_upstream",total_pred.reset_index())]:
        write_csv(out,n)
    print("selected",chosen,alternative,"rows",len(rows),flush=True)


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--smoke",action="store_true")
    main(args.parse_args().smoke)
