"""Descriptive coverage, timing sensitivity and fixed-model scenario grids."""
import json
import pickle
import numpy as np
import pandas as pd

from data import ROOT,FLOORS,SOURCES,temporal
from models import support,apply_open

R=ROOT/"results"


def read(n,**kw):
    return pd.read_csv(R/f"{n}.csv",**kw)


def save(r,name):
    r.to_csv(R/f"{name}.csv",index=False)


def main():
    a=read("headcount_audit",parse_dates=["timestamp"]).set_index("timestamp")
    p=a[a.selected].copy()
    p["status"]=p.operating_regime
    p["share_LG4"]=p.LG4/p.five
    p["year"]=p.index.year
    p["month"]=p.index.to_period("M").astype(str)
    p["dow"]=p.index.dayofweek
    p["crowd"]=pd.cut(p.five,[0,500,1000,1500,np.inf],labels=["1–500","501–1000","1001–1500","1500+"])
    p["day"]=p.index.normalize()
    z=a.reset_index()
    z["year"]=z.timestamp.dt.year
    z["month"]=z.timestamp.dt.to_period("M").astype(str)
    z["dow"]=z.timestamp.dt.dayofweek
    z["day"]=z.timestamp.dt.normalize()
    slices=[]
    for key in ["year","month","hour","dow","stage","operating_regime"]:
        for value,x in z.groupby(key):
            slices.append({"slice":key,"value":value,"raw_rows":len(x),"valid":int(x.selected.sum()),
                           "valid_days":x[x.selected].day.nunique()})
    save(pd.DataFrame(slices),"coverage_summary")
    group=[]; floor=[]
    for window,zz in [("overall",z),*[(str(v),q) for v,q in z.groupby("year")]]:
        for k in FLOORS:
            floor.append({"window":window,"floor":k,"raw":len(zz),"missing":int(zz[k].isna().sum()),
                          "zero":int(zz[k].eq(0).sum()),"eligible_n":int(zz.selected.sum()),
                          "eligible_zero":int(zz.loc[zz.selected,k].eq(0).sum())})
    save(pd.DataFrame(floor),"floor_source_checks")
    for dims in [[],["year"],["hour"],["stage"],["year","hour"],["hour","stage"]]:
        for name,b in (p.groupby(dims,observed=True) if dims else [("all",p)]):
            for s,c in b.groupby("crowd",observed=True):
                group.append({"scope":"_".join(dims) if dims else "overall","value":str(name[0] if isinstance(name,tuple) and len(name)==1 else name),"crowd":s,"n":len(c),
                              "days":c.day.nunique(),"LG4_share":c.share_LG4.mean()})
    save(pd.DataFrame(group),"lg4_by_crowd")
    m=json.loads((R/"selection.json").read_text())
    winner=m["primary"]
    with (ROOT/"models"/f"{winner}.pkl").open("rb") as f: fitted=pickle.load(f)
    fit=p[p.index<"2026-01-01"]
    times=pd.date_range("2026-04-21 08:00",periods=16,freq="h")
    h=pd.DatetimeIndex(np.tile(times,19))
    totals=np.repeat(np.arange(100,2000,100),len(times))
    tf=temporal(h)
    shares=fitted.predict(tf,totals)
    factors=tf.reset_index(drop=True)[["hour","status"]]
    factors["support"]=support(tf,fit)
    factors["total"]=totals
    for i,k in enumerate(FLOORS): factors[k]=shares[:,i]
    save(factors,"share_scenarios")
    ref=(a.operating_regime.eq("lg1_reference")&a.same_frozen_snapshot&a.five.gt(0))
    comp=[]
    for period,seq in a[ref].groupby(a[ref].index.year):
        only=seq.positive_floors.eq(1)&seq.LG1.gt(0)
        comp.append({"year":period,"n":len(seq),"days":seq.index.normalize().nunique(),
                     "only_LG1_positive":int(only.sum()),"contrary_records":int((~only).sum())})
    save(pd.DataFrame(comp),"lg1_reference_consistency")
    sums=read("prediction_rows",parse_dates=["timestamp"])
    date_selection=p[(p.index.year==2026)&p.hour.eq(16)]
    total=read("frozen_upstream",parse_dates=["timestamp"]).set_index("timestamp")
    check=[]
    ix=date_selection.index
    for case,delta in [("15:50",-10),("16:00",0),("16:10",10)]:
        dt=ix+pd.Timedelta(minutes=delta)
        q=temporal(dt)
        for source in ["actual_total",*SOURCES]:
            if source=="actual_total":
                provided=date_selection.five.to_numpy()
            else:
                source_series=total[source]
                center=source_series.reindex(ix).to_numpy()
                adjacent=source_series.reindex(ix+pd.Timedelta(hours=np.sign(delta))).to_numpy()
                provided=center+(adjacent-center)*abs(delta)/60
            value=apply_open(fitted.predict(q,provided),provided)[1]
            truth=date_selection[FLOORS].to_numpy()
            check.append({"assumed_time":case,"source":source,"n":len(value),"MAE":np.abs(value-truth).mean()})
    save(pd.DataFrame(check),"timing_sensitivity")
    # Hypothetically switch from all allowed floors to LG1 alone at *routine
    # closing* hour. This is scored only on valid complete observations.
    times=p[(p.index.year==2026)&p.operating_regime.eq("transition")]
    boundaries=[]
    for name,q in times.groupby(times.weekend):
        is_close=q.hour.eq(21 if name else 23)
        q=q[is_close]
        if q.empty: continue
        value=q.five.to_numpy()
        share=fitted.predict(q,value)
        no_mask=apply_open(share,value)[1]
        just_lg1=apply_open(share,value,np.repeat([[False,False,True,False,False]],len(q),axis=0))[1]
        truth=q[FLOORS].to_numpy()
        boundaries.append({"scope":"weekend" if name else "weekday","n":len(q),"days":q.day.nunique(),
                  "five_allowed_mae":np.abs(no_mask-truth).mean(),"assume_immediate_clear_mae":np.abs(just_lg1-truth).mean()})
    save(pd.DataFrame(boundaries,columns=["scope","n","days","five_allowed_mae","assume_immediate_clear_mae"]),"closure_boundary_sensitivity")
    from run import paired
    overlap=[]
    for split,q in sums[(sums.source=="actual_total") & sums.teach_core].groupby("split"):
        af=q[[f"actual_{k}" for k in FLOORS]].to_numpy()
        pf=q[[f"est_{k}" for k in FLOORS]].to_numpy()
        wide=q.assign(ae=np.abs(pf-af).mean(axis=1)).pivot(index="timestamp",columns="model",values="ae").reset_index()
        for candidate in ["F6b","F6c","F5d","F4c","F7c"]:
            overlap.append({"split":split,**paired(wide.assign(a=wide[winner],b=wide[candidate]),winner,candidate,"primary")})
    save(pd.DataFrame(overlap),"paired_candidates")
    # A strict all-positive sample is already in the main metrics; this file
    # counts support unique to each operating regime for displayed predictions.
    support_dates=[]
    for (status,h),q in fit.groupby(["status","hour"]):
        support_dates.append({"status":status,"hour":h,"n":len(q),"dates":q.day.nunique()})
    save(pd.DataFrame(support_dates),"training_support")


if __name__=="__main__":
    main()
