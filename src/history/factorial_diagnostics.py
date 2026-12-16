"""Summaries for measurement robustness, candidate ranking and interpretation."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

R=Path(__file__).resolve().parent/"results"
SEED=261216
BASE=["A3d+D1","A3d+D3b"]


def paired(p,baseline,target):
    part=p[["timestamp",baseline,target]].assign(d=p[target].abs()-p[baseline].abs())
    daily=part.groupby(part.timestamp.dt.normalize()).d.agg(["sum","size"])
    ii=np.random.default_rng(SEED).integers(0,len(daily),(2000,len(daily)))
    values=daily["sum"].to_numpy()[ii].sum(axis=1)/daily["size"].to_numpy()[ii].sum(axis=1)
    return {"baseline":baseline,"model":target,"n_days":len(daily),"n":len(part),"delta_mae":part.d.mean(),
            "CI_low":np.quantile(values,.025),"CI_high":np.quantile(values,.975)}


def main():
    f=pd.read_csv(R/"factorial_predictions.csv",parse_dates=["timestamp"])
    r=pd.read_csv(R/"reconstruction_metrics.csv")
    season=pd.read_csv(R/"probability_grid.csv")
    a=pd.read_csv(R/"arrival_predictions.csv",parse_dates=["timestamp"])
    d=pd.read_csv(R/"departure_multistart.csv")
    supplementary=pd.read_csv(R/"supplementary_metrics.csv")
    meta=pd.read_csv(R/"factorial_metrics.csv")
    binary=meta.slice.eq("overall")&meta.split.eq("historical")
    all_lead=meta[binary].nsmallest(1,"MAE").iloc[0].model
    val=meta[meta.slice.eq("opening") & meta.value.eq("five_open_reference")&meta.split.eq("validation")]
    val_lead=val.nsmallest(1,"MAE").iloc[0].model
    v2=meta[meta.slice.eq("overall")&meta.split.eq("validation")].nsmallest(1,"MAE").iloc[0].model
    h=f[f.split.eq("historical")]
    combos=list(dict.fromkeys([all_lead,val_lead,v2,"A4+D3b","A3d+D4"]))
    tests=[]
    for subgroup,q in [("all_HC",h),("five_open",h[h.opening.eq("five_open_reference")]),
                       ("LG1_only",h[h.opening.eq("LG1_only_reference")]),("weekend",h[h.day_type.eq("weekend")])]:
        wide=q.pivot(index="timestamp",columns="model",values="error").reset_index()
        for base in BASE + ["A4+D4"]:
            for combo in combos:
                if combo == base:
                    continue
                tests.append({"scope":subgroup,**paired(wide,base,combo)})
    for key,z in [("Gate_2025_validation",a[a.timestamp.ge("2025-07-01")&a.timestamp.lt("2026-01-01")]),
                  ("Gate_2026_historical",a[a.timestamp.ge("2026-01-01")])]:
        q=z.dropna(subset=["observed"]).copy()
        for col in ["A3d","A4","A3d_no_enrollment","A4_no_enrollment"]:
            q[col]-=q.observed
        for base,target in [("A3d","A4"),("A3d_no_enrollment","A4_no_enrollment")]:
            tests.append({"scope":key,**paired(q,base,target)})
    pd.DataFrame(tests).to_csv(R/"paired_selected_subsets.csv",index=False)
    threshold=h.groupby("hour").timestamp.nunique()
    kept=threshold[threshold>=10].index
    day=h[h.opening.eq("five_open_reference")]
    day_support=day.groupby("hour").timestamp.nunique()
    normal=day_support[day_support>=10].index
    robust=[]
    for band,q,hrs in [("overall",h,kept),("five_open",day,normal)]:
        for name,z in q[q.hour.isin(hrs)].groupby("model"):
            qmae=z.assign(ae=z.error.abs()).groupby("hour").ae.mean()
            robust.append({"slice":band,"model":name,"n":len(z),"n_hours":len(qmae),
                           "hours":",".join(map(str,qmae.index)),"equal_hour_MAE":qmae.mean()})
    pd.DataFrame(robust).to_csv(R/"balanced_hour_supported.csv",index=False)
    seasonal=season[season.model.eq("D5")].groupby(["stage","fold"]).p.mean().unstack()
    seasonal.to_csv(R/"d5_standardized_stage.csv")
    q=d[d.model.isin(["D6","D7"])&d.near_best].copy()
    q["vector"]=q.solution.map(json.loads)
    estimates=[]
    for (fold,m),z in q.groupby(["fold","model"]):
        pars=np.asarray(z.vector.tolist())
        if m=="D6":
            pars[:,2]=pars[:,1]+(.9999-pars[:,1])*pars[:,2]
        estimates.append({"fold":fold,"model":m,"near_solutions":len(z),"min_objective":z.cost.min(),
                          "max_near_objective":z.cost.max(),"max_near_parameter_range":float(np.ptp(pars,axis=0).max())})
    pd.DataFrame(estimates).to_csv(R/"survival_identifiability.csv",index=False)
    baseline=r[r.slice.eq("overall")&r.split.eq("historical")&r.model.isin(["D4","D5"])]
    extra=supplementary[supplementary.slice.eq("overall")&supplementary.split.eq("historical")&
                      supplementary.model.isin(["actual+D4a","actual+D4b","actual+D5g"])]
    pd.concat([baseline,extra],ignore_index=True,sort=False)[["model","n","MAE","RMSE","Bias","equal_hour_MAE"]].to_csv(
        R/"departure_matched_controls.csv",index=False)
    holiday = {"winter_vacation","summer_vacation","public_holiday","other_break"}
    scores=[]
    recon=pd.read_csv(R/"reconstruction_predictions.csv",parse_dates=["timestamp"])
    hh=[("factorial",h),("reconstruction",recon[recon.split.eq("historical")])]
    gate=a[a.timestamp.ge("2026-01-01") & a.observed.notna()].copy()
    # For the full Gate series use the same frozen calendar stage encoding.
    import run
    prior=run.previous().previous_round()
    _,calendar,_=prior.load_data()
    _,time_meta=run.timeline(calendar)
    a_long=gate.melt(id_vars=["timestamp","observed"],value_vars=["A3d","A4"],var_name="model",value_name="predicted")
    a_long=a_long.join(time_meta[["stage"]],on="timestamp").assign(error=lambda x:x.predicted-x.observed)
    for exp,frame in [*hh,("arrival",a_long)]:
        for name,z in frame[frame.stage.isin(holiday)].groupby("model"):
            e=z.error.to_numpy()
            scores.append({"experiment":exp,"model":name,"n":len(e),"days":z.timestamp.dt.normalize().nunique(),
                           "MAE":np.mean(np.abs(e)),"RMSE":np.sqrt(np.mean(e**2)),"Bias":np.mean(e)})
    pd.DataFrame(scores).to_csv(R/"holiday_metrics.csv",index=False)
    status={"validation_open_winner":val_lead,"validation_overall_winner":v2,
            "historical_overall_winner":all_lead,"historical_actual_winner":
                r[r.slice.eq("overall")&r.split.eq("historical")].nsmallest(1,"MAE").iloc[0].model}
    (R/"selection_summary.json").write_text(json.dumps(status,indent=2))


if __name__=="__main__":
    main()
