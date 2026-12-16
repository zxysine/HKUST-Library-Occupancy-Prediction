"""Predict an allocation from date, time and total using frozen F weights."""
import argparse
import json
import pickle

import numpy as np
import pandas as pd

from data import ROOT,FLOORS,temporal
from models import apply_open,largest_remainder


def forecast(timestamp,total,name=None,confirmed_closed=()):
    t=pd.Timestamp(timestamp)
    if t.tz is not None:
        t=t.tz_convert("Asia/Hong_Kong").tz_localize(None)
    meta=temporal(pd.DatetimeIndex([t]))
    winner=json.loads((ROOT/"results/selection.json").read_text())["primary"]
    name=name or winner
    from models import CANDIDATES
    if name not in CANDIDATES: raise ValueError("Unknown model")
    value=float(total)
    if not np.isfinite(value) or value<0: raise ValueError("Total must be nonnegative and finite")
    blocked={str(k).replace("G/F","GF") for k in confirmed_closed}
    if blocked-set(FLOORS): raise ValueError("Unknown closed floor")
    with (ROOT/"models"/f"{name}.pkl").open("rb") as file:
        fit=pickle.load(file)
    mask=np.array([[k not in blocked for k in FLOORS]])
    share,count=apply_open(fit.predict(meta,np.array([value])),[value],mask)
    p=share[0]
    h=float(meta.hour.iloc[0])
    regime=meta.status.iloc[0]
    table=pd.read_csv(ROOT/"results/training_support.csv")
    z=table[table.status.eq(regime)]
    n=int(z.loc[z.hour.eq(h),"n"].sum())
    label="supported" if n>=10 else ("interpolation" if z.hour.min()<=h<=z.hour.max() else "extrapolation")
    if blocked==set(FLOORS)-{"LG1"}:
        label="confirmed opening rule"
    rounded=largest_remainder(p,value)
    return {"timestamp_HKT":str(t),"model":name,"total":value,"operating_reference":regime,
            "data_support":label,"training_rounds_same_regime_hour":n,
            "integer_total":int(rounded.sum()),"floors":{("G/F" if k=="GF" else k):{
                "confirmed_closed":k in blocked,"share":float(p[i]),"people":float(count[0,i]),
                "integer_people":int(rounded[i])} for i,k in enumerate(FLOORS)}}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("timestamp")
    p.add_argument("total",type=float)
    p.add_argument("--model")
    p.add_argument("--closed",nargs="*",default=[])
    a=p.parse_args()
    print(json.dumps(forecast(a.timestamp,a.total,a.model,a.closed),ensure_ascii=False,indent=2))
