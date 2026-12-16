"""Export every model × upstream hourly estimate for the 2026 historical forecast window."""
import gzip
import io
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from data import ROOT,FLOORS,SOURCES,temporal
from models import CANDIDATES,apply_open,support

R=ROOT/"results"


def main():
    totals=pd.read_csv(R/"frozen_upstream.csv",parse_dates=["timestamp"]).set_index("timestamp").loc["2026"]
    raw=pd.read_csv(R/"headcount_audit.csv",parse_dates=["timestamp"]).set_index("timestamp")
    used=raw[raw.selected].copy()
    used["status"]=used.operating_regime
    meta=temporal(totals.index)
    tag=support(meta,used[used.index<"2026"])
    measured=used[FLOORS].reindex(meta.index)
    with (R/"hourly_historical.csv.gz").open("wb") as disk:
        with gzip.GzipFile(fileobj=disk,mode="wb",filename="",mtime=0) as compressed:
            with io.TextIOWrapper(compressed,encoding="utf-8",newline="") as page:
                first=True
                for candidate in CANDIDATES:
                    with (ROOT/"models"/f"{candidate}.pkl").open("rb") as file:
                        fit=pickle.load(file)
                    for name in SOURCES:
                        m=totals[name].to_numpy()
                        shares=fit.predict(meta,m)
                        r,n=apply_open(shares,m)
                        np.testing.assert_allclose(n.sum(axis=1),m,rtol=1e-10)
                        out=pd.DataFrame({"timestamp":totals.index,
                            "model":candidate,"source":name,"total":m,"opening_reference":meta.status.to_numpy(),
                            "support":tag,"has_valid_five_floor_label":measured.notna().all(axis=1).to_numpy()})
                        for i,k in enumerate(FLOORS):
                            out[f"share_{k}"]=r[:,i]
                            out[f"predicted_{k}"]=n[:,i]
                            out[f"observed_{k}"]=measured[k].to_numpy()
                        out.to_csv(page,index=False,header=first,float_format="%.8f")
                        first=False
    print(f"Hourly estimates exported for {len(totals):,} historical hours × {len(CANDIDATES)*len(SOURCES)} candidates.")


if __name__=="__main__":
    main()
