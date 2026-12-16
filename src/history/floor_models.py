"""Constrained compositional allocation families. Inputs are time and a supplied total."""
from dataclasses import dataclass
from itertools import product
import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
import xgboost as xgb

from data import FLOORS,STAGES

SEED=261217
EPS=1e-10
CANDIDATES=["F1a","F1b","F2a","F2b","F3a","F3b","F4a","F4b","F4c",
            "F5a","F5b","F5c","F5d","F5e","F6a","F6b","F6c","F6d","F7a","F7b","F7c"]
BLOCKS={"a":[8,12,18,21,24],"b":[8,11,14,17,19,21,24]}
XGB_OPTIONS=[(2,.06,8,260),(3,.045,12,320),(4,.035,18,360)]


def specs(m):
    if m.startswith("F1"):
        return [{}]
    if m.startswith("F2"):
        return [{"lam":i} for i in [0.,14.,50.]]
    if m=="F3a":
        return [{"lam":i,"bin":b} for i,b in product([8.,35.],["fixed","quantile"])]
    if m=="F3b":
        return [{"lam":i,"bin":b,"first":k} for i,b,k in product([14.,50.],["fixed","quantile"],["time","total"])]
    if m.startswith("F4"):
        return [{"lam":i,"bin":b} for i,b in product([18.,65.],["fixed","quantile"])]
    if m=="F5e":
        return [{"lam":l,"wt":1,"ix":a} for l,a in product([.002,.025],["none","time_total","context","all"])]
    if m.startswith("F5"):
        return [{"lam":l,"wt":w} for l,w in product([.002,.025],[0,1])]
    if m.startswith("F6"):
        return [{"lam":l,"wt":1} for l in [.0004,.004,.04,.15]]
    if m=="F7c":
        return [{"config":i,"enhanced":e} for i,e in product(range(len(XGB_OPTIONS)),[False,True])]
    return [{"config":0,"enhanced":m=="F7b"}]


def norm(p):
    p=np.clip(np.asarray(p,dtype=float),0.,None)
    s=p.sum(axis=1,keepdims=True)
    if (s<=0).any() or not np.isfinite(p).all():
        raise ValueError("Invalid predicted floor probability")
    return p/s


def apply_open(p,total,confirmed=None):
    total=np.asarray(total,dtype=float)
    p=np.asarray(p,dtype=float)
    if not np.isfinite(total).all() or (total<0).any():
        raise ValueError("Total must be finite and nonnegative")
    mask=np.ones_like(p,dtype=bool) if confirmed is None else np.asarray(confirmed,dtype=bool)
    permitted=(p*mask).sum(axis=1)
    bad=(permitted<=0)&(total>0)
    if bad.any():
        raise ValueError("Positive total with no supported open floor")
    fixed=np.divide(p*mask,permitted[:,None],out=np.zeros_like(p),where=permitted[:,None]>0)
    return fixed,fixed*total[:,None]


def largest_remainder(shares,total):
    total=float(total)
    if total<0 or not np.isfinite(total):
        raise ValueError("Invalid total for integer rounding")
    target=int(np.floor(total+.5))
    if target==0:
        return np.zeros(5,int)
    estimated=np.asarray(shares)*target
    base=np.floor(estimated).astype(int)
    extra=target-int(base.sum())
    ranked=np.argsort(-(estimated-base),kind="stable")
    ranked=ranked[base[ranked]<estimated[ranked]]
    if extra<0 or extra>len(ranked):
        raise ValueError("Invalid shares for integer allocation")
    base[ranked[:extra]]+=1
    return base


def hours_bin(frame,choice="b"):
    return np.searchsorted(BLOCKS[choice],frame.hour,side="right")-1


def bin_keys(frame,total,threshold,choice):
    return {"h":hours_bin(frame,choice),"n":np.searchsorted(threshold,total,side="left"),
            "w":frame.weekend.astype(int).to_numpy(),"s":pd.Categorical(frame.stage,categories=STAGES).codes}


def group_averages(r,key_dict,fields):
    table={}
    keys=zip(*(key_dict[f] for f in fields))
    for i,t in enumerate(keys):
        old=table.get(t)
        if old is None:
            table[t]=[1,r[i].copy()]
        else:
            old[0]+=1
            old[1]+=r[i]
    return {k:(n,s/n) for k,(n,s) in table.items()}


@dataclass
class GroupFit:
    global_share: np.ndarray
    threshold: np.ndarray
    choice: str
    lam: float
    seq: list
    tables: dict

    def predict(self,meta,total,with_info=False):
        key=bin_keys(meta,total,self.threshold,self.choice)
        out=np.repeat(self.global_share[None,:],len(meta),axis=0)
        last=np.zeros(len(meta),int)
        for level,name in enumerate(self.seq,1):
            values=self.tables[name]
            for i,t in enumerate(zip(*(key[f] for f in name))):
                if any(z==-1 for z in t) or t not in values:
                    continue
                n,v=values[t]
                out[i]=(v*n+self.lam*out[i])/(n+self.lam)
                last[i]=level
        return (norm(out),last) if with_info else norm(out)

    def export(self):
        return {"global":self.global_share.tolist(),"thresholds":self.threshold.tolist(),"choice":self.choice,
                "lambda":self.lam,"sequence":self.seq,
                "groups": [{"scope":name,"key":[int(k) for k in key],"n":n,"share":p.tolist()} for name,tab in self.tables.items()
                           for key,(n,p) in tab.items()]}


def groupfit(m,cfg,frame,total,y):
    r=y/total[:,None]
    avg=np.mean(r,axis=0) if m!="F1b" else y.sum(axis=0)/total.sum()
    threshold=np.array([500,1000,1500]) if cfg.get("bin","fixed")=="fixed" else np.quantile(total,[.25,.5,.75])
    seq={"F1a":[],"F1b":[],"F2a":["h"],"F2b":["h"],"F3a":["n"],
        "F3b":["n","h","hn"] if cfg.get("first")=="time" else ["h","n","hn"],
        "F4a":["n","h","hn","hnw"],"F4b":["n","h","hn","hns"],
        "F4c":["n","h","hn","hnw","hns","hnws"]}[m]
    choice="a" if m=="F2a" else "b"
    keys=bin_keys(frame,total,threshold,choice)
    return GroupFit(avg,threshold,choice,cfg.get("lam",0.),seq,{s:group_averages(r,keys,s) for s in seq})


def knots(x):
    x=np.asarray(x)
    lo=float(x.min())
    hi=float(x.max())
    if lo==hi:
        hi=lo+1
    inner=np.unique(np.quantile(x,[.23,.5,.77]))
    inner=inner[(lo<inner)&(inner<hi)]
    return np.r_[np.repeat(lo,4),inner,np.repeat(hi,4)]


def spline(x,k):
    # Clamp at training boundaries. Out-of-range requests are labelled extrapolation.
    return BSpline.design_matrix(np.clip(x,k[0],k[-1]),k,3).toarray()


@dataclass
class Encoder:
    kind: str
    config: dict
    hour_min: float
    hour_max: float
    n_min: float
    n_max: float
    hour_knots: np.ndarray
    n_knots: np.ndarray

    @classmethod
    def on(cls,m,cfg,meta,total):
        h=meta.hour.to_numpy()
        n=np.log1p(total)
        return cls(m,cfg,h.min(),h.max(),n.min(),n.max(),knots(h),knots(n))

    def matrix(self,frame,total):
        n=np.clip(np.log1p(total),self.n_min,self.n_max)
        h=np.clip(frame.hour.to_numpy(),self.hour_min,self.hour_max)
        t=(h-16)/5
        sz=(n-6.6)/1.4
        night=frame.status.eq("lg1_reference").astype(float).to_numpy()
        cal=np.array([(frame.stage==s).to_numpy() for s in STAGES[1:]]).T.astype(float)
        wk=frame.weekend.astype(float).to_numpy()[:,None]
        if self.kind.startswith("F7"):
            cols=[h,sz,wk[:,0],*cal.T]
            names=["hour","log_total","weekend",*STAGES[1:]]
            if self.config["enhanced"]:
                cols+= [frame.term_week.to_numpy(),frame.to_exam.to_numpy(),frame.open_delta.to_numpy(),
                        frame.close_delta.to_numpy(),night,
                        frame.status.eq("exam_extension_reference").to_numpy(dtype=float)]
                names+=["term_week","days_to_exam","regular_open_delta","regular_close_delta",
                         "only_lg1_reference","exam_extension_reference"]
            return np.column_stack(cols),[],names
        m=self.kind
        x=[np.ones((len(h),1))]
        rough=[]
        if m.startswith("F5"):
            x += [t[:,None]]
            if m!="F5a": x += [sz[:,None]]
            if m in ["F5c","F5d","F5e"]: x += [wk]
            if m in ["F5d","F5e"]: x += [cal]
            if m=="F5e":
                if self.config["ix"] in ["time_total","all"]: x += [(t*sz)[:,None]]
                if self.config["ix"] in ["context","all"]:
                    x += [t[:,None]*wk,t[:,None]*cal,sz[:,None]*cal]
        else:
            h_s=spline(h,self.hour_knots)
            n_s=spline(n,self.n_knots)
            x += [h_s]
            rough.append((1,h_s.shape[1]))
            if m!="F6a":
                rough.append((1+h_s.shape[1],n_s.shape[1]))
                x += [n_s]
            if m in ["F6c","F6d"]: x += [wk,cal]
            if m=="F6d":
                # Low rank tensor interaction. Main spline terms stay intact.
                x += [(h_s[:,1::2,None]*n_s[:,None,1::2]).reshape(len(h),-1)]
        return np.column_stack(x),rough,[]


def rel_logits(x,coef):
    v=x@coef
    return np.column_stack([v[:,:2],np.zeros(len(v)),v[:,2:]])


@dataclass
class LearnedFit:
    encoder: Encoder
    coef: np.ndarray | None = None
    booster: object = None
    metadata: dict | None = None

    def predict(self,meta,total,with_info=False):
        x,_,_=self.encoder.matrix(meta,total)
        score=self.booster.predict(xgb.DMatrix(x,nthread=2)) if self.booster is not None else None
        z=rel_logits(x,self.coef) if score is None else np.c_[score[:,:2],np.zeros(len(score)),score[:,2:]]
        out=softmax(z,axis=1)
        return (out,np.full(len(meta),1)) if with_info else out


def train_logit(meta,total,y,m,cfg):
    enc=Encoder.on(m,cfg,meta,total)
    x,rough,_=enc.matrix(meta,total)
    n,nf=x.shape
    lam=cfg["lam"]
    p=np.eye(nf)*lam
    p[0,0]=lam*.0001
    if m.startswith("F6"):
        # The spline bases sum to one. A positive ridge term plus difference
        # penalties makes the redundant intercept representation determinate.
        p*=.18
        for start,k in rough:
            diff=np.diff(np.eye(k),n=2,axis=0)
            p[start:start+k,start:start+k] += 3*lam*(diff.T@diff)
    weights=total/total.mean() if cfg.get("wt") else np.ones(n)
    r=y/total[:,None]
    target=(r*weights[:,None])[:,[0,1,3,4]]
    weights=weights[:,None]
    r_full=r*weights

    def objective(par):
        b=par.reshape(nf,4)
        raw=rel_logits(x,b)
        den=logsumexp(raw,axis=1,keepdims=True)
        grad=x.T@((np.exp(raw-den)*weights)[:,[0,1,3,4]]-target)/n+p@b
        loss=np.sum(r_full*(den-raw))/n+.5*np.sum(b*(p@b))
        return loss,grad.ravel()

    start=np.zeros((nf,4))
    avg=r.mean(axis=0)
    start[0]=np.log((avg[[0,1,3,4]]+.001)/(avg[2]+.001))
    model=minimize(objective,start.ravel(),jac=True,method="L-BFGS-B",options={"maxiter":420,"ftol":1e-10})
    if not model.success or not np.isfinite(model.fun): raise RuntimeError(f"{m}: {model.message}")
    return LearnedFit(enc,model.x.reshape(nf,4),metadata={"parameter_count":nf*4,"iterations":model.nit,"loss":model.fun,
        "edf_penalty_geometry":float(4*np.trace(np.linalg.solve((x.T@x)/n+p,(x.T@x)/n))) if m.startswith("F6") else None})


def train_boost(meta,total,y,m,cfg,quick=False):
    enc=Encoder.on(m,cfg,meta,total)
    x,_,names=enc.matrix(meta,total)
    logs=np.log((y[:,[0,1,3,4]]+.5)/(y[:,[2]]+.5))
    depth,eta,child,cap=XGB_OPTIONS[cfg["config"]]
    cap=24 if quick else cap
    params={"max_depth":depth,"eta":eta,"min_child_weight":child,"reg_lambda":5.,"subsample":.9,
            "colsample_bytree":.9,"tree_method":"hist","nthread":2,"objective":"reg:squarederror","eval_metric":"rmse","seed":SEED}
    cut=meta.index.max().normalize()-pd.Timedelta(days=58)
    val=np.asarray(meta.index>=cut)
    if val.sum()>=20 and (~val).sum()>=100:
        # Only earlier-than-outer-cutoff observations contribute to early stopping.
        local=Encoder.on(m,cfg,meta[~val],total[~val])
        xx,_,_=local.matrix(meta,total)
        d=xgb.train(params,xgb.DMatrix(xx[~val],label=logs[~val],nthread=2),num_boost_round=cap,
                    evals=[(xgb.DMatrix(xx[val],label=logs[val],nthread=2),"early")],
                    early_stopping_rounds=23,verbose_eval=False)
        rounds=d.best_iteration+1
    else:
        rounds=min(cap,90)
    b=xgb.train(params,xgb.DMatrix(x,label=logs,nthread=2),num_boost_round=rounds,verbose_eval=False)
    gains=b.get_score(importance_type="total_gain")
    return LearnedFit(enc,booster=b,metadata={"parameter_count":sum(s.count('leaf=') for s in b.get_dump()),
        "rounds":rounds,"xgb_params":params,"gain":{k:float(gains.get(f"f{i}",0.)) for i,k in enumerate(names)}})


def train(name,cfg,meta,quick=False):
    y=meta[FLOORS].to_numpy(dtype=float)
    total=meta.five.to_numpy(dtype=float)
    assert (total>0).all()
    if name.startswith(("F1","F2","F3","F4")):
        return groupfit(name,cfg,meta,total,y)
    if name.startswith("F7"):
        return train_boost(meta,total,y,name,cfg,quick)
    return train_logit(meta,total,y,name,cfg)


def support(meta,fitframe):
    results=np.full(len(meta),"extrapolation",object)
    for s,idx in meta.groupby("status").indices.items():
        other=fitframe[fitframe.status.eq(s)]
        if not len(other):
            continue
        counts=other.hour.value_counts()
        h=meta.iloc[idx].hour.to_numpy()
        results[idx]=np.where(pd.Series(h).map(counts).fillna(0).to_numpy()>=10,"supported",
                             np.where((h>=other.hour.min())&(h<=other.hour.max()),"interpolation","extrapolation"))
    return results
