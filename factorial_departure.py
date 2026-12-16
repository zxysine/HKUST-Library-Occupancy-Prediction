"""Aggregate departure calibration for a common 168-hour lookback."""
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import least_squares
from scipy.special import expit, logit

FAMILIES = ["D1","D2","D3a","D3b","D4","D5","D6","D7"]
PERIODS = ["00–08","08–12","12–14","14–18","18–20","20–24"]
PHASES = ["teaching","study","exam","winter_vacation","summer_vacation","public_holiday","short_term","other_break"]
GROUPS = ["weekday","weekend"]
AGES = np.arange(168,dtype=float)[::-1]
EPS = 1e-7
PENALTIES = {"D4": [0.,.01,.1,1.], "D5":[.003,.03,.3,3.]}


@njit
def occupancy_grid(x, bins, p):
    n,length = x.shape
    ans = np.zeros(n)
    jac = np.zeros((n,len(p)))
    for i in range(n):
        state = np.zeros(length)
        for j in range(length):
            state[j] = ans[i]
            ans[i] = (1-p[bins[i,j]])*ans[i] + x[i,j]
        survival = 1.
        for j in range(length-1,-1,-1):
            group = bins[i,j]
            jac[i,group] -= state[j]*survival
            survival *= (1-p[group])
    return ans,jac


def mixture(params, age):
    alpha, slow, ratio = params
    fast = slow + (.9999-slow)*ratio
    survive_fast = (1-fast)**age
    survive_slow = (1-slow)**age
    ds = -age * survive_slow / (1-slow)
    df = -age * survive_fast / (1-fast)
    weights = alpha*survive_fast+(1-alpha)*survive_slow
    jac = np.column_stack((survive_fast-survive_slow,
                           alpha*df*(1-ratio)+(1-alpha)*ds,
                           alpha*df*(.9999-slow)))
    return weights,jac


def weibull(params, age):
    scale, shape = params
    relative = age/scale
    log_rel = np.log(np.maximum(relative,EPS))
    H = relative**shape
    survival = np.exp(-H)
    jac = np.column_stack((survival*H*shape/scale,-survival*H*log_rel))
    return survival,jac


def labels(name):
    if name in ["D4","D5g","D5"]:
        base = [f"{d} {h}" for d in GROUPS for h in PERIODS]
        return base + ([f"log_odds_delta {v}" for v in PHASES[1:]] if name=="D5" else [])
    return {"D1":["all"],"D2":GROUPS,"D3a":["00–08","08–18","18–24"],"D3b":PERIODS,
            "D6":["alpha","p_slow","p_fast"],"D7":["lambda","k"]}[name]


@dataclass
class Fit:
    name: str
    vector: np.ndarray
    stats: dict
    starts: list

    def reported(self):
        p = self.vector
        if self.name == "D6":
            return np.array([p[0], p[1], p[1]+(.9999-p[1])*p[2]])
        if self.name in ["D5","D5g"]:
            return np.r_[expit(p[:12]),p[12:]]
        return p.copy()

    def predict(self, x, all_bins):
        return evaluator(self.name,x,all_bins,self.vector)[0]

    def probabilities(self):
        if self.name not in ["D5","D5g"]:
            return self.vector.copy()
        p = np.tile(self.vector[:12],len(PHASES))
        if self.name=="D5":
            p += np.repeat(np.r_[0,self.vector[12:]],12)
        return expit(p)


def evaluator(model, x, bins, params):
    if model in ["D6","D7"]:
        w,grad = (mixture if model=="D6" else weibull)(params,AGES)
        return x@w,x@grad
    if model in ["D5","D5g"]:
        logits = np.tile(params[:12],len(PHASES))
        if model=="D5":
            logits += np.repeat(np.r_[0.,params[12:]],12)
        p = expit(logits)
        pred,jac = occupancy_grid(x,bins["D5"],p)
        local = (jac * (p*(1-p))).reshape(len(x),len(PHASES),12)
        full = local.sum(axis=1)
        if model=="D5":
            full = np.c_[full, local.sum(axis=2)[:,1:]]
        return pred,full
    return occupancy_grid(x,bins[model],params)


def fit(model,x,bins,y,center,lam,rng,smoke=False):
    ranges = {"D6":([0.,.001,.0001],[1.,.998,.9999]),
              "D7":([.07,.15],[96.,5.]),
              "D5g":([-9.]*12,[9.]*12),
              "D5":([-9.]*12+[-4.]*(len(PHASES)-1),[9.]*12+[4.]*(len(PHASES)-1))}
    lower, upper = [np.asarray(b,dtype=float) for b in ranges.get(model,([0.]*len(center),[1.]*len(center)))]
    starts = [center.copy()]
    if not smoke:
        if model=="D6":
            starts += [np.array([a,b,c]) for a,b,c in [(.2,.2,.5),(.8,.08,.75),(.5,.5,.15),(.1,.7,.7),(.95,.007,.55),(.05,.05,.98)]]
            starts += [np.array([rng.uniform(.05,.95),rng.uniform(.01,.8),rng.uniform(.05,.95)]) for j in range(5)]
        elif model=="D7":
            starts += [np.array([s,k]) for s,k in [(1.,.4),(2.,2.),(.4,3.),(5.,.7),(10.,.25)]]
        else:
            starts += [np.clip(center + rng.normal(0,.10,len(center)),lower,upper)]
    # The penalty scale matches the previous round's per-1000-person loss.
    weight = np.full(len(center),np.sqrt(len(y)*lam/len(center)))
    if model in ["D5","D5g"]:
        weight[:12] = .5*np.sqrt(len(y)*lam/12)
        weight[12:] = np.sqrt(len(y)*lam/(len(PHASES)-1))
    last = {}

    def evaluate(theta):
        if "theta" not in last or not np.array_equal(last["theta"],theta):
            pred,jac = evaluator(model,x,bins,theta)
            last.update(theta=theta.copy(),pred=pred,jac=jac)
        return last["pred"],last["jac"]

    def residual(theta):
        pred,_ = evaluate(theta)
        return np.r_[(pred-y)/1000,weight*(theta-center)]

    def jacobian(theta):
        _,jac = evaluate(theta)
        return np.vstack((jac/1000,np.diag(weight)))

    estimates = [least_squares(residual,np.clip(st,lower+EPS,upper-EPS),jac=jacobian,
                               bounds=(lower,upper),max_nfev=135,ftol=1e-8,xtol=1e-8,gtol=1e-8)
                 for st in starts]
    success = [v for v in estimates if v.success and np.isfinite(v.cost)]
    if not success:
        raise RuntimeError(f"{model} did not converge")
    best = min(success,key=lambda v:v.cost)
    pred,jac = evaluate(best.x)
    s = np.linalg.svd(jac,compute_uv=False)
    info = {"train_n":len(y),"train_mae":np.abs(pred-y).mean(),"train_rmse":np.sqrt(np.mean((pred-y)**2)),
            "lambda":lam,"local_rank":np.linalg.matrix_rank(jac),"jac_condition":s[0]/s[-1] if s[-1] > 1e-10 else np.inf,
            "starts":len(starts),"converged":len(success),"params_on_bound":int(np.sum((best.x-lower<2e-6)|(upper-best.x<2e-6)))}
    start_log = [{"start":i,"success":v.success,"cost":v.cost,"initial":st.tolist(),"solution":v.x.tolist(),
                  "iterations":v.nfev,"near_best":bool(v.success and v.cost<=best.cost + 1e-4*max(best.cost,EPS))}
                 for i,(st,v) in enumerate(zip(starts,estimates))]
    return Fit(model,best.x,info,start_log)


def checks():
    np.testing.assert_allclose(weibull(np.array([-1/np.log1p(-.625),1.]),AGES)[0], (1-.625)**AGES,atol=1e-14)
    x=np.array([[9., 5., 2.]])
    bins=np.array([[0,1,0]],dtype=np.int64)
    p=np.array([.3,.7])
    val,jac=occupancy_grid(x,bins,p)
    assert np.allclose(val,[7.39])
    for q in range(2):
        d=np.eye(2)[q]*1e-6
        np.testing.assert_allclose((occupancy_grid(x,bins,p+d)[0]-occupancy_grid(x,bins,p-d)[0])/2e-6,jac[:,q])
    for fn,q in [(weibull,np.array([2.,1.3])),(mixture,np.array([.35,.2,.8]))]:
        for i in range(len(q)):
            d=np.eye(len(q))[i]*1e-6
            np.testing.assert_allclose((fn(q+d,AGES)[0]-fn(q-d,AGES)[0])/2e-6,fn(q,AGES)[1][:,i],atol=1e-9)
