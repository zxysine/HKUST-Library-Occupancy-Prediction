"""Round 2: midnight issue, 16:00 target; original snapshots and D1 retained."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
WORK=ROOT/'work'
P=0.625
START=pd.Timestamp('2023-04-01')
BASE_END=pd.Timestamp('2025-07-01')
TEST_START=pd.Timestamp('2026-01-01')
HISTORY_END=pd.Timestamp('2026-09-30')
CONFIGS=[(kind,alpha) for kind in ['none','6hour','hourly'] for alpha in [0,0.1,1,10,100]]
g=pd.DataFrame(json.load(open(WORK/'gate_hourly_aggregated.json')))
g['time']=pd.to_datetime(g.daystr)+pd.to_timedelta(g.hour.astype(int),unit='h')
g=g.set_index('time').entries.astype(float)
update_file=OUT/'gate_updates.json'
updates=json.load(open(update_file))['result'][0]['data'] if update_file.exists() else []
if updates:
 u=pd.DataFrame(updates);u.index=pd.to_datetime(u.daystr)+pd.to_timedelta(u.hour.astype(int),unit='h');g=pd.concat([g,u.entries.astype(float)]);g=g[~g.index.duplicated(keep='last')]
end=max(pd.Timestamp('2026-09-29 23:00'),g.index.max())
ix=pd.date_range('2023-01-01',end,freq='h');arr=g.reindex(ix)
assert ix.is_unique and g.index.is_unique
lags=pd.concat([arr.shift(168*i) for i in range(1,5)],axis=1)
prev=lags.iloc[:,0];average=lags.mean(axis=1)
continuous=np.column_stack([prev.fillna(0),average.fillna(0)])
categorical=np.column_stack([np.eye(24)[ix.hour][:,1:],np.eye(7)[ix.dayofweek][:,1:],prev.isna(),average.isna()])
weekend=(ix.dayofweek>=5).astype(float)
def design(kind,mask):
 mean=continuous[mask].mean(axis=0);scale=continuous[mask].std(axis=0);scale=np.where(scale==0,1,scale)
 x=np.column_stack([np.ones(len(ix)),categorical,(continuous-mean)/scale])
 if kind!='none':
  group=ix.hour//6 if kind=='6hour' else ix.hour
  n=4 if kind=='6hour' else 24
  interaction=np.column_stack([weekend*(group==j) for j in range(1,n)])
  x=np.column_stack([x,interaction])
 return x,mean,scale
fit_log=[]
def predict(kind,alpha,end,phase):
 mask=(ix>=START)&(ix<end)&arr.notna()
 x,mean,scale=design(kind,mask)
 a=x[mask];y=arr[mask].to_numpy()
 if alpha==0:b=np.linalg.lstsq(a,y,rcond=None)[0]
 else:
  penalty=np.eye(a.shape[1]);penalty[0,0]=0
  b=np.linalg.solve(a.T@a+alpha*penalty,a.T@y)
 fit_log.append(dict(phase=phase,kind=kind,alpha=alpha,train_end_exclusive=str(end),train_rows=int(mask.sum()),continuous_mean=mean.tolist(),continuous_scale=scale.tolist(),features=x.shape[1],rank=int(np.linalg.matrix_rank(a))))
 return np.maximum(0,x@b)
raw=json.load(open(WORK/'headcount_audit_response.json'))['result'][0]['data']
keys={(r['day'],r['hour']):(r['count'],r['positive_rows']) for r in json.load(open(WORK/'headcount_datestring.json'))['result'][0]['data']}
hc={}
for r in raw:
 t=pd.Timestamp(r['datestamp'],unit='ms')-pd.Timedelta(hours=8)
 if t not in ix:continue
 assert t.hour==int(r['hour']) and keys[(str(t.date()),r['hour'])]==(r['count'],r['positive_rows'])
 if t.hour==16 and t>=pd.Timestamp('2025-02-01') and r['count']==21 and r['floors']==9 and r['people_sum']>0:hc[t]=r['people_sum']
if (OUT/'headcount_updates.json').exists():
 for r in json.load(open(OUT/'headcount_updates.json'))['result'][0]['data']:
  t=pd.Timestamp(r['timestamp'])
  if t in ix and t.hour==16 and r['count']==21 and r['floors']==9 and r['people_sum']>0:hc[t]=r['people_sum']
hc=pd.Series(hc).sort_index()
lag=np.arange(96);weights=(1-P)**lag
# Imputer is a separate A2 OLS model, fixed across all configurations within a fold.
# Historical test retains the FIRST ROUND imputer, fitted before 2025-07-01.
base_imputer=predict('none',0,BASE_END,'frozen_round1_imputer')
old_entries=pd.read_csv(ROOT/'outputs/round1/entries.csv',index_col=0,parse_dates=True)
assert np.max(np.abs(base_imputer[:len(old_entries)]-old_entries.A2))<1e-6

def occupancy(times,entry_pred,imputer):
 indices=ix.get_indexer(times)
 assert np.all(indices>=96)
 ids=indices[:,None]-1-lag
 observed=arr.to_numpy()[ids]
 past=np.where(np.isnan(observed),imputer[ids],observed)
 daily=lag<16
 return np.where(daily,entry_pred[ids],past)@weights

def entry_metric(times,pred,hour):
 t=times.normalize()+pd.Timedelta(hours=hour);idx=ix.get_indexer(t);truth=arr.to_numpy()[idx];ok=np.isfinite(truth)
 return int(ok.sum()),float(np.abs(pred[idx][ok]-truth[ok]).mean())
folds=[('F1','2025-02-01','2025-05-01'),('F2','2025-05-01','2025-07-01'),('F3','2025-07-01','2025-10-01'),('F4','2025-10-01','2026-01-01')]
validation=[]
for name,start,stop in folds:
 start=pd.Timestamp(start);stop=pd.Timestamp(stop);times=hc.index[(hc.index>=start)&(hc.index<stop)]
 assert len(times)>0
 imputer=predict('none',0,start,name+'_imputer')
 for kind,alpha in CONFIGS:
  pred=predict(kind,alpha,start,name)
  occ=occupancy(times,pred,imputer)
  for t,v,y in zip(times,occ,hc.loc[times]):
   i14=ix.get_loc(t.normalize()+pd.Timedelta(hours=14));i15=i14+1
   validation.append(dict(fold=name,time=t,kind=kind,alpha=alpha,actual=y,prediction=v,entry14_actual=arr.iloc[i14],entry14_prediction=pred[i14],entry15_actual=arr.iloc[i15],entry15_prediction=pred[i15]))
v=pd.DataFrame(validation);v['error']=v.prediction-v.actual
rows=[]
for (kind,alpha),z in v.groupby(['kind','alpha'],sort=False):
 row=dict(interaction=kind,alpha=alpha,n=len(z),occupancy_MAE=z.error.abs().mean(),occupancy_bias=z.error.mean())
 for hour in [14,15]:
  ok=z[f'entry{hour}_actual'].notna();row[f'entry{hour}_n']=int(ok.sum());row[f'entry{hour}_MAE']=(z.loc[ok,f'entry{hour}_actual']-z.loc[ok,f'entry{hour}_prediction']).abs().mean()
 for fold,q in z.groupby('fold'):row[fold+'_MAE']=q.error.abs().mean()
 rows.append(row)
table=pd.DataFrame(rows).sort_values('occupancy_MAE',kind='stable');table.to_csv(OUT/'validation_15_configs.csv',index=False)
best=table.iloc[0];kind=str(best.interaction);alpha=float(best.alpha)
chosen=predict(kind,alpha,TEST_START,'final_A3');a2=predict('none',0,TEST_START,'final_A2')
a0=prev.fillna(pd.Series(base_imputer,index=ix)).to_numpy()
times=hc.index[(hc.index>=TEST_START)&(hc.index<HISTORY_END)]
test=pd.DataFrame(dict(actual=hc.loc[times],A3_D1=occupancy(times,chosen,base_imputer),A2_D1=occupancy(times,a2,base_imputer),A0_D1=occupancy(times,a0,base_imputer)),index=times)
test['weekly_headcount']=hc.reindex(times-pd.Timedelta(days=7)).to_numpy()
# Original round1 A0+D1 must be reproduced before reporting comparisons.
old=pd.read_csv(ROOT/'outputs/round1/occupancy_checks.csv',index_col=0,parse_dates=True)
assert np.max(np.abs(test.A0_D1-old.loc[times,'day_ahead_D1']))<1e-6
common=test.dropna();common.index.name='time';common.to_csv(OUT/'historical_predictions.csv')
comparisons=[]
for model in ['A3_D1','A2_D1','A0_D1','weekly_headcount']:
 e=common[model]-common.actual
 comparisons.append(dict(period='historical_backtest_2026',model=model,n=len(e),MAE=e.abs().mean(),bias=e.mean(),RMSE=np.sqrt(np.mean(e**2))))
summary=pd.DataFrame(comparisons);summary.to_csv(OUT/'baseline_comparison.csv',index=False)
monthly=[]
for month,z in common.groupby(common.index.to_period('M')):
 row=dict(month=str(month),n=len(z))
 for model in ['A3_D1','A2_D1','A0_D1','weekly_headcount']:row[model+'_MAE']=(z[model]-z.actual).abs().mean()
 row['gain_vs_A0']=row['A0_D1_MAE']-row['A3_D1_MAE'];row['gain_vs_weekly']=row['weekly_headcount_MAE']-row['A3_D1_MAE'];monthly.append(row)
pd.DataFrame(monthly).to_csv(OUT/'monthly_comparison.csv',index=False)
v.to_csv(OUT/'rolling_predictions.csv',index=False)
independent_times=hc.index[hc.index>=HISTORY_END]
# Require all 80 pre-midnight history hours, all weekly predictors for 00–15, and both truth/baseline labels.
independent=[]
for t in independent_times:
 i=ix.get_loc(t);future=np.arange(i-16,i);past=np.arange(i-96,i-16)
 complete=arr.iloc[past].notna().all() and lags.iloc[future].notna().all().all() and t-pd.Timedelta(days=7) in hc.index
 if complete:independent.append(t)
meta=dict(selected=dict(interaction=kind,alpha=alpha),p=P,folds=folds,headcount_counts={name:int(v[v.fold==name].time.nunique()) for name,_,_ in folds},gate_last=str(g.index.max()),headcount_last=str(hc.index.max()),independent_candidates=len(independent_times),independent_complete=len(independent),fit_log=fit_log,sha256={name:hashlib.sha256((WORK/name).read_bytes()).hexdigest() for name in ['gate_hourly_aggregated.json','headcount_audit_response.json','headcount_datestring.json']})
if independent:
 ts=pd.DatetimeIndex(independent);q=pd.DataFrame(dict(actual=hc.loc[ts],A3_D1=occupancy(ts,chosen,base_imputer),A2_D1=occupancy(ts,a2,base_imputer),A0_D1=occupancy(ts,a0,base_imputer),weekly_headcount=hc.reindex(ts-pd.Timedelta(days=7)).to_numpy()),index=ts);q.to_csv(OUT/'independent_predictions.csv')
 for model in q.columns[1:]:
  e=q[model]-q.actual;comparisons.append(dict(period='independent_updated',model=model,n=len(e),MAE=e.abs().mean(),bias=e.mean(),RMSE=np.sqrt(np.mean(e**2))))
 pd.DataFrame(comparisons).to_csv(OUT/'baseline_comparison.csv',index=False)
(OUT/'experiment.json').write_text(json.dumps(meta,indent=2))
print(table.round(3).to_string(index=False));print(summary.round(3).to_string(index=False));print(pd.DataFrame(monthly).round(2).to_string(index=False));print('independent',len(independent_times),len(independent))
