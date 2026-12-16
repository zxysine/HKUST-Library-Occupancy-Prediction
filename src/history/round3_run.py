from pathlib import Path
import json
import numpy as np
import pandas as pd
from academic_dates import calendar
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
# Reuse the second-round loaders and regression implementation without executing its experiments.
code=(ROOT/'outputs/round2/run.py').read_text().split('folds=')[0]
# Preserve original file's ROOT/OUT for its loader, then restore this round's output directory.
ns={'__file__':str(ROOT/'outputs/round2/run.py')};exec(code,ns)
ix=ns['ix'];arr=ns['arr'];hc=ns['hc'];base=ns['base_imputer'];prev=ns['prev'];lags=ns['lags']
# Full historical labels (15:00 before Feb 2025) used only in earlier-date calibration.
raw=json.load(open(ROOT/'work/headcount_audit_response.json'))['result'][0]['data']
train_hc={}
for r in raw:
 t=pd.Timestamp(r['datestamp'],unit='ms')-pd.Timedelta(hours=8)
 if t in ix and t>=pd.Timestamp('2023-04-01') and r['count']==21 and r['floors']==9 and r['people_sum']>0 and t.hour==(15 if t<pd.Timestamp('2025-02-01') else 16):train_hc[t]=r['people_sum']
train_hc.update(hc.to_dict());labels=pd.Series(train_hc).sort_index()
cal=calendar(ix);cal.to_csv(OUT/'calendar_hourly.csv')
index_cols=['exam','study','teaching_day','midbreak','publicholiday','winterbreak','summerbreak','winterterm','summerterm']
kind=np.select([(cal.exam|cal.study).astype(bool),(cal.winterbreak|cal.summerbreak).astype(bool),(cal.teaching==1)],['exam_study','season_break','teaching'],default='other_break')
# Holidays/mid-term break override teaching, but exams retain the exam tag.
kind=np.where((cal.publicholiday|cal.midbreak).astype(bool)&~(cal.exam|cal.study).astype(bool),'other_break',kind)
groups={'global':np.zeros(len(ix),int),'weekend':(ix.dayofweek>=5).astype(int),'academic':pd.Categorical(kind,categories=['teaching','exam_study','season_break','other_break']).codes}
names={'global':['all'],'weekend':['weekday','weekend'],'academic':['teaching','exam_study','season_break','other_break']}
cont=ns['continuous'];categorical=ns['categorical'];lag=np.arange(96)
fitlog=[]
def entry_fit(end,with_calendar,alpha=100):
 mask=(ix>=pd.Timestamp('2023-04-01'))&(ix<end)&arr.notna()
 mean=cont[mask].mean(0);std=cont[mask].std(0);std[std==0]=1
 x=np.column_stack([np.ones(len(ix)),categorical,(cont-mean)/std])
 if with_calendar:x=np.column_stack([x,cal[index_cols].to_numpy()])
 aa=x[mask];pen=np.eye(x.shape[1]);pen[0,0]=0
 b=np.linalg.solve(aa.T@aa+alpha*pen,aa.T@arr[mask].to_numpy())
 return np.maximum(0,x@b)
source=arr.fillna(pd.Series(base,index=ix)).to_numpy()
def inputs(times,entry,imputer,observed=False,shift=0):
 ids=ix.get_indexer(times)[:,None]-1-lag+shift
 a=arr.to_numpy()[ids];filled=np.where(np.isnan(a),imputer[ids],a)
 if observed:return filled
 # Future starts at midnight. A shifted bucket at 16:00 can be forecast in sensitivity only.
 midnight=ix.get_indexer(times.normalize())[:,None]
 return np.where(ids>=midnight,entry[ids],filled)
def weights(times,params,mode):
 ids=ix.get_indexer(times)[:,None]-lag
 # lag k survives the k intervals following arrival; first row weight=1.
 rate=params[groups[mode][ids]]
 return np.column_stack([np.ones(len(times)),np.cumprod(1-rate[:,1:],axis=1)])
def fit_p(end,mode,imputer):
 ts=labels.index[labels.index<end];y=labels.loc[ts].to_numpy();z=inputs(ts,imputer,imputer,observed=True)
 target=groups[mode][ix.get_indexer(ts)]
 grid=np.round(np.arange(.08,1.001,.005),3)
 global_loss=[np.mean((z@((1-p)**lag)-y)**2) for p in grid]
 pooled=grid[np.argmin(global_loss)];param=np.full(len(names[mode]),pooled)
 counts=np.bincount(target,minlength=len(param));eligible=counts>=20
 for iteration in range(3):
  prior=param.copy()
  for k in range(len(param)):
   if not eligible[k]:continue
   losses=[]
   for candidate in grid:
    q=param.copy();q[k]=candidate
    pred=np.sum(z*weights(ts,q,mode),axis=1);losses.append(np.mean((pred-y)**2))
   param[k]=grid[np.argmin(losses)]
  if np.array_equal(prior,param):break
 fitlog.append(dict(train_end_exclusive=str(end),mode=mode,n=len(ts),p=dict(zip(names[mode],param.tolist())),counts=dict(zip(names[mode],counts.tolist()))))
 return param
folds=[('F1','2025-02-01','2025-05-01'),('F2','2025-05-01','2025-07-01'),('F3','2025-07-01','2025-10-01'),('F4','2025-10-01','2026-01-01')]
validation=[]
for fold,start,stop in folds:
 start=pd.Timestamp(start);ts=hc.index[(hc.index>=start)&(hc.index<pd.Timestamp(stop))]
 imputer=entry_fit(start,False,alpha=1e-12)
 pars={'fixed':np.array([.625])};pars.update({m:fit_p(start,m,imputer) for m in groups})
 for calendar_flag in [False,True]:
  entry=entry_fit(start,calendar_flag)
  z=inputs(ts,entry,imputer)
  for mode,q in pars.items():
   w=(1-.625)**lag if mode=='fixed' else weights(ts,q,mode)
   prediction=np.sum(z*w,axis=1)
   for t,v,y in zip(ts,prediction,hc.loc[ts]):validation.append(dict(fold=fold,time=t,calendar=calendar_flag,mode=mode,actual=y,prediction=v))
 print('Finished fold',fold,flush=True)
v=pd.DataFrame(validation);v['error']=v.prediction-v.actual
summary=v.groupby(['calendar','mode']).agg(n=('error','size'),MAE=('error',lambda x:x.abs().mean()),bias=('error','mean')).reset_index().sort_values('MAE');summary['eligible_for_selection']=summary['mode']!='fixed';summary.to_csv(OUT/'validation.csv',index=False)
# Frozen p=0.625 was calibrated using some early validation headcounts in round1.
# Keep it as a historical control; select only models whose p is fitted before each fold.
best=summary[summary.eligible_for_selection].iloc[0];chosen_cal=bool(best['calendar']);chosen_mode=best['mode']
end=pd.Timestamp('2026-01-01');entries={'A3':entry_fit(end,False),'calendar':entry_fit(end,True)}
params={mode:fit_p(end,mode,base) for mode in groups}
(OUT/'fitted_parameters.json').write_text(json.dumps(fitlog,indent=2))
# Both round-two periods are now previously inspected historical backtests.
periods={'historical_250':pd.read_csv(ROOT/'outputs/round2/historical_predictions.csv',index_col=0,parse_dates=True).index,'updated_previously_seen_21':pd.read_csv(ROOT/'outputs/round2/independent_predictions.csv',index_col=0,parse_dates=True).index}
metrics=[];allpred=[];diagnostics=[];align=[]
def score(period,model,ts,pred,task='forecast'):
 actual=hc.loc[ts].to_numpy();error=pred-actual
 metrics.append(dict(period=period,model=model,task=task,n=len(ts),MAE=np.abs(error).mean(),bias=error.mean(),RMSE=np.sqrt(np.mean(error**2))))
for period,ts in periods.items():
 frame=pd.DataFrame({'actual':hc.loc[ts]});frame['weekly_headcount']=hc.reindex(ts-pd.Timedelta(days=7)).to_numpy();frame['date_type']=kind[ix.get_indexer(ts)]
 obs=inputs(ts,base,base,observed=True);wf=(1-.625)**lag
 frame['observed_fixed']=obs@wf
 for model,entry in entries.items():
  z=inputs(ts,entry,base)
  frame[model+'_fixed']=z@wf
  for mode,q in params.items():frame[model+'_'+mode]=np.sum(z*weights(ts,q,mode),axis=1)
 a0=prev.fillna(pd.Series(base,index=ix)).to_numpy();frame['A0_fixed']=inputs(ts,a0,base)@wf
 frame['selected']=frame[('calendar' if chosen_cal else 'A3')+'_'+chosen_mode] if chosen_mode!='fixed' else frame[('calendar' if chosen_cal else 'A3')+'_fixed']
 for mode,q in params.items():frame['observed_'+mode]=np.sum(obs*weights(ts,q,mode),axis=1)
 for col in frame.columns:
  if col not in ['actual','date_type']:score(period,col,ts,frame[col].to_numpy(),'reconstruction' if col.startswith('observed') else 'forecast')
 ids=ix.get_indexer(ts)[:,None]-1-lag
 frame['missing_last24']=np.isnan(arr.to_numpy()[ids[:,:24]]).sum(1)
 frame['missing_96']=np.isnan(arr.to_numpy()[ids]).sum(1)
 # Independent decomposition of signed error for identical dates.
 for maskname,mask in [('all',np.ones(len(ts),bool)),('last24_complete',frame.missing_last24.to_numpy()==0),('all96_complete',frame.missing_96.to_numpy()==0)]:
  z=frame.loc[mask]
  if len(z)==0:continue
  for model in ['A0_fixed','A3_fixed','calendar_fixed']:
   diagnostics.append(dict(period=period,subset=maskname,model=model,n=len(z),reconstruction_MAE=(z.observed_fixed-z.actual).abs().mean(),reconstruction_bias=(z.observed_fixed-z.actual).mean(),forecast_MAE=(z[model]-z.actual).abs().mean(),forecast_bias=(z[model]-z.actual).mean(),arrival_component_bias=(z[model]-z.observed_fixed).mean()))
 for shift in [-1,0,1]:
  pred=inputs(ts,base,base,observed=True,shift=shift)@wf
  align.append(dict(period=period,shift=shift,n=len(ts),MAE=np.abs(pred-frame.actual).mean(),bias=(pred-frame.actual).mean()))
 frame.index.name='time';frame['period']=period;allpred.append(frame)
predictions=pd.concat(allpred);predictions.to_csv(OUT/'predictions.csv')
pd.DataFrame(metrics).to_csv(OUT/'comparison.csv',index=False)
pd.DataFrame(diagnostics).to_csv(OUT/'error_diagnosis.csv',index=False)
pd.DataFrame(align).to_csv(OUT/'alignment_sensitivity.csv',index=False)
monthly=[]
for (period,month),z in predictions.groupby(['period',predictions.index.to_period('M')]):
 for model in ['selected','A3_fixed','calendar_fixed','A0_fixed','weekly_headcount']:
  monthly.append(dict(period=period,month=str(month),model=model,n=len(z),MAE=(z[model]-z.actual).abs().mean(),bias=(z[model]-z.actual).mean()))
pd.DataFrame(monthly).to_csv(OUT/'monthly.csv',index=False)
meta=dict(selected_calendar=chosen_cal,selected_stay_model=chosen_mode,parameters={m:q.tolist() for m,q in params.items()},calendar_columns=index_cols,grid=list(grid) if 'grid' in globals() else '0.08..1 step .005',status='historical_backtest_only',remaining_unverified=['gate bucket start/end convention','actual manual census start/end time','physical spatial and population coverage match'])
(OUT/'experiment.json').write_text(json.dumps(meta,indent=2))
print('VALIDATION',summary.round(2).to_string(index=False));print('SELECTED',meta)
print('DIAGNOSIS',pd.DataFrame(diagnostics).round(2).to_string(index=False));print('COMPARISON',pd.DataFrame(metrics).round(2).to_string(index=False))
