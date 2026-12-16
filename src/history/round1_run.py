from pathlib import Path
import json
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
work=out.parents[1]/'work'
g=pd.DataFrame(json.load(open(work/'gate_hourly_aggregated.json')))
g.index=pd.to_datetime(g.daystr)+pd.to_timedelta(g.hour.astype(int),unit='h')
assert g.index.is_unique
ix=pd.date_range('2023-01-01','2026-09-29 23:00',freq='h')
a=g.entries.reindex(ix).astype(float)
raw=json.load(open(work/'headcount_audit_response.json'))['result'][0]['data']
dates=json.load(open(work/'headcount_datestring.json'))['result'][0]['data']
keys={(r['day'],r['hour']):(r['count'],r['positive_rows']) for r in dates}
hc={}
for r in raw:
 try:t=pd.Timestamp(r['datestamp'],unit='ms')-pd.Timedelta(hours=8)
 except:continue
 if t not in ix:continue
 assert t.hour==int(r['hour']) and keys[(str(t.date()),r['hour'])]==(r['count'],r['positive_rows'])
 if t.hour==(15 if t<pd.Timestamp('2025-02-01') else 16) and r['count']==21 and r['floors']==9 and r['people_sum']>0:hc[t]=r['people_sum']
split=np.select([ix<'2023-04-01',ix<'2025-07-01',ix<'2026-01-01'],['warmup','train','validation'],default='test')
# Issue all 24 forecasts at midnight. Only previous weeks contribute to historical features.
lags=pd.concat([a.shift(168*i) for i in range(1,5)],axis=1)
avg=lags.mean(axis=1); prev=lags.iloc[:,0]
X=np.column_stack([np.ones(len(ix)),np.eye(24)[ix.hour][:,1:],np.eye(7)[ix.dayofweek][:,1:],prev.fillna(0),avg.fillna(0),prev.isna(),avg.isna()])
train=(split=='train')&a.notna()
b=np.linalg.lstsq(X[train],a[train],rcond=None)[0]
lr=np.maximum(0,X@b)
gate=pd.DataFrame(dict(observed=a,A0=prev,A1=avg,A2=lr,split=split),index=ix)
metrics=[]
def score(task,model,phase,actual,pred):
 e=np.asarray(pred)-np.asarray(actual);metrics.append([task,model,phase,len(e),np.abs(e).mean(),np.sqrt(np.mean(e**2)),e.mean()])
for phase in ['validation','test']:
 v=gate[gate.split==phase].dropna()
 for m in ['A0','A1','A2']:score('entries_common',m,phase,v.observed,v[m])
best=min(metrics[:3],key=lambda x:x[4])[1]
# Missing entry hours explicitly estimated with regression, not assigned zero.
source=a.fillna(pd.Series(lr,index=ix)).to_numpy()
forecast=gate[best].fillna(pd.Series(lr,index=ix)).to_numpy()
# Clock hour 15 is interpreted as 15:00–16:00. Headcount at 16 uses bin 15.
ys=pd.Series(hc).sort_index(); ys=ys[ys.index>='2023-04-01']
i=ix.get_indexer(ys.index); lag=np.arange(96)
idx=i[:,None]-1-lag; real=source[idx]; future=np.where(lag[None,:]<ys.index.hour.to_numpy()[:,None],forecast[idx],real)
phase=split[i];y=ys.to_numpy();result=pd.DataFrame(dict(headcount=y,split=phase,missing_past24=np.isnan(a.to_numpy()[idx[:,:24]]).sum(axis=1)),index=ys.index)
params={}
for name,candidates in [('D0',np.arange(1,13)),('D1',np.arange(0.08,1.001,0.005))]:
 def weight(k):return (lag<k).astype(float) if name=='D0' else (1-k)**lag
 k=min(candidates,key=lambda q:np.mean((real[phase=='train']@weight(q)-y[phase=='train'])**2));params[name]=float(k)
 for task,z in [('reconstruction',real),('day_ahead',future)]:
  pred=z@weight(k);result[task+'_'+name]=pred
  for ph in ['validation','test']:
   mask=phase==ph;score(task,name,ph,y[mask],pred[mask])
# All-hour next-day curves for every test day (00:00 is the issue time).
ti=np.flatnonzero(split=='test'); ids=ti[:,None]-1-lag
mix=np.where(lag[None,:]<np.asarray(ix.hour)[ti,None],forecast[ids],source[ids])
curves=pd.DataFrame({'entry_forecast_hour_start':forecast[ti],'D0':mix@(lag<params['D0']),'D1':mix@((1-params['D1'])**lag)},index=ix[ti])
curves['manual']=ys.reindex(curves.index)
gate.to_csv(out/'entries.csv');result.to_csv(out/'occupancy_checks.csv');curves.to_csv(out/'hourly_forecasts.csv')
cols=['task','model','split','n','MAE','RMSE','bias'];summary=pd.DataFrame(metrics,columns=cols);summary.to_csv(out/'metrics.csv',index=False)
from PIL import Image,ImageDraw
im=Image.new('RGB',(1100,475),'white');draw=ImageDraw.Draw(im)
w=curves.loc['2026-09-23':]; top=w[['D0','D1','manual']].max().max()*1.05
def xy(i,v):return (65+i*990/(len(w)-1),405-v*325/top)
for v in range(0,int(top)+1,250):
 x,y0=xy(0,v);draw.line((65,y0,1055,y0),fill='#dddddd');draw.text((20,y0-6),str(v),fill='black')
for col,color in [('D0','#2455a4'),('D1','#bd6430')]:
 draw.line([xy(j,v) for j,v in enumerate(w[col])],fill=color,width=3)
for j,v in enumerate(w.manual):
 if pd.notna(v):
  x,y0=xy(j,v);draw.ellipse((x-4,y0-4,x+4,y0+4),fill='black')
for j in range(0,len(w),24):draw.text((xy(j,0)[0],415),str(w.index[j].date()),fill='black')
draw.text((65,15),'Hourly occupancy forecasts issued at midnight | September 2026 | people',fill='black')
draw.text((65,42),'D0: fixed duration',fill='#2455a4');draw.text((245,42),'D1: constant departure probability',fill='#bd6430');draw.text((550,42),'Dots: manual headcounts',fill='black')
im.save(out/'forecast.png')
z=result[result.split=='test']
print(summary.round(1).to_string(index=False));print(best,params,result.groupby('split').size(), 'missing',z.missing_past24.gt(0).sum())
