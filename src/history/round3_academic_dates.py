"""Manually transcribed confirmed HKUST calendar ranges, with explicit user seasonal flags."""
from pathlib import Path
import pandas as pd
OUT=Path(__file__).resolve().parent
# Each record is inclusive. Sources are the confirmed calendar PDF for the academic year.
import json
SPECS = json.loads((OUT / "academic_specs.json").read_text())

def calendar(index):
 c=pd.DataFrame(0,index=index,columns=['exam','study','teaching','midbreak','publicholiday','winterbreak','summerbreak','winterterm','summerterm'])
 for year,spec in SPECS.items():
  for flag,ranges in spec.items():
   if flag=='holidays':
    c.loc[c.index.normalize().isin(pd.to_datetime(ranges)),'publicholiday']=1
   else:
    for start,end in ranges:c.loc[(c.index>=start)&(c.index<pd.Timestamp(end)+pd.Timedelta(days=1)),flag]=1
 # User-supplied seasonal windows are retained even when winter/summer term is running.
 c['winterbreak']=((index.month==12)&(index.day>=20)|(index.month==1)).astype(int)
 c['summerbreak']=index.month.isin([6,7,8]).astype(int)
 # National Day/Christmas/New Year falling on Sundays are still holiday dates, independently of substitute weekdays.
 for year in range(2023,2028):
  for month,day in [(1,1),(10,1),(12,25)]:c.loc[(index.year==year)&(index.month==month)&(index.day==day),'publicholiday']=1
 c.loc[(c.midbreak==1)|(c.publicholiday==1),'teaching']=0
 c['teaching_day']=((c.teaching==1)&(index.dayofweek<6)).astype(int)
 return c
if __name__=='__main__':
 import json
 index=pd.date_range('2023-01-01','2027-07-31',freq='D');c=calendar(index);c.index.name='date';c.to_csv(OUT/'calendar_daily.csv')
 (OUT/'calendar_ranges.json').write_text(json.dumps(SPECS,indent=2))
 assert c.loc['2026-04-03':'2026-04-08','teaching'].sum()==0
 assert c.loc['2024-12-20','exam']==1 and c.loc['2024-12-20','winterbreak']==1
 print('Calendar exported',len(c))
